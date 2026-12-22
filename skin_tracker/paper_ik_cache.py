"""Process-shared seeded IK and one unfiltered kinematic grid snapshot.

Neither disk format stores collision, optical aiming, threshold or edge decisions.
"""
from functools import lru_cache
from hashlib import blake2b
from inspect import getsource
from math import prod
from operator import index
import os
from pathlib import Path
import sqlite3
import struct
import tempfile
from time import monotonic

import numpy as np
import scipy

from . import trajectory
from .multistation_engine import _Planner, _Rejected
from .multistation_roll import sampled_rolls


_MISS = object()
_FAILURE = "IK 未达容差"
_BATCH = 64
_SECONDS = 2.


@lru_cache(maxsize=1)
def _solver_id():
    # Include tolerances, evaluation budget, FK and optimizer code. Editing
    # the solver while debugging must not replay its old failures.
    version = f"paper-ik-1/{np.__version__}/{scipy.__version__}"
    return blake2b((version + getsource(_Planner.solve_ik) + getsource(trajectory)).encode(),
                   digest_size=16).digest()


def _model_key(kin, rail):
    # Use the *resolved* chain, not a URDF file name or a scene identifier.
    # It includes rail/base installation, calibration errors and the TCP.
    base = blake2b(_solver_id(), digest_size=16)
    for values in (rail, kin.rail_limits_m, kin.lower_rad, kin.upper_rad, kin._continuous, kin._tip):
        base.update(np.asarray(values, dtype="<f8").tobytes())
    for joint in kin._chain:
        for values in joint:
            base.update(np.asarray(values, dtype="<f8").tobytes())
    return base


@lru_cache(maxsize=1)
def _posture_id():
    # Import after the planner has loaded. Changes to metric definitions,
    # roll sampling, rank checks or packing invalidate only this snapshot.
    from . import multistation_posture, paper_samples
    from .multistation_engine import contour_error_mm, load_deflection_mm
    from .multistation_graph import rotate_local_z
    from .multistation_paper import _PaperScene, directional_stiffness

    digest = blake2b(b"paper-postures-2", digest_size=16)
    digest.update(bytes([paper_samples.IK_FAILED, paper_samples.SINGULAR, paper_samples.VALID,
                         paper_samples.BAD_COMPLIANCE, paper_samples.WIDTH]))
    for source in (multistation_posture, rotate_local_z, _PaperScene.__init__, _PaperScene._evaluate,
                   _PaperScene._measure, directional_stiffness, contour_error_mm, load_deflection_mm):
        digest.update(getsource(source).encode())
    return digest.digest()


def posture_key(planner, angles=None):
    """Identify pre-filter samples. Force is stored separately for error recalculation."""
    key = _model_key(planner.kin, 0.)
    key.update(_posture_id())
    # Bind every column in order, not just the step or the number of columns.
    # rotate_local_z uses this same periodic representation.
    if angles is None:
        angles = sampled_rolls(planner.settings)
    for values in (planner.config["stations_m"], planner.frames, planner.seed, planner.stiffness,
                   angles % 360.):
        array = np.asarray(values, dtype="<f8")
        key.update(array.size.to_bytes(8, "little"))
        key.update(array.tobytes())
    return key.digest()


# V1 discarded the roll indices and cannot reconstruct a graph. Never read or
# overwrite it. V2 keeps the station, angle and path-point axes, even on failure.
_SNAPSHOT = "paper_postures_v2.bin"
_MAGIC = b"SKINPOS2"
_HEADER = struct.Struct("<8s16s4Q3d")  # magic, key, grid shape, force vector
_DIGEST_SIZE = 32
_BLOCK_ROWS = 16384


def indexed_angles(directory):
    """Optional lookup hint only. The snapshot key still authenticates the exact grid."""
    try:
        path = (Path(directory) / _SNAPSHOT).with_suffix(".angles")
        with path.open("rb") as stream:
            data = stream.read(360 * 8 + 1)
        angles = np.frombuffer(data, dtype="<f8")
        if len(angles) and np.all((angles >= 0.) & (angles < 360.)):
            return angles
    except (OSError, ValueError):
        pass
    return None


def index_angles(directory, angles):
    # This small, replaceable hint may be missing or stale after an interrupted
    # write. Exact-key lookups always work independently of it.
    try:
        path = (Path(directory) / _SNAPSHOT).with_suffix(".angles")
        path.write_bytes(np.asarray(angles % 360., dtype="<f8").tobytes())
    except OSError:
        pass


def _grid_shape(shape):
    shape = tuple(index(n) for n in shape)
    if len(shape) != 4 or shape[-1] != 12 or min(shape) <= 0:
        raise ValueError("invalid posture grid shape")
    return shape


def _blocks(grid):
    # A view of the C-contiguous grid. Hash and validate a few MB at a time.
    rows = grid.reshape(-1, 12)
    for start in range(0, len(rows), _BLOCK_ROWS):
        yield rows[start:start + _BLOCK_ROWS]


def _valid_block(rows):
    # Only joint margin and weakest-direction stiffness may be unbounded.
    status, margin, ratio, stiffness, normal, error = rows[:, (0, 7, 8, 9, 10, 11)].T
    return (np.all((status == 0) | (status == 1) | (status == 2) | (status == 3))
            and np.isfinite(rows[:, 1:7]).all()
            and (margin > -np.inf).all() and ((0 <= ratio) & (ratio <= 1.)).all()
            and (stiffness >= 0).all() and np.isfinite(normal).all() and np.isfinite(error).all()
            and not rows[status == 0, 1:].any()
            and np.where(status == 2, (normal > 0) & (error >= 0), (normal == 0) & (error == 0)).all())


def save_postures(directory, key, grid, force, check):
    """Atomically publish one complete, checked grid without touching the IK database."""
    check()
    temporary = None
    try:
        grid = np.asarray(grid)
        shape = _grid_shape(grid.shape)
        force = np.asarray(force, dtype="<f8")
        if (len(key) != 16 or grid.dtype != np.float64 or force.shape != (3,)
                or not np.isfinite(force).all()):
            return False
        header = _HEADER.pack(_MAGIC, key, *shape, *force)
        digest = blake2b(header, digest_size=_DIGEST_SIZE)
        target = Path(directory) / _SNAPSHOT
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("wb", dir=target.parent, prefix=".postures-",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(header)
            for block in _blocks(np.ascontiguousarray(grid, dtype="<f8")):
                check()
                if not _valid_block(block):
                    return False
                digest.update(block)
                stream.write(block)
            stream.write(digest.digest())
            stream.flush()
            os.fsync(stream.fileno())
        check()
        temporary.replace(target)
        temporary = None
        return True
    except InterruptedError:
        raise
    except (OSError, struct.error, TypeError, ValueError, OverflowError, MemoryError):
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def load_postures(directory, key, shape, check):
    """Return a read-only grid and its force vector. Stale or damaged data is a miss."""
    check()
    try:
        shape = _grid_shape(shape)
        with (Path(directory) / _SNAPSHOT).open("rb") as stream:
            # Trust only the caller's expected shape when sizing the allocation.
            if os.fstat(stream.fileno()).st_size != _HEADER.size + prod(shape) * 8 + _DIGEST_SIZE:
                return None
            header = stream.read(_HEADER.size)
            magic, stored, *fields = _HEADER.unpack(header)
            force = np.asarray(fields[4:], dtype=np.float64)
            if (magic != _MAGIC or stored != key or tuple(fields[:4]) != shape
                    or not np.isfinite(force).all()):
                return None
            digest = blake2b(header, digest_size=_DIGEST_SIZE)
            grid = np.empty(shape, dtype="<f8")
            for block in _blocks(grid):
                check()
                if stream.readinto(block) != block.nbytes or not _valid_block(block):
                    return None
                digest.update(block)
            if stream.read(_DIGEST_SIZE + 1) != digest.digest():
                return None
            check()
            grid.flags.writeable = force.flags.writeable = False
            return grid, force
    except InterruptedError:
        raise
    except (OSError, struct.error, TypeError, ValueError, OverflowError, MemoryError):
        return None


def _column_keys(kin, rail, angles):
    base = _model_key(kin, rail)
    keys = {}
    for column, gamma in angles.items():
        keys[column] = base.copy()
        keys[column].update(np.asarray(gamma % 360., dtype="<f8").tobytes())
    return keys


def _checked(key, payload):
    # Fixed binary format: an empty payload denotes a tolerance rejection,
    # otherwise six IEEE-754 doubles. Bind the checksum to the lookup key.
    return blake2b(key + payload, digest_size=16).digest() + payload


class PaperIKCache:
    """One station/batch. Call flush() in finally, including on cancellation."""

    def __init__(self, directory, planner, rail, angles):
        self.planner, self.rail = planner, rail
        self.hits = self.saved = self.errors = 0
        self._pending = {}
        self._db = None
        self._last = monotonic()
        try:
            self._keys = _column_keys(planner.kin, rail, angles)
            path = Path(directory) / "paper_ik_v1.sqlite3"
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, timeout=1.)
            self._db.execute("PRAGMA journal_mode=WAL").fetchone()
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("CREATE TABLE IF NOT EXISTS ik "
                             "(k BLOB PRIMARY KEY, answer BLOB NOT NULL) WITHOUT ROWID")
        except (OSError, sqlite3.Error, AttributeError, TypeError, ValueError):
            self.errors += 1
            self._close()

    def _close(self):
        self._pending.clear()
        if self._db is not None:
            try:
                self._db.close()
            except sqlite3.Error:
                self.errors += 1
            self._db = None

    def _read(self, key):
        raw = self._pending.get(key)
        if raw is None:
            row = self._db.execute("SELECT answer FROM ik WHERE k=?", (key,)).fetchone()
            if row is None:
                return _MISS
            raw = row[0]
        if isinstance(raw, bytes) and len(raw) in (16, 64) and _checked(key, raw[16:]) == raw:
            if len(raw) == 16:
                return None
            arm = np.frombuffer(raw, dtype="<f8", offset=16)
            if np.isfinite(arm).all():
                return arm.copy()
        self.errors += 1
        return _MISS  # Damaged records are replaced by the next real solve.

    def _commit(self):
        if not self._pending:
            return
        try:
            # Hold a write lock only for this short transaction, never during IK.
            with self._db:
                self._db.executemany("INSERT OR REPLACE INTO ik VALUES (?, ?)", self._pending.items())
            self.saved += len(self._pending)
            self._pending.clear()
            self._last = monotonic()
        except sqlite3.Error:
            self.errors += 1
            self._close()

    def flush(self):
        self._commit()
        self._close()

    def solve(self, point_index, column, pose, seed):
        """Use the exact pose and incoming branch seed, independent of point numbering."""
        p = self.planner
        if self._db is None:
            return p.solve_ik(pose, self.rail, seed)
        # Only successful IK advances the seed, even when the subsequent
        # posture check rejects the candidate. Match both solver inputs.
        target = np.asarray(pose, dtype="<f8")
        initial = np.asarray(seed, dtype="<f8")
        if target.shape != (4, 4) or initial.shape != (6,):
            return p.solve_ik(pose, self.rail, seed)
        digest = self._keys[column].copy()
        digest.update(target.tobytes())
        digest.update(initial.tobytes())
        key = digest.digest()
        try:
            arm = self._read(key)
        except sqlite3.Error:
            self.errors += 1
            self._close()
            return p.solve_ik(pose, self.rail, seed)
        if arm is not _MISS:
            p.check_cancel()
            if self._pending and monotonic() - self._last >= _SECONDS:
                self._commit()
            self.hits += 1
            if arm is None:
                raise _Rejected(_FAILURE)
            return arm

        try:
            arm = p.solve_ik(pose, self.rail, seed)
        except _Rejected as exc:
            if str(exc) != _FAILURE or exc.details:
                raise
            arm = None
        payload = b"" if arm is None else np.asarray(arm, dtype="<f8").tobytes()
        self._pending[key] = _checked(key, payload)
        if len(self._pending) >= _BATCH or monotonic() - self._last >= _SECONDS:
            self._commit()
        if arm is None:
            raise _Rejected(_FAILURE)
        return arm
