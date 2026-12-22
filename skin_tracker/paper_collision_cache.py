"""One atomic, non-executable snapshot of per-node paper collision outcomes.

The caller supplies the fingerprint of the verified scene. Zero means not
checked, one means passed, and other codes index the UTF-8 failure table.
Only passed nodes have a TCP matrix, in station/roll/cutter-point order.
"""
from hashlib import blake2b
from math import prod
from operator import index
import os
from pathlib import Path
import struct
import tempfile

import numpy as np


_FILE = "paper_collisions_v1.bin"
_MAGIC = b"SKINCOL1"
# key, dimensions, number of passes, reason count, table bytes, stored TCP rows
_HEADER = struct.Struct("<8s32s3Q3QB")
_LENGTH = struct.Struct("<I")
_DIGEST_SIZE = 32
_BLOCK = 8192
_BOTTOM = np.array([0., 0., 0., 1.])
_ERRORS = (OSError, ValueError, TypeError, OverflowError, MemoryError, struct.error)


def _shape(value):
    dims = tuple(index(n) for n in value)
    if len(dims) != 3 or min(dims) < 1 or prod(dims) > np.iinfo(np.intp).max // 128:
        raise ValueError("invalid collision grid dimensions")
    return dims


def _codes(count):
    if count > np.iinfo(np.int32).max - 1:
        raise ValueError("too many collision reasons")
    return np.dtype("u1" if count < 255 else "<u2" if count < 65535 else "<i4")


def _blocks(states, check):
    # Slicing flat works in logical C order even on a non-contiguous input.
    for start in range(0, states.size, _BLOCK):
        check()
        yield start, states.flat[start:start + _BLOCK]


def _passed(states, check):
    for start, part in _blocks(states, check):
        passed = np.flatnonzero(part == 1)
        if len(passed):
            yield np.unravel_index(start + passed, states.shape)


def _valid_tcp(matrices):
    if not np.isfinite(matrices).all():
        return False
    r = matrices[:, :3, :3]
    # Reject damaged, very large exponents before multiplying the rotation.
    return (np.all(np.abs(r) <= 1. + 1e-7)
            and np.all(np.abs(matrices[:, 3] - _BOTTOM) <= 1e-10)
            and np.all(np.abs(r.transpose(0, 2, 1) @ r - np.eye(3)) <= 1e-7)
            and np.all(np.abs(np.linalg.det(r) - 1.) <= 1e-7))


def _layout(states, poses, check):
    # Omit only a bit-exact homogeneous last row. Preserve even sub-tolerance
    # deviations and signed zeros by storing four rows when necessary.
    count, rows = 0, 3
    for indices in _passed(states, check):
        count += len(indices[0])
        if rows == 3:
            last = poses[indices + (3,)]
            if not np.all(last.view(np.uint64) == _BOTTOM.view(np.uint64)):
                rows = 4
    return count, rows


def save_collisions(directory, key, states, poses, reasons, check):
    """Replace the previous snapshot only after validation and a complete write."""
    check()
    temporary = None
    try:
        states, poses = np.asarray(states), np.asarray(poses)
        shape = _shape(states.shape)
        if (not isinstance(key, bytes) or len(key) != 32 or states.dtype != np.int32
                or poses.shape != shape + (4, 4) or poses.dtype != np.float64
                or not isinstance(reasons, list) or any(not isinstance(s, str) or not s for s in reasons)
                or len(set(reasons)) != len(reasons)):
            return False
        dtype = _codes(len(reasons))
        passed, rows = _layout(states, poses, check)
        table_size = sum(_LENGTH.size + len(reason.encode()) for reason in reasons)
        target = Path(directory) / _FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = blake2b(digest_size=_DIGEST_SIZE)
        with tempfile.NamedTemporaryFile("wb", dir=target.parent, prefix=".collision-",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)

            def write(data):
                digest.update(data)
                stream.write(data)

            write(_HEADER.pack(_MAGIC, key, *shape, passed, len(reasons), table_size, rows))
            for i, reason in enumerate(reasons):
                if i % _BLOCK == 0:
                    check()
                raw = reason.encode()
                write(_LENGTH.pack(len(raw)))
                write(raw)
            for _, part in _blocks(states, check):
                if part.min() < 0 or part.max() > len(reasons) + 1:
                    return False
                write(part.astype(dtype, copy=False))
            for indices in _passed(states, check):
                matrices = poses[indices]
                if not _valid_tcp(matrices):
                    return False
                write(np.ascontiguousarray(matrices[:, :rows], dtype="<f8"))
            stream.write(digest.digest())
            stream.flush()
            os.fsync(stream.fileno())
        check()
        temporary.replace(target)
        temporary = None
        return True
    except InterruptedError:
        raise
    except _ERRORS:
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def load_collisions(directory, key, shape, check):
    """Restore writable arrays or return None on a missing, stale or invalid file."""
    check()
    try:
        shape = _shape(shape)
        with (Path(directory) / _FILE).open("rb") as stream:
            header = stream.read(_HEADER.size)
            magic, stored, a, b, c, passed, count, table_size, rows = _HEADER.unpack(header)
            dtype = _codes(count)
            # Use Python integers and the caller's dimensions. Never allocate
            # from a file-supplied shape or unbounded, unchecked byte count.
            expected = (_HEADER.size + table_size + prod(shape) * dtype.itemsize
                        + passed * rows * 32 + _DIGEST_SIZE)
            if (magic != _MAGIC or stored != key or (a, b, c) != shape or rows not in (3, 4)
                    or passed > prod(shape) or table_size < count * (_LENGTH.size + 1)
                    or os.fstat(stream.fileno()).st_size != expected):
                return None
            digest = blake2b(header, digest_size=_DIGEST_SIZE)

            def read(size):
                data = stream.read(size)
                if len(data) != size:
                    raise ValueError("truncated collision snapshot")
                digest.update(data)
                return data

            reasons = []
            for i in range(count):
                if i % _BLOCK == 0:
                    check()
                length, = _LENGTH.unpack(read(_LENGTH.size))
                table_size -= _LENGTH.size + length
                if not length or table_size < 0:
                    return None
                reasons.append(read(length).decode())
            if table_size or len(set(reasons)) != count:
                return None
            states = np.empty(shape, dtype=np.int32)
            flat = states.reshape(-1)
            for start in range(0, flat.size, _BLOCK):
                check()
                target = flat[start:start + _BLOCK]
                part = np.frombuffer(read(target.size * dtype.itemsize), dtype=dtype)
                if part.min() < 0 or part.max() > count + 1:
                    return None
                passed -= int(np.count_nonzero(part == 1))
                target[:] = part
            if passed:
                return None
            poses = np.zeros(shape + (4, 4), dtype=np.float64)
            for indices in _passed(states, check):
                n = len(indices[0])
                data = np.frombuffer(read(n * rows * 32), dtype="<f8").reshape(n, rows, 4)
                matrices = np.empty((n, 4, 4))
                matrices[:, 3] = _BOTTOM
                matrices[:, :rows] = data
                if not _valid_tcp(matrices):
                    return None
                poses[indices] = matrices
            if stream.read(_DIGEST_SIZE + 1) != digest.digest():
                return None
            check()
            return states, poses, reasons
    except InterruptedError:
        raise
    except _ERRORS:
        return None
