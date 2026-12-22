"""Indexed kinematic and collision samples for the paper grid."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .multistation_posture import CuttingPosture
from .paper_thresholds import _PackedLayer


# An explicit station/roll/CL address survives IK failures, rank rejection,
# and arbitrary worker completion order. No inference from filtered row order.
IK_FAILED, SINGULAR, VALID, BAD_COMPLIANCE = range(4)
WIDTH = 12


def posture_from(row):
    return CuttingPosture(float(row[7]), float(row[8]), float(row[9]))


def packed_layers(grid, check, accepted=None, columns=slice(None)):
    """Build the analyzer's compact station groups without an object per sample."""
    layers = []
    for i in range(grid.shape[2]):
        check()
        data = grid[:, columns, i]
        keep = data[:, :, 0] >= VALID
        if accepted is not None:
            keep.fill(False)
            if accepted[i]:
                stations, selected = zip(*accepted[i])
                keep[stations, selected] = True
        groups = []
        for station in range(len(data)):
            rows = data[station, keep[station], 1:10]
            if len(rows):
                rows.flags.writeable = False
                groups.append((station, rows[:, :6], rows[:, 6:]))
        layers.append(_PackedLayer(tuple(groups)))
    return tuple(layers)


@dataclass
class CollisionBatch:
    """0 = untested, 1 = clear, 2 + index = collision reason. Keep the TCP only for clear poses."""
    states: np.ndarray
    poses: np.ndarray
    reasons: list[str]

    @classmethod
    def empty(cls, shape):
        return cls(np.zeros(shape, dtype=np.int32), np.zeros((*shape, 4, 4)), [])

    def reject(self, index, reason):
        if reason not in self.reasons:
            self.reasons.append(reason)
        self.states[index] = 2 + self.reasons.index(reason)


@dataclass
class CheckedNodes(CollisionBatch):
    key: bytes

    @classmethod
    def load(cls, directory, key, shape, check):
        from .paper_collision_cache import load_collisions

        data = load_collisions(directory, key, shape, check)
        if data is not None:
            return cls(*data, key), "disk"
        return cls(np.zeros(shape, dtype=np.int32), np.zeros((*shape, 4, 4)), [], key), "computed"

    def publish(self, directory, check):
        from .paper_collision_cache import save_collisions

        return save_collisions(directory, self.key, self.states, self.poses, self.reasons, check)

    def batch(self, station, columns):
        """No pose data need cross the process boundary for an untested stripe."""
        states = self.states[station, columns]
        if not states.any():
            return None
        # Do not expose partially updated reason IDs on serial cancellation.
        return CollisionBatch(states.copy(), self.poses[station, columns], self.reasons.copy())

    def merge(self, station, columns, partial):
        # Workers number newly observed reasons independently.
        ids = [0, 1]
        for reason in partial.reasons:
            if reason not in self.reasons:
                self.reasons.append(reason)
            ids.append(2 + self.reasons.index(reason))
        self.poses[station, columns] = partial.poses
        self.states[station, columns] = np.asarray(ids, dtype=np.int32)[partial.states]

    def covers(self, grid, settings, check, columns=slice(None)):
        """An exact current threshold test determines whether to start geometry workers."""
        limits = [settings[name] for name in
                  ("min_joint_margin_deg", "min_position_isotropy", "min_stiffness_n_mm")]
        for station in range(len(grid)):
            check()
            rows = grid[station, columns]
            needs = (rows[..., 0] == VALID) & (self.states[station, columns] == 0)
            for j, limit in enumerate(limits, 7):
                if limit > 0:
                    needs &= rows[..., j] >= limit
            if needs.any():
                return False
        return True


@dataclass
class Samples:
    grid: np.ndarray
    force: np.ndarray
    checked: CheckedNodes | None = None

    @classmethod
    def load(cls, directory, memory, key, shape, check):
        from .paper_ik_cache import load_postures

        item = memory.get(key) if memory is not None else None
        if isinstance(item, cls) and item.grid.shape == shape:
            return item, "memory"
        restored = load_postures(directory, key, shape, check)
        if restored is not None:
            return cls(*restored), "disk"
        return None, "computed"

    @classmethod
    def find_grid(cls, directory, memory, planner, angles, shape):
        """Keep a restricted run from replacing the most recent full-circle grid."""
        from .multistation_roll import roll_span
        from .paper_ik_cache import indexed_angles, posture_key

        full = Path(directory)
        settings = planner.settings
        bounded = roll_span(settings["gamma_start_deg"], settings["gamma_end_deg"]) < 360.
        target = full / "range" if bounded else full
        key = posture_key(planner, angles)
        item, source = cls.load(target, memory, key, shape, planner.check_cancel)
        if item is not None:
            return item, source, target, key, None
        # A station/roll column has its own seed history. Reorder whole columns
        # only on exact angle matches, preserving the original storage addresses.
        for folder in (target, full) if bounded else (full,):
            stored = indexed_angles(folder)
            if stored is None or len(stored) < len(angles):
                continue
            positions = {a: i for i, a in enumerate(stored)}
            try:
                columns = np.array([positions[a] for a in angles % 360.])
            except KeyError:
                continue
            parent_key = posture_key(planner, stored)
            parent_shape = shape[0], len(stored), *shape[2:]
            item, source = cls.load(folder, memory, parent_key, parent_shape, planner.check_cancel)
            if item is not None:
                return item, source, folder, parent_key, columns
        return None, "computed", target, key, None

    def publish(self, directory, memory, key, check, *, write):
        from .paper_ik_cache import save_postures

        self.grid.flags.writeable = self.force.flags.writeable = False
        saved = save_postures(directory, key, self.grid, self.force, check) if write else None
        check()
        if memory is not None and memory.get(key) is not self:
            memory.clear()
            memory[key] = self
        return saved
