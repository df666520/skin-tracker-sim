"""Distinguish intended cutter-tip contact from collisions during a machining pass."""
from dataclasses import replace
import hashlib

import numpy as np

from .collision import CollisionChecker


_TOOL = "robot:tool_assembly"
_SKIN = "workpiece:0"
_PAIR = frozenset((_TOOL, _SKIN))
_KR300_TOOL = "703b21ec034f5892886927f97df64fd768dfeee4687afc536b77bdb1ea160c58"

# The planner calls controlled Cartesian approaches "lead". Recorded playback
# keeps their individual motion names. Free traverses always check the full tool.
TIP_CONTACT_PHASES = frozenset({"cut", "lead", "lead_in", "lead_out", "approach", "retract"})


class CuttingContact:
    """Cache the cutter body test for one set of meshes, using each sample's transforms."""

    def __init__(self, objects):
        self.body = None
        pair = {obj.id: obj for obj in objects if obj.id in _PAIR}
        if _PAIR != pair.keys():
            return
        tool = pair[_TOOL]
        mesh = tool.mesh
        digest = hashlib.sha256(np.asarray(mesh.vertices, dtype="<f8").tobytes() +
                                np.asarray(mesh.faces, dtype="<i8").tobytes()).hexdigest()
        if digest != _KR300_TOOL:
            return
        # Only triangles wholly within the distal 5 mm of the identified cutter.
        radius = np.linalg.norm(mesh.triangles[:, :, :2] - [.264, 0.], axis=2)
        tip = np.all((radius <= .006501) &
                     (mesh.triangles[:, :, 2] <= mesh.bounds[0, 2] + .005), axis=1)
        body = mesh.submesh([~tip], append=True, repair=False)
        self.body = CollisionChecker([replace(tool, mesh=body), pair[_SKIN]])

    def filter(self, report, objects):
        if self.body is None or not report.colliding:
            return report
        contacts = []
        for contact in report.contacts:
            if contact.kind == "surface" and frozenset(contact.pair) == _PAIR:
                poses = {obj.id: obj.transform for obj in objects if obj.id in _PAIR}
                if not self.body.check(poses).colliding:
                    continue
            contacts.append(contact)
        return replace(report, contacts=contacts)
