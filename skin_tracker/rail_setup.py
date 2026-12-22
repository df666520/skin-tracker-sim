"""Rail installation poses and selectable CAD-part rendering."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from yourdfpy import URDF
from .appearance import MechanismView
from .kinematics import matrix_to_wxyz


def validate_installation(value):
    if not isinstance(value, dict) or set(value) != {"xyz_m", "rpy_deg"}:
        raise ValueError("导轨安装需包含 xyz_m 和 rpy_deg")
    result = {}
    for name in ("xyz_m", "rpy_deg"):
        array = np.asarray(value[name], dtype=float)
        if array.shape != (3,) or not np.isfinite(array).all():
            raise ValueError("导轨安装位置和欧拉角必须为三个有限数值")
        result[name] = array.tolist()
    return result


def installation_matrix(spec):
    spec = validate_installation(spec)
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", spec["rpy_deg"], degrees=True).as_matrix()
    matrix[:3, 3] = spec["xyz_m"]
    return matrix


class RailView(MechanismView):
    """Use original CAD parts with transforms from the shared workcell FK."""
    LINKS = {"g001": "rail_base", "g002": "rail_slide"}

    def __init__(self, server, model, appearance=None):
        self.model = model
        source = Path(model.config["robot_urdf"]).parent / "mechanism.urdf"
        mechanism = SimpleNamespace(urdf=URDF.load(str(source)), spec={"urdf": str(source)})
        super().__init__(server, mechanism, "/rail", appearance=appearance, kind="rail")
        for group in self.groups:
            group["label"] = {"g001": "导轨固定部分", "g002": "滑台与拖链"}[group["id"]]

    def _refresh_transforms(self):
        for group, handle in self._group_frames.items():
            transform = self.model.transform(self.LINKS[group])
            handle.position = transform[:3, 3]
            handle.wxyz = matrix_to_wxyz(transform[:3, :3])

    def update_cfg(self, configuration):
        self._refresh_transforms()

    @staticmethod
    def replace_merged_visuals(renderer, model):
        # Pinned Viser 1.1.1 creates mesh handles in scene.geometry order.
        # Keep all joint frames, remove only the two superseded merged meshes.
        scene = model.urdf.scene
        remaining = []
        for node, handle in zip(scene.geometry, renderer._meshes):
            parent = node
            while parent not in model.urdf.link_map:
                parent = scene.graph.transforms.parents[parent]
            if parent in RailView.LINKS.values():
                handle.remove()
            else:
                remaining.append(handle)
        renderer._meshes = remaining
