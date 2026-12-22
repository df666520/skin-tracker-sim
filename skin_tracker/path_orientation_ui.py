"""Preview and commit tool frames on one selected trajectory."""
from __future__ import annotations

import html
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import matrix_to_wxyz
from .path_orientation import adjusted_path, orientation_args, preview_rotation, restore_path


MODES = {"统一世界姿态": "fixed", "相对原姿态 · 局部轴": "local", "相对原姿态 · 世界轴": "world"}
_HINTS = {
    "fixed": "所有刀位采用同一世界姿态，XYZ 不变。",
    "local": "绕每个原始刀位的局部轴偏转，XYZ 不变。",
    "world": "绕世界轴偏转各点的原始姿态，XYZ 不变。",
}


class PathOrientationEditor:
    def __init__(self, manager):
        self.manager = manager
        sim = manager.sim
        gui = sim.server.gui
        with gui.add_folder("整条轨迹姿态", expand_by_default=False):
            self.info = gui.add_html("")
            self.mode = sim.watch(gui.add_dropdown("调整方式", list(MODES)), "paths:orientation_mode")
            self.angles = [sim.watch(gui.add_number(
                f"R{axis} / °", 0., min=-360., max=360., step=.1,
                hint="依次绕固定 X、Y、Z 轴旋转，角度单位为度。"), "paths:orientation_angle")
                for axis in "xyz"]
            self.read = sim.button("使用选中点的世界姿态", "paths:orientation_read")
            self.preview_button = sim.button("预览姿态", "paths:orientation_preview")
            self.apply = sim.button("应用到整条轨迹", "paths:orientation_apply",
                                    hint="写入当前轨迹并保存场景。可恢复首次修改前的姿态。")
            self.restore = sim.button("恢复原始姿态", "paths:orientation_restore",
                                      hint="恢复首次修改前的轨迹点定义和姿态，并保存场景。")
        self.frames = []
        self.path = None
        self.previewing = False
        self._cache_key = None
        self.reset(None)

    def _values(self, mode, angles):
        self.mode.value = next(k for k, v in MODES.items() if v == mode)
        for handle, angle in zip(self.angles, angles, strict=True):
            handle.value = float(angle)

    def _summary(self):
        if self.path is None:
            self.info.content = "请展开轨迹或选择轨迹点。"
            return
        path = self.path
        state = "预览中，尚未应用" if self.previewing else "修改角度可预览"
        self.info.content = (
            '<div style="font-size:12px;margin:3px 9px;color:#365d7a">'
            f'<strong>{html.escape(path["id"])}</strong> · <span>{state}</span>'
            f'<div>{_HINTS[MODES[self.mode.value]]}</div></div>')
        self.apply.disabled = not self.previewing
        self.preview_button.label = "取消预览" if self.previewing else "预览姿态"

    def reset(self, path):
        self._cache_key = None
        for frame in self.frames:
            frame.visible = False
        if self.previewing:
            self.manager.sim.geometry.draw_path()
        self.path, self.previewing = path, False
        self.preview_button.label = "预览姿态"
        for control in (self.mode, *self.angles, self.read, self.apply, self.preview_button, self.restore):
            control.disabled = path is None
        if path is not None:
            original = path.get("orientation_edit", {}).get("original", path)
            position_only = original.get("definition", "position") == "position"
            self.mode.disabled = position_only
            self.read.disabled = path.get("definition", "position") == "position"
            self.restore.disabled = "orientation_edit" not in path
            self._values(*orientation_args(path))
        self._summary()

    def _inputs(self):
        values = [float(handle.value) for handle in self.angles]
        if not all(-360. <= v <= 360. for v in values):
            raise ValueError("Rx、Ry、Rz 必须在 −360° 到 360° 之间")
        return MODES[self.mode.value], values

    def preview(self, path, index, world, visible):
        """Return the selected world rotation and draw a few additional sample frames."""
        if self.path is not path:
            self.reset(path)
        if not self.previewing:
            return None
        mode, angles = self._draft
        key = index, world.tobytes(), mode, tuple(angles)
        if self._cache_key != key:
            points = path["points_m"]
            count = len(points) - int(path.get("closed", False))
            sample = np.linspace(0, count-1, min(7, count), dtype=int)
            indices = np.r_[index, sample[sample != index]]
            positions = np.array([points[i] for i in indices]) @ world[:3, :3].T + world[:3, 3]
            rotations = preview_rotation(path, world, indices, mode, angles)
            self._rotation = rotations[0]
            self._shown = 0
            # Keep the original, larger selected-point frame legible on short cuts.
            drawn = [positions[0]]
            for pos, rotation in zip(positions[1:], rotations[1:], strict=True):
                if np.min(np.linalg.norm(drawn - pos, axis=1)) < .145:
                    continue
                if self._shown == len(self.frames):
                    self.frames.append(self.manager.sim.server.scene.add_frame(
                        f"/path_manager/orientation/{self._shown}", axes_length=.11,
                        axes_radius=.003, visible=False))
                frame = self.frames[self._shown]
                frame.position = pos
                frame.wxyz = matrix_to_wxyz(rotation)
                self._shown += 1
                drawn.append(pos)
            self._cache_key = key
        for i, frame in enumerate(self.frames):
            frame.visible = visible and i < self._shown
        # The geometry workbench normally shows the stored frame at this same point.
        geometry = self.manager.sim.geometry
        if geometry.path_map.get(geometry.path_choice.value) is path:
            geometry.path_frame.visible = geometry.path_normal.visible = False
        return self._rotation

    def dispatch(self, op):
        owner = self.manager
        if owner.selected is None:
            raise ValueError("请展开轨迹或选择轨迹点。")
        identifier, index = owner.selected
        path = owner.path(identifier)
        if path is not self.path:
            self.reset(path)
            raise ValueError("轨迹已变化，请重新设置姿态。")
        if op == "orientation_preview" and self.previewing:
            self.reset(path)
            return
        if op in ("orientation_apply", "orientation_restore"):
            if op == "orientation_apply":
                if not self.previewing:
                    raise ValueError("请先预览姿态。")
                edited = adjusted_path(path, owner.world(path), *self._draft)
            else:
                if "orientation_edit" not in path:
                    return
                edited = restore_path(path)
            owner.replace_orientation(edited, restored=op == "orientation_restore")
            return
        if op in ("orientation_mode", "orientation_read"):
            mode = "fixed" if op == "orientation_read" else MODES[self.mode.value]
            saved, angles = orientation_args(path)
            if mode == "fixed" and (saved != mode or op == "orientation_read"):
                from .path_manager import point_target
                target, _ = point_target(path, index, owner.world(path))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    angles = Rotation.from_matrix(target[:3, :3]).as_euler("xyz", degrees=True)
            elif mode != saved:
                angles = [0.] * 3
            self._values(mode, angles)
        elif op not in ("orientation_angle", "orientation_preview"):
            return
        self._draft = self._inputs()
        self.previewing = True
        self._summary()
