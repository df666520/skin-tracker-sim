"""JSON scene persistence. Relative asset paths are relative to the JSON file."""
from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .appearance import validate_appearance
from .workpiece import validate_setup
from .robot_errors import validate_robot_errors
from .stations import validate_stations

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.json"
STS_CONFIG = ROOT / "configs" / "sts_scene.json"
KR300_CONFIG = ROOT / "configs" / "kr300_scene.json"
MESH_SLOTS = ("rail_fixed", "carriage", "tracker_body", "tracker_head", "workpiece")
WORKPIECE_CLEARANCE_KEY = "transfer_workpiece_clearance_mm"


def vector(value, size, name):
    out = np.asarray(value, dtype=float)
    if out.shape != (size,) or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} 必须包含 {size} 个有限数值")
    return out


def load_config(path: str | Path) -> dict:
    source = Path(path).expanduser().resolve()
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    data["robot_urdf"] = str((source.parent / data["robot_urdf"]).resolve())
    if not Path(data["robot_urdf"]).is_file():
        raise ValueError(f"找不到 URDF: {data['robot_urdf']}")
    if len(data["arm_joints"]) != 6 or len(set(data["arm_joints"])) != 6:
        raise ValueError("arm_joints 必须列出六个不同关节")
    vector(data["initial_arm_deg"], 6, "initial_arm_deg")
    if "robot_base_rpy_deg" in data:
        vector(data["robot_base_rpy_deg"], 3, "robot_base_rpy_deg")
    if "rail_installation" in data:
        from .rail_setup import validate_installation
        data["rail_installation"] = validate_installation(data["rail_installation"])
    if "rail_appearance" in data:
        data["rail_appearance"] = validate_appearance(data["rail_appearance"])
    vector(data["tracker_position_m"], 3, "tracker_position_m")
    lo, hi = vector(data["rail_limits_m"], 2, "rail_limits_m")
    if lo >= hi:
        raise ValueError("导轨下限必须小于上限")
    data["stations_m"], data["station_names"] = validate_stations(data)
    if not lo <= data["initial_rail_m"] <= hi:
        raise ValueError("初始导轨位置超限")
    pl, pu = vector(data["target_pitch_limits_deg"], 2, "target_pitch_limits_deg")
    if not -90 <= pl < pu <= 90:
        raise ValueError("第一版靶标俯仰限位应位于 [-90, 90] 度内")
    target = vector(data.get("initial_target_deg", [0, 0]), 2, "initial_target_deg")
    if not pl - 1e-8 <= target[1] <= pu + 1e-8:
        raise ValueError("初始靶标俯仰角超出场景限位")
    if not isinstance(data.get("auto_aim", True), bool):
        raise ValueError("auto_aim 必须为 true 或 false")
    if not isinstance(data.get("tool_visible", True), bool):
        raise ValueError("tool_visible 必须为 true 或 false")
    # Older scenes have no measurement display preferences.
    for key in ("show_laser_tracker", "show_sts", "show_laser_beam", "show_tracking_annotations"):
        if not isinstance(data.setdefault(key, False), bool):
            raise ValueError(f"{key} 必须为 true 或 false")
    if "robot_parameter_errors" in data:
        data["robot_parameter_errors"]=validate_robot_errors(data["robot_parameter_errors"])
    if WORKPIECE_CLEARANCE_KEY in data:
        from .multistation_geometry import validate_workpiece_clearance_mm
        data[WORKPIECE_CLEARANCE_KEY] = validate_workpiece_clearance_mm(data[WORKPIECE_CLEARANCE_KEY])
    if "closed_loop" in data:
        from .closed_loop import validate_settings
        data["closed_loop"]=validate_settings(data["closed_loop"])
    if "system_calibration" in data:
        from .calibration import validate_calibration
        data["system_calibration"]=validate_calibration(data["system_calibration"])
        root = data["system_calibration"]["source_root"]
        data["system_calibration"]["source_root"] = str((source.parent / root).resolve())
    if "multistation_planning" in data:
        from .multistation_engine import validate_settings as validate_multistation
        data["multistation_planning"] = validate_multistation(data["multistation_planning"], for_execution=False)
    for slot, spec in data.get("meshes", {}).items():
        if slot not in MESH_SLOTS:
            raise ValueError(f"未知模型插槽: {slot}")
        spec["path"] = str((source.parent / spec["path"]).resolve())
        validate_mesh_spec(spec)
    data.setdefault("meshes", {})
    if data.get("workpiece_setup") is not None:
        spec = data["workpiece_setup"]
        if (not isinstance(spec, dict) or not isinstance(spec.get("skin_mesh"), str)
                or not isinstance(spec.get("fixture_meshes"), list)
                or any(not isinstance(path, str) for path in spec["fixture_meshes"])):
            raise ValueError("workpiece_setup 必须包含蒙皮路径和夹具路径列表")
        spec["skin_mesh"] = str((source.parent / spec["skin_mesh"]).resolve())
        spec["fixture_meshes"] = [str((source.parent / path).resolve()) for path in spec["fixture_meshes"]]
        validate_setup(spec)
        if "workpiece" in data["meshes"]:
            raise ValueError("已启用加工平台装配，不能同时使用 workpiece 静态替换插槽")
    if data.get("attached_target"):
        spec = data["attached_target"]
        spec["urdf"] = str((source.parent / spec["urdf"]).resolve())
        if not Path(spec["urdf"]).is_file():
            raise ValueError(f"找不到 STS 机构: {spec['urdf']}")
        if spec.get("mount_plate") is not None:
            plate = spec["mount_plate"]
            if isinstance(plate, dict) and "mesh_path" in plate:
                plate["mesh_path"] = str((source.parent / plate["mesh_path"]).resolve())
            validate_mount_plate(spec["mount_plate"])
    if data.get("tracker_mechanism"):
        spec = data["tracker_mechanism"]
        spec["urdf"] = str((source.parent / spec["urdf"]).resolve())
        if not Path(spec["urdf"]).is_file():
            raise ValueError(f"找不到跟踪仪机构: {spec['urdf']}")
    for key in ("attached_target", "tracker_mechanism"):
        if data.get(key) and "appearance" in data[key]:
            data[key]["appearance"] = validate_appearance(data[key]["appearance"])
    assets = data.get("geometry_assets", {})
    if not isinstance(assets, dict) or any(key not in {"tool", "skin"} for key in assets):
        raise ValueError("geometry_assets 仅支持 tool / skin 拓扑文件")
    for key, path in assets.items():
        if not isinstance(path, str):
            raise ValueError("CAD 拓扑路径必须是字符串")
        assets[key] = str((source.parent / path).resolve())
    if data.get("geometry_workbench") is not None:
        from .geometry_state import validate_workbench
        data["geometry_workbench"] = validate_workbench(data["geometry_workbench"])
    return data


def validate_mount_plate(spec):
    """A rigid plate expressed in the same parent frame as the STS mount."""
    if not isinstance(spec, dict):
        raise ValueError("mount_plate 必须是连接板参数对象")
    if np.any(vector(spec.get("size_m"), 3, "连接板尺寸") <= 0):
        raise ValueError("连接板三个尺寸必须为正数")
    vector(spec.get("xyz_m"), 3, "连接板中心")
    vector(spec.get("rpy_deg", [0, 0, 0]), 3, "连接板旋转")
    validate_appearance({"part_colors": {"plate": spec.get("color", [170, 184, 200])}})
    if "mesh_path" in spec:
        validate_mesh_spec({"path": spec["mesh_path"]})


def validate_mesh_spec(spec):
    from .mesh_scaling import validate_scaling
    if not Path(spec["path"]).is_file():
        raise ValueError(f"找不到模型: {spec['path']}")
    if Path(spec["path"]).suffix.lower() not in {".stl", ".obj", ".glb", ".gltf", ".ply"}:
        raise ValueError("支持 STL / OBJ / GLB / glTF / PLY；STEP 请先转换")
    if not np.isfinite(spec.get("scale", 1.0)) or spec.get("scale", 1.0) <= 0:
        raise ValueError("模型缩放必须是正数")
    vector(spec.get("xyz", [0, 0, 0]), 3, "xyz")
    vector(spec.get("rpy_deg", [0, 0, 0]), 3, "rpy_deg")
    validate_scaling(spec.get("scaling"))


def save_config(data: dict, path: str | Path) -> Path:
    target = Path(path).expanduser().resolve()
    if target.suffix.lower() != ".json":
        raise ValueError("场景文件应以 .json 结尾")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Absolute asset paths preserve references when saving into another folder.
    atomic_json(data, target)
    return target


def atomic_json(data, target):
    """Replace only after a complete write; an interrupted save keeps the old file."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(copy.deepcopy(data), ensure_ascii=False, indent=2, allow_nan=False)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                         prefix=target.stem+"_", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def session_file(port=8080):
    return ROOT / "outputs" / f"last_scene_{port}.json"


def remember_scene(scene, session):
    atomic_json({"scene": str(Path(scene).resolve())}, session)


def startup_config(session=None):
    """An explicit --config bypasses this; ports keep independent recent scenes."""
    session = session_file() if session is None else Path(session)
    if session.is_file():
        try:
            path = Path(json.loads(session.read_text(encoding="utf-8"))["scene"])
            if path.is_file():
                return path
        except (ValueError, KeyError, TypeError):
            pass
    saved = ROOT / "configs" / "saved_kr300_scene.json"
    return saved if saved.is_file() else KR300_CONFIG
