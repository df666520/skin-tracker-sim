"""Persisted tool features and CAD-local paths, independent of the viewer."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import re
import numpy as np

from .path_orientation import orientation_args
from .path_pose import _from_rpy
from .tool_geometry import validate_features, validate_tcp


def _orientation_array(values):
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("轨迹姿态数据必须为规则的数值数组") from exc


def _validate_definition(path, points):
    """Apply identical shape and rotation checks to live and restorable data."""
    definition = path.get("definition", "position")
    if definition not in ("position", "normal", "pose"):
        raise ValueError("轨迹点定义必须为 position、normal 或 pose")
    for field in ("normals_m", "rpy_deg", "rotations"):
        if path.get(field) is None:
            path.pop(field, None)
    normals = path.get("normals_m")
    if normals is not None:
        normals = _orientation_array(normals)
        if (normals.shape != points.shape or not np.isfinite(normals).all()
                or np.any(np.linalg.norm(normals, axis=1) < 1e-10)):
            raise ValueError("每个轨迹点必须有一个有限且非零的法向")
    rpy = path.get("rpy_deg")
    if rpy is not None:
        rpy = _orientation_array(rpy)
        if rpy.shape != points.shape or not np.isfinite(rpy).all():
            raise ValueError("每个轨迹点必须有三个有限欧拉角")
    rotations = path.get("rotations")
    if rotations is not None:
        rotations = _orientation_array(rotations)
        if (rotations.shape != (len(points), 3, 3) or not np.isfinite(rotations).all()
                or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-7, rtol=0)
                or not np.allclose(np.linalg.det(rotations), 1., atol=1e-7, rtol=0)):
            raise ValueError("轨迹点姿态必须是右手正交旋转矩阵")
    if definition == "normal" and normals is None and rpy is None and rotations is None:
        raise ValueError("位置＋法向轨迹缺少法向数据")
    if definition == "pose" and rpy is None and rotations is None:
        raise ValueError("完整位姿轨迹缺少姿态数据")
    return normals, rpy, rotations


def validate_workbench(value):
    if not isinstance(value, dict):
        raise ValueError("geometry_workbench 必须是对象")
    result = copy.deepcopy(value)
    parent = result.get("parent_link")
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError("TCP 特征必须指定父坐标 parent_link")
    result["features"] = validate_features(result.get("features", []))
    paths = result.setdefault("paths", [])
    if not isinstance(paths, list):
        raise ValueError("轨迹必须是列表")
    seen = set()
    for path in paths:
        if not isinstance(path, dict):
            raise ValueError("每条轨迹必须是对象")
        identifier = path.get("id")
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", identifier) or identifier in seen:
            raise ValueError("轨迹 ID 无效或重复")
        seen.add(identifier)
        if not isinstance(path.get("name"), str) or not path["name"].strip():
            raise ValueError("轨迹名称不能为空")
        if path.get("target") != "skin" or path.get("coordinate_frame") != "source_cad":
            raise ValueError("轨迹必须保存为蒙皮 source_cad 坐标")
        points = np.asarray(path.get("points_m"), dtype=float)
        if points.ndim != 2 or points.shape[1:] != (3,) or not 2 <= len(points) <= 200000 or not np.isfinite(points).all():
            raise ValueError("轨迹需包含 2 至 200000 个有限三维点")
        if not isinstance(path.get("closed"), bool):
            raise ValueError("轨迹 closed 必须是布尔值")
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError("轨迹含连续重复点")
        if path["closed"] and not np.allclose(points[0], points[-1], atol=1e-8, rtol=0):
            raise ValueError("闭合轨迹的首尾点必须一致")
        spacing = path.get("spacing_m")
        if not isinstance(spacing, (int, float)) or not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("轨迹采样间距必须大于零")
        if not isinstance(path.get("mesh_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", path["mesh_sha256"]):
            raise ValueError("轨迹缺少有效模型指纹")
        normals, rpy, rotations = _validate_definition(path, points)
        if "orientation_edit" in path:
            orientation_args(path)
            _validate_definition(path["orientation_edit"]["original"].copy(), points)
            if rotations is None:
                rotations = _from_rpy(rpy, len(points))
            if ("normal_reference_face" in path or normals is None
                    or not np.allclose(normals, rotations[:, :, 2], atol=1e-7, rtol=0)):
                raise ValueError("调整后的轨迹法向必须与完整姿态的 Z 轴一致")
    return result


def validate_geometry_config(config, model=None):
    """Validate before a running scene is reset. Do not mutate the caller."""
    if config.get("tool_tcp") is not None:
        validate_tcp(config["tool_tcp"])
    if not isinstance(config.get("tool_visible",True),bool):
        raise ValueError("tool_visible 必须为 true 或 false")
    if model is not None:
        model.validate_tcp_spec({"parent_link":model.tcp_reference_link,"xyz_m":[0,0,0],"rpy_deg":[0,0,0]})
    workbench = config.get("geometry_workbench")
    if workbench is not None:
        workbench = validate_workbench(workbench)
    assets = config.get("geometry_assets", {})
    if not isinstance(assets, dict) or any(key not in {"tool", "skin"} for key in assets):
        raise ValueError("geometry_assets 仅支持 tool / skin 拓扑文件")
    if assets:
        from .cad_topology import load_topology, load_picker_mesh
        for key, path in assets.items():
            # Legacy tool topology is no longer used by the numeric TCP editor.
            if key != "skin":
                continue
            topology = load_topology(path)
            load_picker_mesh(path, topology)
            # Validate the actual displayed source before replacing a live scene.
            mesh_path = (config.get("workpiece_setup") or {}).get("skin_mesh")
            if mesh_path is None or not Path(mesh_path).is_file():
                raise ValueError("当前场景没有可关联 CAD 拓扑的蒙皮网格")
            if hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest() != topology["source"]["mesh_sha256"]:
                raise ValueError("蒙皮的 CAD 拓扑与显示网格不匹配")
            if workbench is not None:
                for route in workbench["paths"]:
                    if route["target"] == key and route["mesh_sha256"] != topology["source"]["mesh_sha256"]:
                        raise ValueError("保存的轨迹与当前蒙皮模型不匹配，请重新提取")
    if workbench and workbench["paths"] and "skin" not in assets:
        raise ValueError("已有轨迹需要关联的蒙皮 CAD 拓扑文件")
