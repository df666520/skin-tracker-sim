"""Absolute, positive mesh scaling in model-local axes, separate from unit conversion."""
from __future__ import annotations

import numpy as np

PIVOTS = {"模型中心": "center", "底面中心": "bottom_center", "模型原点": "origin"}


def validate_scaling(value=None):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - {"uniform", "xyz", "pivot"}:
        raise ValueError("缩放设置仅支持 uniform、xyz、pivot")
    uniform = value.get("uniform", 1.)
    xyz = value.get("xyz", [1., 1., 1.])
    if isinstance(uniform, bool) or not isinstance(uniform, (int, float)):
        raise ValueError("整体缩放比例必须是正数")
    try:
        factors = np.asarray(xyz, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("XYZ 缩放比例必须包含三个正数") from exc
    if (factors.shape != (3,) or not np.isfinite(factors).all()
            or np.any(factors <= 0) or not np.isfinite(uniform) or uniform <= 0
            or not np.isfinite(factors * uniform).all() or np.any(factors * uniform <= 0)):
        raise ValueError("缩放比例必须是有限正数；不能使用零或负数")
    pivot = value.get("pivot", "center")
    if not isinstance(pivot, str) or pivot not in PIVOTS.values():
        raise ValueError("缩放中心必须是模型中心、底面中心或模型原点")
    return {"uniform": float(uniform), "xyz": factors.tolist(), "pivot": pivot}


def scaling_matrix(bounds, value=None):
    spec = validate_scaling(value)
    bounds = np.asarray(bounds, dtype=float)
    pivot = np.zeros(3) if spec["pivot"] == "origin" else bounds.mean(axis=0)
    if spec["pivot"] == "bottom_center":
        pivot[2] = bounds[0, 2]
    factors = spec["uniform"] * np.asarray(spec["xyz"])
    result = np.eye(4)
    result[:3, :3] = np.diag(factors)
    result[:3, 3] = pivot - factors * pivot
    return result
