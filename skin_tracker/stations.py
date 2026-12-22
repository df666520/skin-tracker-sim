"""Named rail stations, compatible with legacy scenes containing only positions."""
from __future__ import annotations

import numpy as np


def station_names(config):
    return list(config.get("station_names", [f"S{i+1}" for i in range(len(config["stations_m"]))]))


def validate_stations(config):
    positions = np.asarray(config["stations_m"], dtype=float)
    lo, hi = config["rail_limits_m"]
    if positions.ndim != 1 or len(positions) < 2 or not np.all(np.isfinite(positions)):
        raise ValueError("至少需要两个有效站位")
    if np.any(positions < lo) or np.any(positions > hi) or np.any(np.diff(positions) <= 0):
        raise ValueError("站位必须递增且位于导轨范围内")
    names = config.get("station_names", [f"S{i+1}" for i in range(len(positions))])
    if not isinstance(names, list) or len(names) != len(positions):
        raise ValueError("站位名称必须与站位位置一一对应")
    if any(not isinstance(name, str) or not name.strip() or name != name.strip()
           or len(name) > 40 or any(ord(c) < 32 for c in name) for name in names):
        raise ValueError("站位名称需为 1～40 个字符，不能包含首尾空白或换行")
    if len(set(names)) != len(names):
        raise ValueError("站位名称不能重复")
    return positions.tolist(), list(names)


def next_station_name(config):
    names = set(station_names(config))
    index = 1
    while f"S{index}" in names:
        index += 1
    return f"S{index}"


def station_labels(config):
    return [f"{name} · {position:.4f} m"
            for name, position in zip(station_names(config), config["stations_m"])]


def added_station(config, name, position_m):
    """Validate before mutation; sort names and positions together."""
    positions, names = validate_stations(config)
    name = name.strip()
    if name in names:
        raise ValueError(f"站位名称“{name}”已存在，请换一个名称")
    lo, hi = config["rail_limits_m"]
    if not np.isfinite(position_m) or not lo <= position_m <= hi:
        raise ValueError(f"站位位置必须在 {lo*1000:g}～{hi*1000:g} mm 的导轨行程内")
    if any(abs(position_m - old) < 1e-6 for old in positions):
        raise ValueError("该导轨位置已存在站位，请选择其他位置")
    entries = sorted(zip(positions + [float(position_m)], names + [name]))
    candidate = dict(config, stations_m=[p for p, _ in entries], station_names=[n for _, n in entries])
    validate_stations(candidate)
    return candidate["stations_m"], candidate["station_names"], candidate["station_names"].index(name)


def removed_station(config, label):
    """Remove the selected name and coordinate together, keeping the other names stable."""
    positions, names = validate_stations(config)
    if len(positions) <= 2:
        raise ValueError("至少需要保留两个站位。")
    labels = station_labels(config)
    if label not in labels:
        raise ValueError("所选站位已变更，请重新选择。")
    index = labels.index(label)
    deleted = positions.pop(index)
    names.pop(index)
    nearest = min(range(len(positions)), key=lambda i: abs(positions[i] - deleted))
    return positions, names, nearest
