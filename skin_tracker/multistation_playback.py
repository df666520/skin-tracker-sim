"""Replay the verified joint samples of an offline multi-station plan in Viser."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
import math

import numpy as np


@dataclass
class _Phase:
    kind: str
    label: str
    frames: np.ndarray


MOTION_LABELS = {
    "approach": "轴向落刀", "lead_in": "切向进刀", "lead_out": "切向退刀",
    "retract": "轴向抬刀", "transfer": "空移",
}
CURVE_NAMES = {"line": "直线", "circle": "圆弧", "other": "曲线", "path": "轨迹"}


def _frames(samples):
    if not isinstance(samples, list) or not samples:
        raise ValueError("此加工段或转移缺少已验证的关节样点")
    columns = []
    try:
        for key, width in (("rail_m", 1), ("arm_deg", 6), ("sts_rad", 2), ("tracker_rad", 2)):
            column = np.asarray([sample[key] for sample in samples], dtype=float)
            expected = (len(samples),) if key == "rail_m" else (len(samples), width)
            if column.shape != expected or not np.isfinite(column).all():
                raise ValueError
            columns.append(column.reshape(len(samples), width))
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("规划样点的导轨、机械臂、STS 或跟踪仪关节数据无效") from exc
    return np.column_stack(columns)


def _motion_phases(move, heading):
    records = move.get("samples") if isinstance(move, dict) else None
    anchors = _frames(records)
    stages = []
    start = 0
    for kind, group in groupby(records, key=lambda sample: sample.get("phase")):
        end = start + sum(1 for _ in group)
        if kind is not None and kind not in MOTION_LABELS:
            raise ValueError("规划样点的运动阶段无效")
        # Older in-memory plans may only identify the whole transition.
        stages.append(_Phase(kind or "transfer", f"{MOTION_LABELS.get(kind, '站间转移')} · {heading}",
                             anchors[start:end]))
        start = end
    return stages


def _ordered_phases(plan):
    if isinstance(plan, dict) and plan.get("planning_mode") == "line_assignment":
        raise ValueError("请选择一个已分配的切削段进行单段回放")
    if not isinstance(plan, dict) or not plan.get("success"):
        raise ValueError("请先获得覆盖完整轮廓的可行方案")
    cuts, transfers = plan.get("segments"), plan.get("transfers")
    if not isinstance(cuts, list) or not cuts or not isinstance(transfers, list) or len(transfers) != len(cuts)-1:
        raise ValueError("规划的加工段与转移段数量不匹配")
    if ("entry" in plan) != ("exit" in plan):
        raise ValueError("规划缺少首段进刀或末段退刀")
    chunks = []
    if "entry" in plan:
        chunks.append(_motion_phases(plan["entry"], "首段进刀"))
    for i, cut in enumerate(cuts):
        if not isinstance(cut, dict):
            raise ValueError("加工段数据无效")
        station = str(cut.get("station_name", f"站位 {i+1}"))
        frames = _frames(cut.get("samples"))
        if i:
            heading = f"{cuts[i-1].get('station_name', '上一站位')} → {station}"
            chunks.append(_motion_phases(transfers[i-1], heading))
        kind = CURVE_NAMES.get(cut.get("kind"), "")
        chunks.append([_Phase("cut", f"{kind}切削段 {i+1}/{len(cuts)} · {station}", frames)])
    if "exit" in plan:
        chunks.append(_motion_phases(plan["exit"], "末段退刀"))
    for previous, following in zip(chunks, chunks[1:]):
        if not np.allclose(previous[-1].frames[-1], following[0].frames[0], atol=1e-8, rtol=0):
            raise ValueError("切削与进退刀或转移的导轨、机器人或测量关节状态不连续")
    return [stage for chunk in chunks for stage in chunk]


class MultiStationPlayback:
    """A display clock at 30 recorded samples/s. Only the simulation loop calls it."""
    def __init__(self, sim):
        self.sim = sim
        self.active = self.paused = False
        self.progress = 0.
        self.status = "待回放"
        self.motion_token = None
        self._final_frame = self._hold_first = False
        self._phases = []
        self._speed = 1.

    @property
    def use_recorded_angles(self):
        return self.active or self._final_frame

    @property
    def sample_phase(self):
        return self._phases[self._phase].kind if self.use_recorded_angles else None

    @property
    def speed(self):
        return self._speed

    @speed.setter
    def speed(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("回放倍率必须为有限正数")
        self._speed = float(value)

    def _ready(self):
        sim = self.sim
        if not self._paper and (sim.model.attachment is None or sim.model.tracker_device is None):
            raise ValueError("回放需要已配置的 STS 和激光跟踪仪")
        if (sim.playing or sim.entry is not None or sim.transfer is not None
                or sim.execution.active or sim.execution.paused or sim.tcp_drag.enabled
                or sim.path_manager.active or sim.closed_loop.comparison.active
                or sim.calibration.active or sim.multistation.active):
            raise ValueError("请先结束当前运动、拖动或规划计算，再回放多站位方案")

    def start(self, result):
        phases = _ordered_phases(result)
        completion = ("多站位回放完成 · 末段已抬刀" if phases[-1].kind == "retract"
                      else "多站位回放完成 · 已到达轮廓终点")
        self._start(phases, completion, paper=result.get("solver_mode") == "mdg_paper")

    def start_segment(self, result, segment_index):
        """Position at the first recorded cut sample and replay this allocation only."""
        if (not isinstance(result, dict) or result.get("planning_mode") != "line_assignment"
                or not result.get("success")):
            raise ValueError("请先完成站位分配")
        segments = result.get("segments")
        if (not isinstance(segments, list) or type(segment_index) is not int
                or not 0 <= segment_index < len(segments)):
            raise ValueError("请选择要回放的切削段")
        segment = segments[segment_index]
        paper = result.get("solver_mode") == "mdg_paper"
        if not isinstance(segment, dict) or segment.get("kind") != ("path" if paper else "line"):
            raise ValueError("请选择已分配的切削段")
        samples = segment.get("samples")
        frames = _frames(samples)
        if (any(s.get("phase") != "cut" for s in samples)
                or not np.allclose(frames[:, 0], frames[0, 0], rtol=0., atol=1e-9)):
            raise ValueError("所选段须仅包含同一站位的切削样点")
        station = segment.get("station_name", "")
        heading = "离散刀位段" if paper else "直线分配段"
        label = f"{heading} {segment_index + 1} · {station}"
        self._start([_Phase("cut", label, frames)], f"{label} · 单段回放完成", paper=paper)

    def _start(self, phases, completion, *, paper=False):
        if self.active:
            raise ValueError("已有多站位回放，请先停止或继续当前回放")
        self._paper = paper
        self._ready()
        self._completion = completion
        self._phases = phases
        self._total = sum(len(phase.frames) for phase in phases)
        self._phase = self._index = self._offset = 0
        self._credit = 0.
        self.progress = 0.
        self._hold_first = True
        self._final_frame = self.paused = False
        self._show()
        self.motion_token = object()
        self.active = True

    def _show(self):
        phase = self._phases[self._phase]
        frame = phase.frames[self._index]
        sim = self.sim
        if sim.model.tracker_device is not None:
            sim.model.tracker_device.update(frame[9:11])
        sim.rail = float(frame[0])
        sim.arm = frame[1:7].copy()
        sim.yaw, sim.pitch = frame[7:9]
        sim.phase = self.status = f"多站位回放 · {phase.label}"
        self.progress = (self._offset+self._index) / max(1, self._total-1)
        sim.dirty = True

    def pause(self, reason="已暂停多站位回放"):
        if self.active and not self.paused:
            self.paused = True
            self.motion_token = None
            self.sim.phase = self.status = f"{reason} · {self._phases[self._phase].label}"
            self.sim.dirty = True

    def resume(self):
        if not self.paused:
            raise ValueError("没有暂停中的多站位回放")
        self._ready()
        sim = self.sim
        tracker = sim.model.tracker_device
        current = np.r_[sim.rail, sim.arm, sim.yaw, sim.pitch, tracker.angles if tracker is not None else np.zeros(2)]
        if not np.allclose(current, self._phases[self._phase].frames[self._index], atol=1e-8, rtol=0):
            self.stop("暂停期间位姿已改变，请重新开始回放")
            raise ValueError(self.status)
        self.paused = False
        self.motion_token = object()
        self._credit = 0.
        self._show()

    def stop(self, reason="已停止多站位回放"):
        if self.use_recorded_angles:
            self.sim.phase = reason
            self.sim.dirty = True
        self.status = reason
        self.progress = 0.
        self.motion_token = None
        self.active = self.paused = self._final_frame = False
        self._phases.clear()

    def tick(self, dt):
        if not self.active:
            self._final_frame = False
            return False
        if self.paused:
            return True
        # start() and tick() can occur before the same render. Show the first
        # verified sample before advancing, including at high playback rates.
        if self._hold_first:
            self._hold_first = False
            return True
        self._credit += max(0., float(dt)) * 30. * self.speed
        advance = int(self._credit)
        if advance == 0:
            return True
        remaining = len(self._phases[self._phase].frames) - self._index - 1
        if remaining:
            count = min(remaining, advance)
            self._index += count
            self._credit -= count
        elif self._phase+1 < len(self._phases):
            # Every phase gets a displayed first and last sample even if a
            # delayed render would skip a short retraction/approach entirely.
            self._offset += self._index+1
            self._phase += 1
            self._index = 0
            self._credit -= 1
        self._show()
        if self._offset + self._index == self._total-1:
            self.active = False
            self.motion_token = None
            self._final_frame = True
            self.progress = 1.
            self.sim.phase = self.status = self._completion
        return True
