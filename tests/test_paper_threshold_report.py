"""Standalone threshold reports preserve the distinction between the two screens."""
from copy import deepcopy

import numpy as np

from skin_tracker.multistation_posture import CuttingPosture
from skin_tracker.interface_language import _markup
from skin_tracker.paper_threshold_report import build_report, panel_summary
from skin_tracker.paper_thresholds import analyze_thresholds


def _data(empty=False):
    settings = dict(min_joint_margin_deg=3., min_position_isotropy=.18, min_stiffness_n_mm=550.,
                    mdg_joint_speeds_deg_s=[30.] * 6, feed_mm_s=25.)
    posture = CuttingPosture(5., .345678912345, 755.)
    layers = [{} if empty else {(0, 0): (np.zeros(6), posture)} for _ in range(3)]
    data = analyze_thresholds(layers, [0, 1, 2], settings, lambda: None)
    layers[1] = {}
    checked = analyze_thresholds(layers, [0, 1, 2], settings, lambda: None, sweep=False)
    data["context"] = dict(path_name='edge<script>"A"</script>', points=3, stations=["A & B", "<i>S1</i>"],
                           settings=settings, gamma_step_deg=2., total=1080, ik_success=0 if empty else 3,
                           nonsingular=0 if empty else 3, ik_calls=0, ik_hits=1080,
                           elapsed_s=1.23, verified=checked["current"])
    return data


def test_english_report_distinguishes_screen_and_checks_and_escapes_text():
    data = _data()
    initial = deepcopy(data)
    report = build_report(data, "en")
    assert data == initial
    assert '<html lang="en">' in report and '<meta charset="utf-8">' in report
    assert 'edge&lt;script&gt;&quot;A&quot;&lt;/script&gt;' in report
    assert "A &amp; B" in report and "&lt;i&gt;S1&lt;/i&gt;" in report
    assert "<script" not in report and "http://" not in report and "https://" not in report
    summary = report.split("</header>")[0]
    assert "Kinematic screen" in summary and "Connected" in summary
    assert "After collision checks" in summary and "Gap at P2" in summary
    assert "alignment" not in report and "initial joint angles" in report
    assert "rejected near the gap" in summary
    assert "1,080" in summary and "1.23 s" in summary
    assert report.count('aria-current="true"') == 4
    assert "0.345678912345" in report
    assert "contour-normal stiffness" in report and "original limits" in report
    assert "exact station counts" in report and "Rejections may overlap" in report


def test_roll_range_and_actual_samples_include_wrapped_and_fixed_angles():
    data = _data()
    assert "Roll range" not in build_report(data, "en")
    data["context"].update(gamma_start_deg=358., gamma_end_deg=3., sampled_angles_deg=[358., 0., 2.])
    report = build_report(data, "en")
    assert "Roll range</span> 358° → 3°" in report
    assert "Angle count</span> <strong>3</strong>" in report
    assert "Show sampled angles" in report and "358°, 0°, 2°" in report
    panel = _markup(panel_summary(data))
    assert "Roll range" in panel and "358° → 3°" in panel and "Angle count" in panel
    assert "358°, 0°, 2°" not in panel
    data["context"].update(gamma_start_deg=-7.5, gamma_end_deg=-7.5, sampled_angles_deg=[-7.5])
    assert "固定冗余角</span> -7.5°" in build_report(data)
    assert "Fixed roll</span> -7.5°" in _markup(panel_summary(data))


def test_chinese_report_with_no_reachable_nodes_or_percentiles():
    report = build_report(_data(empty=True))
    assert '<html lang="zh-CN">' in report
    assert "断于 P1" in report and "— / — / —" in report
    assert "仅调整此项，所有已测取值均未连通" in report
    assert "逐点覆盖上限" in report and "单项排除数可重叠" in report
    assert "请勿据此提高设备限速" in report
    assert "只调整速度无法补充节点" in report
    assert "最高" not in report and "None" not in report and "nan%" not in report


def test_summary_only_without_path_name_or_scan():
    data = _data()
    data["context"].pop("path_name")
    data.update(scans={}, metrics={})
    report = build_report(data)
    assert "加工轨迹" in report and "单参数扫描" not in report
    assert report.count("<table>") == 1


def test_reports_show_partial_disk_reuse_and_new_collision_samples():
    data = _data()
    ctx = data["context"]
    ctx["timing"] = dict(model_worker_s=.123, collision_worker_s=.234, scan_s=.8)
    cache = ctx["ik_cache"] = dict(collision_source="disk", verification_reused=False,
                                   reused_safety_samples=2500, new_safety_samples=45, collisions_saved=True)
    for text in (_markup(panel_summary(data)), build_report(data, "en")):
        assert "Model updates" in text and "0.123 s" in text
        assert "Reused collision checks from disk" in text and "2,500 reused · 45 new" in text
        assert "Collision results saved to disk." in text and "alignment" not in text
    assert "碰撞校核后" in panel_summary(data)
    cache.update(collision_source="memory", verification_reused=True, new_safety_samples=0, collisions_saved=None)
    for text in (_markup(panel_summary(data)), build_report(data, "en")):
        assert "Reused collision checks from memory" in text and "2,500 reused · 0 new" in text
        assert "Model updates" not in text and "0.234 s" not in text
        assert "Collision results saved" not in text
    cache.update(collision_source="computed", verification_reused=False, reused_safety_samples=0,
                 new_safety_samples=1, collisions_saved=False)
    assert "Could not save collision results to disk." in _markup(panel_summary(data))
    assert "碰撞结果未能写入磁盘。" in build_report(data)


def test_reports_keep_historical_alignment_timings_separate():
    data = _data()
    data["context"]["timing"] = dict(alignment_worker_s=.321, collision_worker_s=.456, scan_s=.2)
    report = build_report(data, "en")
    assert "With alignment and collision checks" in report and "initial joint angles" not in report
    assert "Alignment and model updates" in report and "0.321 s" in report
    assert "Alignment and model updates" in _markup(panel_summary(data))
