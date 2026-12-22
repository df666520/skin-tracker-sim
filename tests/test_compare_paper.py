import csv
import json

import numpy as np
import pytest

from skin_tracker import compare_paper


@pytest.mark.parametrize("override", [
    {"original_indices": [0, 4]}, {"original_indices": [0, 1, 1]},
    {"original_indices": [1, 0]}, {"original_indices": [True, 2]},
    {"original_index_base": 1}, {"original_point_count": 3},
    {"path_id": "wrong"}, {"closed": False},
])
def test_invalid_indices_rejected(tmp_path, override):
    path = tmp_path / "samples.json"
    path.write_text(json.dumps({"inputs": {"original_indices": [0, 2], **override}}), encoding="utf-8")
    with pytest.raises(ValueError):
        compare_paper._indices(path, "example", 4, True)


@pytest.mark.parametrize("saved, options, expected", [
    ({}, [], (0., 360., 8)),
    (dict(gamma_start_deg=330., gamma_end_deg=30.), [], (330., 30., 2)),
    (dict(gamma_start_deg=-45., gamma_end_deg=45.), ["--gamma-start", "0"], (0., 45., 2)),
    (dict(gamma_start_deg=-45., gamma_end_deg=45.), ["--gamma-end", "-45"], (-45., -45., 1)),
    ({}, ["--gamma-start", "-90", "--gamma-end", "90"], (-90., 90., 5)),
])
def test_comparison_reuses_one_graph_and_exports_all_fronts(tmp_path, monkeypatch, saved, options, expected):
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps({"multistation_planning": saved}), encoding="utf-8")
    sample = tmp_path / "samples.json"
    sample.write_text(json.dumps({"inputs": {"original_indices": [0, 2, 3]}}), encoding="utf-8")
    output = tmp_path / "report"
    frames = np.arange(64).reshape(4, 4, 4)
    geometry = object()
    monkeypatch.setattr(compare_paper, "_snapshot",
                        lambda *_: (dict(stations_m=[1., 2., 3.]), frames, True, geometry))
    calls = []

    def solver(config, selected, *, closed, settings, safety_factory, progress, comparison_seeds):
        calls.append(comparison_seeds)
        assert closed and safety_factory is geometry
        assert np.array_equal(selected, frames[[0, 2, 3]])
        assert settings["paper_method"] == "compare_nsga2" and settings["mdg_graph_mode"] == "compare"
        assert settings["nsga_seed"] == 7 and settings["gamma_step_deg"] == 45.
        assert (settings["gamma_start_deg"], settings["gamma_end_deg"]) == expected[:2]
        # Tied objectives can have different station counts in the two graphs.
        dense = [dict(time_s=120., mean_stiffness_n_mm=1000., station_count=3)]
        pair = dict(dense_dp_s=.5, sparse_dp_s=.1, same_objectives=True,
                    same_witnesses=False, dense_front=dense)
        graph = dict(shared_build_s=2., dp_s=.1, comparison=pair,
                     reference_front=[dict(dense[0], station_count=2)])
        runs = [dict(seed=seed, population_size=80, generations=100, evaluations=8080, search_s=.3,
                     front=[dict(time_s=120.+seed, mean_stiffness_n_mm=990., station_count=2,
                                 cuts=object())], comparison=dict(coverage=0., igd_plus=seed/10.))
                for seed in comparison_seeds]
        return dict(success=True, settings=settings, path_length_mm=200.,
                    diagnostics=dict(mdg=graph, nsga2_runs=runs), witness_pool=object())

    monkeypatch.setattr(compare_paper, "plan_paper_assignment", solver)
    compare_paper.main(["--scene", str(scene), "--path-id", "example", "--indices-json", str(sample),
                        *options, "--gamma-step", "45", "--both-graphs", "--seeds", "7", "8", "--output", str(output)])
    assert calls == [[7, 8]]
    report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    assert report["inputs"]["original_indices"] == [0, 2, 3]
    assert report["inputs"]["nsga_variant"] == "graph"
    assert report["nsga2_summary"]["successful_runs"] == 2
    assert report["nsga2_summary"]["success_rate"] == 1.
    assert (report["settings"]["gamma_start_deg"], report["settings"]["gamma_end_deg"]) == expected[:2]
    assert report["graph"]["comparison"]["same_objectives"]
    assert len(report["runs"]) == 4
    with (output / "fronts.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["method"] for r in rows] == ["MDG-sparse", "MDG-dense", "NSGA-II", "NSGA-II"]
    assert [r["station_count"] for r in rows] == ["2", "3", "2", "2"]
    assert float(rows[0]["time_min"]) == 2.
    with (output / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        stats = list(csv.DictReader(stream))
    assert [r["seed"] for r in stats] == ["", "", "7", "8"]
    for row in rows + stats:
        assert float(row["gamma_step_deg"]) == 45.
        assert (float(row["gamma_start_deg"]), float(row["gamma_end_deg"]),
                int(row["gamma_sample_count"])) == expected
    assert [float(r["build_plus_search_s"]) for r in stats] == [2.1, 2.5, 2.3, 2.3]
    assert [float(r["igd_plus"]) for r in stats[2:]] == [.7, .8]
    with (output / "statistics.csv").open(encoding="utf-8-sig", newline="") as stream:
        metrics = {r["metric"]: r for r in csv.DictReader(stream)}
    assert set(metrics) == {"solution_count", "search_s", "coverage", "hv_ratio", "igd_plus"}
    assert metrics["search_s"]["n"] == "2" and metrics["search_s"]["mean"] == "0.3"
    assert float(metrics["igd_plus"]["sample_std"]) == pytest.approx(.1 / np.sqrt(2))
    assert metrics["igd_plus"]["min"] == "0.7" and metrics["igd_plus"]["max"] == "0.8"
    assert metrics["hv_ratio"]["n"] == "0" and metrics["hv_ratio"]["mean"] == ""


@pytest.mark.parametrize("found_one", [True, False])
def test_baseline_exports_failed_runs_without_charging_cutting_graph(tmp_path, monkeypatch, capsys, found_one):
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps({"multistation_planning": dict(
        feed_mm_s=1., rail_speed_mm_s=5., mdg_joint_speeds_deg_s=[5.]*6,
        min_position_isotropy=.3, min_stiffness_n_mm=600.)}), encoding="utf-8")
    output = tmp_path / "report"
    output.mkdir()
    (output / "comparison.json").write_text("previous", encoding="utf-8")
    monkeypatch.setattr(compare_paper, "_snapshot", lambda *_: (
        dict(stations_m=[1., 2.]), np.stack([np.eye(4)]*4), False, None))

    def solver(config, selected, *, closed, settings, safety_factory, progress, comparison_seeds):
        assert settings["paper_method"] == "compare_nsga2_baseline"
        assert settings["nsga_initial_extra"] == 0
        assert (settings["feed_mm_s"], settings["rail_speed_mm_s"]) == (1., 5.)
        assert settings["mdg_joint_speeds_deg_s"] == [5.]*6
        assert settings["min_position_isotropy"] == .3 and settings["min_stiffness_n_mm"] == 600.
        assert comparison_seeds == [12, 13]
        point = dict(time_s=100., mean_stiffness_n_mm=700., station_count=1)
        graph = dict(shared_build_s=7., preprocessing_s=5., cutting_graph_s=2., dp_s=.5,
                     reference_front=[point])
        runs = []
        for seed in comparison_seeds:
            ok = found_one and seed == 13
            runs.append(dict(variant="baseline", seed=seed, population_size=4, generations=2,
                             evaluations=12, search_s=.75, front=[point] if ok else [],
                             comparison=dict(coverage=float(ok), hv_ratio=float(ok), igd_plus=0. if ok else None),
                             initial_feasible=0, feasible_offspring=int(ok), offspring_count=8,
                             feasible_rate=int(ok)/8, min_violations=0 if ok else 2,
                             first_feasible_generation=2 if ok else None,
                             history=[dict(generation=2, feasible_count=int(ok))]))
        return dict(success=True, settings=settings, path_length_mm=100.,
                    diagnostics=dict(mdg=graph, nsga2_runs=runs))

    monkeypatch.setattr(compare_paper, "plan_paper_assignment", solver)
    compare_paper.main(["--scene", str(scene), "--nsga-variant", "baseline", "--population", "4",
                        "--initial-extra", "0", "--generations", "2", "--seeds", "12", "13", "--output", str(output)])

    def rows(stem):
        with (output / f"{stem}_baseline.csv").open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    assert (output / "comparison.json").read_text(encoding="utf-8") == "previous"
    report = json.loads((output / "comparison_baseline.json").read_text(encoding="utf-8"))
    assert report["nsga2_summary"] == dict(variant="baseline", attempted_runs=2,
                                          successful_runs=int(found_one), failed_runs=2-int(found_one),
                                          success_rate=int(found_one)/2)
    assert report["runs"][1]["history"] == [dict(generation=2, feasible_count=0)]
    assert not report["runs"][1]["success"]
    assert len(rows("fronts")) == 1 + int(found_one)
    mdg, first, last = rows("summary")
    assert float(mdg["cutting_graph_s"]) == 2.
    assert float(mdg["build_plus_search_s"]) == 7.5
    assert first["variant"] == "baseline" and first["solution_count"] == "0"
    assert float(first["cutting_graph_s"]) == 0. and float(first["shared_build_s"]) == 5.
    assert float(first["build_plus_search_s"]) == 5.75
    assert first["first_feasible_generation"] == first["igd_plus"] == ""
    assert last["solution_count"] == str(int(found_one))
    metrics = {row["metric"]: row for row in rows("statistics")}
    assert metrics["first_feasible_generation"]["n"] == str(int(found_one))
    assert metrics["igd_plus"]["n"] == str(int(found_one))
    assert metrics["feasible_rate"]["n"] == "2"
    assert float(metrics["feasible_rate"]["mean"]) == int(found_one)/16
    assert float(metrics["search_s"]["success_rate"]) == int(found_one)/2
    assert "未找到可行解" in capsys.readouterr().out


def test_excessive_angle_interval_fails_before_loading_viewer(tmp_path, monkeypatch):
    scene = tmp_path / "scene.json"
    scene.write_text('{"multistation_planning":{"gamma_start_deg":-200}}', encoding="utf-8")
    monkeypatch.setattr(compare_paper, "_snapshot", lambda *_: pytest.fail("viewer started"))
    with pytest.raises(SystemExit) as exc:
        compare_paper.main(["--scene", str(scene), "--gamma-end", "170", "--output", str(tmp_path / "out")])
    assert exc.value.code == 2 and not (tmp_path / "out").exists()


def test_single_seed_has_no_sample_standard_deviation():
    rows = list(compare_paper._statistics([dict(method="NSGA-II", solution_count=4)]))
    assert rows[0] == dict(metric="solution_count", n=1, mean=4, sample_std=None, min=4, max=4)
