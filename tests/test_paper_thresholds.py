"""Compare the diagnostic graph against the paper solver's actual transitions."""
import json
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from skin_tracker.multistation_engine import validate_settings
from skin_tracker.multistation_mdg_graph import MDGLine, solve_mdg, switch_edge_counts
from skin_tracker.multistation_paper import _connect
from skin_tracker.multistation_posture import CuttingPosture
from skin_tracker.paper_thresholds import analyze_thresholds, pack_layers


SETTINGS = validate_settings(dict(solver_mode="mdg_paper", feed_mm_s=1.,
                                  mdg_joint_speeds_deg_s=[1., 2., 3., 4., 5., 6.]))


def sample(q6=0., margin=10., ratio=.3, stiffness=750.):
    return np.array([0., 0., 0., 0., 0., q6]), CuttingPosture(margin, ratio, stiffness)


def analyze(layers, *, settings=SETTINGS, arc=None, sweep=True):
    if arc is None:
        arc = range(len(layers))
    result = analyze_thresholds(layers, arc, settings, lambda: None, sweep=sweep)
    json.dumps(result, allow_nan=False)
    return result


def test_packed_layers_are_independent_read_only_float64_samples():
    arm, posture = sample(6., margin=4.123456789)
    refs = weakref.ref(arm), weakref.ref(posture)
    layers = [{(4, 12): (arm, posture), (2, 7): sample(30.), (4, 20): sample(-10.)},
              {(4, 12): sample()}, {}]
    expected = analyze(layers)
    packed = pack_layers(layers, lambda: None)
    assert list(map(len, packed)) == [3, 1, 0]
    size = 0
    for layer in packed:
        for _, angles, metrics in layer.groups:
            assert angles.shape == (len(metrics), 6) and metrics.shape[1] == 3
            for data in (angles, metrics):
                assert data.dtype == np.float64 and not data.flags.writeable
                assert not np.shares_memory(arm, data)
                size += data.nbytes
    assert size == 4 * 9 * 8
    arm[5] = 999.
    del arm, posture, layers
    assert all(ref() is None for ref in refs)
    assert analyze(packed) == expected


@pytest.mark.parametrize("sweep", [True, False])
def test_one_packed_snapshot_matches_raw_for_repeated_edits(sweep):
    layers = [{(0, 0): sample(0, margin=30, stiffness=900)},
              {(0, 0): sample(0, margin=2.345678, stiffness=900),
               (0, 1): sample(90, margin=30, stiffness=900),
               (1, 0): sample(0, margin=12, stiffness=675.123456)},
              {(0, 0): sample(90, margin=30, stiffness=900),
               (1, 0): sample(4, margin=30, stiffness=900)}]
    packed = pack_layers(layers, lambda: None)
    for changes in [{}, {"min_joint_margin_deg": 2.345678},
                    {"min_joint_margin_deg": 2., "min_stiffness_n_mm": 700.},
                    {"min_joint_margin_deg": 0., "feed_mm_s": 5.},
                    {"min_position_isotropy": .5}, {"min_joint_margin_deg": 0.}]:
        settings = dict(SETTINGS, **changes)
        assert (analyze(packed, settings=settings, sweep=sweep)
                == analyze(layers, settings=settings, sweep=sweep))


def test_packing_checks_for_cancellation():
    def cancel():
        raise InterruptedError("cancel")

    with pytest.raises(InterruptedError, match="cancel"):
        pack_layers([{(0, 0): sample()}], cancel)


def test_coverage_ceiling_holds_other_two_filters_fixed_and_is_scanned():
    layers = [
        {(0, 0): sample(0, 3, .2, 600), (0, 1): sample(0, 20, .1, 2000),
         (0, 2): sample(0, 10, .23, 700), (0, 3): sample(0, 40, .5, 450)},
        {(0, 0): sample(0, 8.123456, .2, 650), (0, 1): sample(0, 20, .1, 2500)},
    ]
    result = analyze(layers)
    current = result["current"]
    assert current["nodes"] == 3 and current["cut_edges"] == 2
    assert current["connected"] and current["first_gap"] is None
    assert current["min_nodes"] == 1 and current["bottleneck"] == 2
    for key, ceiling, rejected in [
        ("min_joint_margin_deg", 8.123456, 0),
        ("min_position_isotropy", .2, 2),
        ("min_stiffness_n_mm", 650., 1),
    ]:
        metric = result["metrics"][key]
        assert metric["rejected"] == rejected
        assert metric["coverage_ceiling"] == ceiling
        rows = {item["value"]: item for item in result["scans"][key]}
        assert rows[ceiling]["connected"]
        assert rows[0.]["nodes"] >= current["nodes"]
        assert all(row["empty_layers"] > 0 for value, row in rows.items() if value > ceiling)
    assert result["metrics"]["min_stiffness_n_mm"]["p50"] == 675.
    quick = analyze(layers, sweep=False)
    assert quick == dict(current=current, metrics={}, scans={})


def test_no_same_station_roll_jump_or_zero_length_double_switch():
    layers = [{(0, 0): sample()}, {(0, 0): sample(), (0, 1): sample(90), (1, 0): sample()},
              {(0, 1): sample(90)}]
    report = analyze(layers)
    row = report["current"]
    assert row["cut_edges"] == 2 and row["min_cut_edges"] == 1
    assert row["dense_switch_edges"] == 4 and row["sparse_switch_edges"] == 8
    assert row["empty_layers"] == 0 and row["first_gap"] == 3 and not row["connected"]
    assert all(metric["path_ceiling"] is None for metric in report["metrics"].values())
    layers[2][1, 0] = sample()
    assert analyze(layers)["current"]["connected"]


def test_path_ceiling_stricter_than_coverage_from_incoming_and_outgoing_postures():
    layers = [{(0, 0): sample(0, margin=30, stiffness=900)},
              {(0, 0): sample(0, margin=2.345678, stiffness=900),
               (0, 1): sample(90, margin=30, stiffness=900),
               (1, 0): sample(0, margin=12, stiffness=675.123456)},
              {(0, 0): sample(90, margin=30, stiffness=900),
               (1, 0): sample(0, margin=30, stiffness=900)}]
    # A complete path has to arrive at station 0 with low margin, then
    # depart from station 1 with low stiffness at the same cutter location.
    report = analyze(layers, settings=dict(SETTINGS, min_joint_margin_deg=1.))
    for key, coverage, path in [("min_joint_margin_deg", 30., 2.345678),
                                ("min_stiffness_n_mm", 900., 675.123456)]:
        assert report["metrics"][key]["path_ceiling"] == path
        assert report["metrics"][key]["coverage_ceiling"] == coverage
        rows = {item["value"]: item for item in report["scans"][key]}
        assert rows[path]["connected"] and not rows[coverage]["connected"]
    assert analyze(layers)["metrics"]["min_stiffness_n_mm"]["path_ceiling"] is None


def test_speed_scan_handles_unequal_distances_unwrapped_joint_angles_and_tolerance():
    layers = [{(0, 0): sample(170)}, {(0, 0): sample(173 + 1e-9), (0, 1): sample(-190)},
              {(0, 0): sample(188)}]
    result = analyze(layers, arc=[0., .5, 2.5])
    rows = {row["value"]: row for row in result["scans"]["speed_scale"]}
    assert rows[.5]["first_gap"] == 2
    assert rows[1.]["cut_edges"] == 1 and rows[1.]["first_gap"] == 3
    assert rows[1.25]["cut_edges"] == 2 and rows[1.25]["connected"]
    assert rows[2.]["cut_edges"] == 2


@pytest.mark.parametrize("speeds", [np.arange(1., 7.), np.full(6, 6.)])
def test_fine_grid_with_unsorted_ties_and_speed_boundaries_matches_explicit_edges(speeds):
    rng = np.random.default_rng(42)
    left = rng.permutation(np.arange(-48., 48.) * 3.)
    right = rng.permutation(np.arange(-56., 57.) * 3.)
    left[:4] = [0., 0., np.spacing(6.)/2, -np.spacing(6.)/2]
    right[:4] = [6.+1.e-9, -6.-1.e-9, np.nextafter(6.+1.e-9, np.inf), 0.]
    layers = [{(0, i): sample(angle) for i, angle in enumerate(values)} for values in (left, right)]
    settings = dict(SETTINGS, mdg_joint_speeds_deg_s=speeds)
    report = analyze(layers, settings=settings)
    assert report["current"] == _reference(layers, [0., 1.], settings)
    assert report["metrics"]["min_stiffness_n_mm"]["path_ceiling"] == 750.
    for row in report["scans"]["speed_scale"]:
        scaled = dict(settings, mdg_joint_speeds_deg_s=speeds * row["value"])
        assert row == dict(_reference(layers, [0., 1.], scaled), value=row["value"])


@pytest.mark.parametrize("width", [63, 64, 65, 127, 128, 129, 250])
def test_only_last_predecessor_reachable_across_word_boundaries(width):
    # The final node in the middle layer is the sole arrival. The others
    # still contribute real cutting edges, even though none can be reached.
    layers = [{(0, 0): sample()},
              {(0, i): sample(0. if i == width-1 else 90.) for i in range(width)},
              {(0, 0): sample(90.), (0, 1): sample()}]
    settings = dict(SETTINGS, mdg_joint_speeds_deg_s=[5.] * 6)
    for connected in (True, False):
        if not connected:
            del layers[-1][0, 1]
        report = analyze(pack_layers(layers, lambda: None), settings=settings)
        assert report["current"] == _reference(layers, [0., 1., 2.], settings)
        assert report["current"]["cut_edges"] == width + int(connected)
        assert report["current"]["connected"] is connected
        assert all(row["connected"] is connected for row in report["scans"]["speed_scale"])


@pytest.mark.parametrize("speeds", [np.arange(1., 7.), np.full(6, 5.)])
def test_multiword_masks_match_paper_graph_for_partial_reach_and_mixed_thresholds(speeds):
    rng = np.random.default_rng(51)
    # Interleave reachable poses and a separate unreachable cluster. Both
    # sets contain legal interval edges with different limiting joints.
    layers = [{(0, 0): sample()}]
    for width in (91, 87):
        layers.append({(0, i): (30.*(i % 2) + rng.uniform(-1.2, 1.2, 6)*speeds,
                                CuttingPosture(rng.uniform(2., 15.), rng.uniform(.15, .4),
                                               rng.uniform(500., 1000.))) for i in range(width)})
    settings = dict(SETTINGS, mdg_joint_speeds_deg_s=speeds)
    report = analyze(pack_layers(layers, lambda: None), settings=settings)
    for key, rows in report["scans"].items():
        for row in rows:
            changed = (dict(settings, mdg_joint_speeds_deg_s=speeds * row["value"])
                       if key == "speed_scale" else {**settings, key: row["value"]})
            assert row == dict(_reference(layers, [0., 1., 2.], changed), value=row["value"])


def test_empty_and_disabled_filters_and_conditional_missing_data():
    empty = analyze([{}, {}])
    assert empty["current"]["first_gap"] == empty["current"]["bottleneck"] == 1
    assert empty["current"]["empty_layers"] == 2
    for metric in empty["metrics"].values():
        assert metric["p10"] is metric["p50"] is metric["p90"] is metric["coverage_ceiling"] is None
        assert metric["path_ceiling"] is None
    layers = [{(0, 0): sample(margin=-1.e-12)}, {(0, 0): sample()}]
    report = analyze(layers)
    assert report["metrics"]["min_stiffness_n_mm"]["coverage_ceiling"] is None
    assert report["metrics"]["min_joint_margin_deg"]["path_ceiling"] == 0.
    assert report["scans"]["min_joint_margin_deg"][0]["connected"]
    layers.insert(1, {})
    disabled = analyze(layers, settings=dict(SETTINGS, min_joint_margin_deg=0.))
    assert disabled["current"]["first_gap"] == 2
    assert disabled["metrics"]["min_joint_margin_deg"]["rejected"] == 0
    assert all(v["coverage_ceiling"] is None for v in disabled["metrics"].values())


def _reference(layers, arc, settings):
    def eligible(p):
        return (p.joint_margin_deg >= settings["min_joint_margin_deg"]
                and p.position_isotropy >= settings["min_position_isotropy"]
                and p.stiffness_n_mm >= settings["min_stiffness_n_mm"])

    retained = [{key: SimpleNamespace(state=SimpleNamespace(arm=q), stiffness=1.)
                 for key, (q, p) in layer.items() if eligible(p)} for layer in layers]
    edges = []
    for i, distance in enumerate(np.diff(arc)):
        interval = {}
        for station in range(3):
            left, right = ({key: node for key, node in layer.items() if key[0] == station}
                           for layer in retained[i:i+2])
            interval.update(_connect(left, right, distance / settings["feed_mm_s"]
                                     * np.asarray(settings["mdg_joint_speeds_deg_s"])))
        edges.append(interval)
    moves = [[0. if a == b else 1. for b in range(3)] for a in range(3)]
    gap = None if retained[0] else 1
    for n in range(2, len(layers)+1):
        graph = MDGLine(arc[:n], retained[:n], edges[:n-1], range(1, n-1))
        if gap is None and not solve_mdg([graph], moves, feed_mm_s=settings["feed_mm_s"], lead_s=0.):
            gap = n
    dense, sparse = switch_edge_counts([graph])
    counts = list(map(len, retained))
    return dict(nodes=sum(counts), min_nodes=min(counts), bottleneck=counts.index(min(counts))+1,
                empty_layers=counts.count(0), cut_edges=sum(map(len, edges)), min_cut_edges=min(map(len, edges)),
                dense_switch_edges=dense, sparse_switch_edges=sparse, connected=gap is None, first_gap=gap)


@pytest.mark.parametrize("seed", [8, 16, 29])
def test_every_scan_matches_explicit_paper_graph_and_prefix_search(seed):
    rng = np.random.default_rng(seed)
    arc = [0., 1.5, 3., 5., 6.]
    layers = [{(s, c): (rng.uniform(-1., 1., 6) * np.arange(1, 7),
                        CuttingPosture(rng.uniform(0., 20.), rng.uniform(.1, .6), rng.uniform(400., 1200.)))
               for c in range(4) for s in range(3) if rng.random() < .9} for _ in arc]
    report = analyze(layers, arc=arc)
    assert report["current"] == _reference(layers, arc, SETTINGS)
    for key, rows in report["scans"].items():
        values = [row["value"] for row in rows]
        assert values == sorted(set(values))
        assert SETTINGS.get(key, 1.) in values
        if key != "speed_scale":
            # The optimum is attained at some sampled node's value. Probe
            # every such value with the production graph, including ties.
            candidates = {getattr(p, key.removeprefix("min_")) for layer in layers for _, p in layer.values()}
            best = max((v for v in candidates if _reference(layers, arc, {**SETTINGS, key:v})["connected"]),
                       default=None)
            assert report["metrics"][key]["path_ceiling"] == best
            assert best is None or best in values
        for row in rows:
            settings = SETTINGS.copy()
            if key == "speed_scale":
                settings["mdg_joint_speeds_deg_s"] = np.asarray(settings["mdg_joint_speeds_deg_s"]) * row["value"]
            else:
                settings[key] = row["value"]
            assert row == dict(_reference(layers, arc, settings), value=row["value"])


@pytest.mark.parametrize("sweep", [True, False])
def test_cancel_during_the_scan(sweep):
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise InterruptedError("cancel")

    with pytest.raises(InterruptedError, match="cancel"):
        analyze_thresholds([{(0, 0): sample()}] * 10, range(10), SETTINGS, check, sweep=sweep)
