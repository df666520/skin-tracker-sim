from xml.etree import ElementTree as ET

from skin_tracker.mdp_plot import pareto_svg
from skin_tracker.multistation_engine import validate_settings
import pytest


def case(label, pairs, status="success"):
    return dict(label=label, status=status, front=[dict(time_s=t, mean_stiffness_n_mm=k) for t, k in pairs])


def test_plot_preserves_conditional_fronts_and_special_labels():
    prefix = "{http://www.w3.org/2000/svg}"
    svg = ET.fromstring(pareto_svg(dict(runs=[
        case("步长 <10° & K=2", [(6.23, 3701), (7.61, 3900)]),
        case("K=1", [(6.23, 3701)]),
        case("K=4", [], "infeasible"),
    ])))
    paths = svg.findall(f".//{prefix}polyline")
    assert len(paths) == 1 and len(paths[0].attrib["points"].split()) == 2
    labels = [e.text for e in svg.findall(f".//{prefix}text")]
    assert "步长 <10° & K=2" in labels and "K=1" in labels
    point_tips = [e.text for e in svg.findall(f".//{prefix}g//{prefix}title") if "N/mm" in e.text]
    assert len(point_tips) == 3
    assert any("K=1" in tip for tip in point_tips)
    assert "×2" in labels


def test_single_point_and_empty_plots_are_valid_svg():
    for runs in ([], [case("A", [(1., 100.)])]):
        svg = pareto_svg(dict(runs=runs))
        assert ET.fromstring(svg).get("viewBox").startswith("0 0 ")
        assert "nan" not in svg.lower() and "inf" not in svg.lower()


@pytest.mark.parametrize("count", [-1, 1.5, True, "2"])
def test_invalid_exact_station_count(count):
    with pytest.raises(ValueError, match="站位数"):
        validate_settings({"mdg_exact_station_count": count})
