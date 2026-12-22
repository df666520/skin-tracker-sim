import numpy as np

from skin_tracker.multistation_contour import classify_contour, rebase_operations
from skin_tracker.multistation_graph import solve_segments


def saved_path(pts, rev=False):
    pts = np.asarray(pts, float)
    return dict(mesh_sha256="mesh",source_boundary="outer",points_m=pts[::-1] if rev else pts)


def capsule():
    # The right-hand circular edge is deliberately faceted and resampled:
    # several consecutive samples fall on the exact same non-CAD chord.
    lower = [[x,0,0] for x in range(5)]
    right = [[4.5,.25,0],[5,.5,0],[5.5,.75,0],[6,1,0],[5,1.5,0]]
    upper = [[x,2,0] for x in reversed(range(5))]
    left = [[-1,1,0]]
    pts = lower+right+upper+left
    edges = [{"id":"bottom", "kind":"line", "points_m":[lower[0],lower[-1]]},
             {"id":"round1", "kind":"circle", "points_m": [lower[-1], *right, upper[0]]},
             {"id":"top", "kind":"line", "points_m":[upper[0],upper[-1]]},
             {"id":"round2", "kind":"circle", "points_m":[upper[-1],*left,lower[0]]}]
    topo = dict(edges=edges, source=dict(mesh_sha256="mesh"),
                faces=[dict(id="outer", outer_wire=dict(edge_ids=[e["id"] for e in edges]))])
    return pts, topo


def test_only_cad_line_interiors_are_seams_in_both_traversals():
    pts, topo = capsule()
    for rev in (False, True):
        path = saved_path(pts+[pts[0]], rev)
        policy = classify_contour(path, topo)
        assert (policy.line_count, policy.arc_count, policy.other_count) == (2,2,0)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path["points_m"],axis=0),axis=1))]
        cuts = policy.boundaries(arc, 40)
        assert len(cuts) == 8
        assert not policy.same_mode_at_ends
        for x,y,z in path["points_m"][cuts[1:-1]]:
            assert y in (0,2) and 0<x<4
        assert set(path["points_m"][policy.boundaries(arc,3)[1:-1],1]) == {0,2}


def test_first_point_inside_an_arc_and_missing_topology():
    pts, topo = capsule()
    path = saved_path(pts[6:]+pts[:6])  # explicit duplicate endpoint is optional
    policy = classify_contour(path, topo)
    assert policy.same_mode_at_ends and len(policy.line_ranges) == 2
    assert policy.point_count == len(pts)+1
    for topology in [None, {**topo, "source":{"mesh_sha256":"another"}}]:
        unknown = classify_contour(path, topology)
        assert unknown.source == "unknown" and not unknown.line_ranges
    circle = classify_contour({**path, "source_boundary":"round1"}, topo)
    assert circle.source == "unknown"  # The saved lap is not just this open CAD edge.


def test_short_closed_circle_has_one_operation_and_can_start_inside_an_original_chord():
    edge = dict(id="circle", kind="circle", closed=True,
                points_m=[[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [1, 0, 0]])
    topo = dict(source=dict(mesh_sha256="mesh"), edges=[edge], faces=[])
    points = [[.5, .5, 0], *edge["points_m"][1:], [.5, .5, 0]]
    for rev in (False, True):
        path = {**saved_path(points, rev), "source_boundary": "circle"}
        policy = classify_contour(path, topo)
        assert policy.operations == ((0, "circle"),) and not policy.mandatory_seams
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path["points_m"], axis=0), axis=1))]
        args = dict(boundaries=policy.boundaries(arc, 18), max_interruptions=0, min_length_m=10.,
                    transition_ok=lambda *_: True)
        errors = np.ones((1, len(points)))
        assert solve_segments(arc, errors, mandatory_seams=policy.mandatory_seams, **args).segments
        assert not solve_segments(arc, errors, **args).segments


def test_solver_keeps_one_mode_on_an_arc_straddling_the_lap_seam():
    errors = np.array([[0,0,9,0,0],[8,0,0,0,0]])
    params = dict(min_length_m=0.,max_interruptions=2,boundaries=np.array([0,1,3,4]),
                  transition_ok=lambda *a:True)
    ordinary = solve_segments(np.arange(5.),errors,**params)
    protected = solve_segments(np.arange(5.),errors,same_mode_at_ends=True,**params)
    assert ordinary.curve==(8,0,0) and protected.curve==(8,8,0)
    assert [seg.mode for seg in protected.segments]==[0,1,0]


def test_rebase_wrapped_edge_without_splitting_it_and_preserve_source_labels():
    pts, topo = capsule()
    for start in (2, 6):  # input lap begins inside either a line or an arc
        for reverse in (False, True):
            ring = pts[start:] + pts[:start]
            path = saved_path([*ring, ring[0]], rev=reverse)
            policy = classify_contour(path, topo)
            assert policy.operations[0][0] > 0
            positions = path["points_m"]
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
            rotated, new_arc, result, labels = rebase_operations(positions, arc, policy)
            assert labels[0] == labels[-1] and labels[0] > 0
            assert set(labels[:-1]) == set(range(len(positions) - 1))
            assert np.isclose(arc[-1], new_arc[-1])
            np.testing.assert_allclose(rotated, positions[labels])
            assert len(result.mandatory_seams) == 3
            assert len(result.operations) == 4 and not result.same_mode_at_ends
            for i, label in enumerate(labels):
                assert result.kind_at(i) == policy.kind_at(label)
            assert len(result.line_ranges) == 2
            for lm, rm in result.line_ranges:
                assert all(result.kind_at(i) == "line" for i in range(lm, rm + 1))


def test_source_boundary_match_rejects_edited_corner_geometry():
    pts, topo = capsule()
    path = saved_path(pts)
    path["points_m"][6, 1] += .25
    policy = classify_contour(path, topo)
    assert not policy.mandatory_seams and not policy.line_ranges and policy.source == "unknown"
