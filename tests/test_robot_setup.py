"""Base installation, reference-zero semantics, and scene startup persistence."""
import copy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
from numpy.testing import assert_allclose
import pytest

from skin_tracker.app import Simulator
from skin_tracker.config import (KR300_CONFIG, load_config, save_config, startup_config,
                                 remember_scene, atomic_json)
from skin_tracker.geometry_ui import GeometryWorkbench
from skin_tracker.model import WorkcellModel
from skin_tracker.robot_errors import example_errors
from skin_tracker.trajectory import RobotKinematics


@pytest.fixture
def model():
    config=load_config(KR300_CONFIG)
    config["tool_tcp"]={"parent_link":"flange","xyz_m":[.265,0.,-.4],"rpy_deg":[10.,20.,30.]}
    return WorkcellModel(config)


def test_base_rotates_complete_robot_but_not_slide_and_is_not_cumulative(model, tmp_path):
    model.set_parameter_errors(example_errors())
    tcp=model.tcp_spec
    q=np.array([-53.,-64.,80.,3.,-50.,6.]);rail=.9
    model.update(rail,q)
    carriage=model.transform("carriage").copy()
    old_base=model.transform("robot_base").copy()
    nominal=RobotKinematics(model).pose(rail,q)
    actual=RobotKinematics(model,nominal=False).pose(rail,q)
    source=Path(model.config["robot_urdf"]);original=source.read_bytes()
    for _ in range(2):
        model.set_base_orientation([8.,-12.,90.])
        new_base=model.transform("robot_base")
        delta=new_base@np.linalg.inv(old_base)
        assert_allclose(model.transform("carriage"),carriage,atol=1e-14)
        assert_allclose(new_base[:3,3],old_base[:3,3],atol=1e-14)
        assert_allclose(RobotKinematics(model).pose(rail,q),delta@nominal,atol=1e-13)
        assert_allclose(RobotKinematics(model,nominal=False).pose(rail,q),delta@actual,atol=1e-13)
        assert_allclose(model.tcp_transform,delta@actual,atol=1e-13)
        model.set_parameter_errors(example_errors())
    assert model.tcp_spec==tcp
    assert source.read_bytes()==original
    restored=WorkcellModel(load_config(save_config(model.config,tmp_path/"saved.json")))
    restored.update(rail,q)
    assert_allclose(restored.tcp_transform,model.tcp_transform,atol=1e-13)
    assert_allclose(restored.base_rpy_deg,[8.,-12.,90.])
    before=model.transform("robot_base").copy()
    with pytest.raises(ValueError):model.set_base_orientation([0,float("nan"),0])
    assert_allclose(model.transform("robot_base"),before)


def simulator(model,tmp_path):
    sim=Simulator.__new__(Simulator)
    sim.config=copy.deepcopy(model.config);sim.model=model
    sim.rail=.9;sim.arm=np.array([-53.,-64.,80.,3.,-50.,6.])
    sim.tracker=np.array(sim.config["tracker_position_m"])
    sim.yaw=sim.pitch=0.;sim.auto=True
    sim.playing=True;sim.entry=object();sim.transfer=object()
    sim.play_button=NS(label="暂停演示")
    sim.execution=Mock();sim.tcp_drag=Mock();sim.detection=Mock()
    sim.geometry=NS(active_pick=None)
    sim.scene=NS(tool_visible=True,appearance_views={})
    sim.feedback=NS(content="")
    sim.scene_path=NS(value=str(tmp_path/"saved.json"))
    sim._session_file=tmp_path/"session.json"
    return sim


def test_reference_zero_cancels_motion_and_keeps_rail_tcp_and_base(model,tmp_path):
    model.set_base_orientation([0,0,75])
    sim=simulator(model,tmp_path);tcp=model.tcp_spec
    sim.dispatch("robot_zero",None)
    assert_allclose(sim.arm,[0,-90,90,0,0,0])
    assert sim.rail==.9 and not sim.playing and sim.entry is sim.transfer is None
    assert_allclose(model.base_rpy_deg,[0,0,75]);assert model.tcp_spec==tcp
    model.update(sim.rail,sim.arm) # Must pass actual joint limits (A2=0 would fail).
    sim.execution.manual_stop.assert_called_once();sim.tcp_drag.manual_stop.assert_called_once()


def test_base_apply_invalidates_and_persists(model,tmp_path):
    sim=simulator(model,tmp_path);sim.base_rpy_ui=NS(value=(0,0,45))
    sim.dispatch("robot_base_apply",None)
    assert load_config(sim.scene_path.value)["robot_base_rpy_deg"]==[0,0,45]
    assert startup_config(sim._session_file)==Path(sim.scene_path.value)
    sim.execution.manual_stop.assert_called_once();sim.detection.invalidate.assert_called_once()


def test_tcp_apply_clear_and_tool_visibility_restore_without_manual_save(model,tmp_path):
    sim=simulator(model,tmp_path)
    wb=GeometryWorkbench.__new__(GeometryWorkbench)
    wb.sim=sim;wb.parent="flange";wb.active_pick=None
    wb.tcp_xyz=NS(value=(111.,-22.,333.));wb.tcp_rpy=NS(value=(180.,95.,-270.))
    wb.tcp_status=NS(content="");wb.tool_visible=NS(value=True)
    sim.geometry=wb;sim.scene.set_tool_visible=lambda value:setattr(sim.scene,"tool_visible",value)
    sim.dispatch("geo:tcp_apply",None)
    restored=WorkcellModel(load_config(startup_config(sim._session_file)))
    assert_allclose(restored.tcp_spec["xyz_m"],[.111,-.022,.333])
    assert restored.tcp_spec["rpy_deg"]==[180.,95.,-270.]
    sim.dispatch("geo:tool_visible",False)
    assert not load_config(startup_config(sim._session_file))["tool_visible"]
    sim.dispatch("geo:tcp_clear",None)
    assert "tool_tcp" not in load_config(startup_config(sim._session_file))
    assert sim.model.tcp_spec is None


def test_failed_autosave_is_reported_and_still_invalidates_tcp_plan(model,tmp_path):
    sim=simulator(model,tmp_path)
    sim.geometry.dispatch=Mock()
    sim.scene_path.value=str(tmp_path/"bad.txt")
    sim.dispatch("geo:tcp_apply",None)
    assert "自动保存失败" in sim.feedback.content
    sim.execution.invalidate.assert_called_once()
    assert not sim._session_file.exists()


def test_recent_scene_is_port_scoped_and_atomic_failed_write_keeps_file(tmp_path):
    a=tmp_path/"a.json";b=tmp_path/"b.json"
    atomic_json({"a":1},a);atomic_json({"b":2},b)
    prod=tmp_path/"last_8080.json";test=tmp_path/"last_8090.json"
    remember_scene(a,prod);remember_scene(b,test)
    assert startup_config(prod)==a and startup_config(test)==b
    original=a.read_bytes()
    with pytest.raises(ValueError):atomic_json({"x":float("nan")},a)
    assert a.read_bytes()==original
