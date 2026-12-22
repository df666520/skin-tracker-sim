import copy
from types import SimpleNamespace as NS
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.spatial.transform import Rotation
from skin_tracker.config import ROOT, load_config, save_config
from skin_tracker.model import WorkcellModel
from skin_tracker.app import Simulator
from skin_tracker.rail_setup import RailView, installation_matrix
from skin_tracker.trajectory import RobotKinematics
from tests.test_geometry_workbench import FakeScene
from tests.test_robot_setup import simulator


@pytest.fixture
def model():
    config=load_config(ROOT/'configs/kl4000_scene.json')
    config.pop('rail_installation',None)
    return WorkcellModel(config)


def test_installation_is_absolute_and_moves_fk_ik_geometry_and_stations_together(model,tmp_path):
    q=model.config['initial_arm_deg']; rail=1.2
    model.update(rail,q)
    original=model.tcp_transform.copy()
    spec=dict(xyz_m=[4.2,-.7,1.1],rpy_deg=[12.,-7.,180.])
    delta=installation_matrix(spec)@np.linalg.inv(model._rail_zero)
    for _ in range(2):
        model.set_rail_installation(spec); model.update(rail,q)
        assert_allclose(model.tcp_transform,delta@original,atol=1e-11)
        local=np.eye(4);local[0,3]=rail
        assert_allclose(model.transform('carriage'),installation_matrix(spec)@local,atol=1e-11)
        assert_allclose(RobotKinematics(model,nominal=False).pose(rail,q),model.tcp_transform,atol=1e-11)
        assert_allclose(model.rail_world_delta,delta,atol=1e-11)
    saved=copy.deepcopy(model.config);saved['initial_rail_m']=rail
    restored=WorkcellModel(load_config(save_config(saved,tmp_path/'scene.json')))
    assert_allclose(restored.tcp_transform,model.tcp_transform,atol=1e-11)
    old=model.transform('carriage').copy()
    with pytest.raises(ValueError):model.set_rail_installation(dict(xyz_m=[0,0,float('nan')],rpy_deg=[0,0,0]))
    assert_allclose(model.transform('carriage'),old)


def test_apply_installation_saves_and_invalidates_old_motion(model,tmp_path):
    sim=simulator(model,tmp_path)
    sim.rail_xyz_ui=[NS(value=v) for v in [3000.,-100.,654.]]
    sim.rail_rpy_ui=[NS(value=v) for v in [0.,0.,180.]]
    sim.dispatch('rail_install_apply',None)
    saved=load_config(sim.scene_path.value)
    assert saved['rail_installation']==dict(xyz_m=[3.,-.1,.654],rpy_deg=[0.,0.,180.])
    assert sim.transfer is None and not sim.playing
    sim.execution.invalidate.assert_called_once();sim.detection.invalidate.assert_called_once()


def test_rail_parts_have_independent_colors_and_follow_live_installation(model,tmp_path):
    view=RailView(NS(scene=FakeScene()),model)
    assert len(view.parts)==88
    native=model.urdf.cfg.copy();tcp=model.tcp_transform.copy()
    view.set_color('group','g001',[5,20,40]);view.set_color('group','g002',[90,150,190])
    view.set_color('part','p0025',[250,180,10])
    assert view.get_color('part','p0064')==(5,20,40)
    assert view.get_color('part','p0001')==(90,150,190)
    assert view.get_color('part','p0025')==(250,180,10)
    assert_allclose(model.urdf.cfg,native);assert_allclose(model.tcp_transform,tcp)
    sim=simulator(model,tmp_path)
    sim.scene.rail_view=view;sim.scene.appearance_views={'导轨与滑台':view}
    sim.save_current_scene()
    loaded=load_config(sim.scene_path.value)
    restored=RailView(NS(scene=FakeScene()),model,loaded['rail_appearance'])
    assert restored.appearance==view.appearance
    model.set_rail_installation(dict(xyz_m=[3,0,.654],rpy_deg=[0,0,180]))
    model.update(2.,model.config['initial_arm_deg']);view.update_cfg(model.urdf.cfg)
    for group,link in RailView.LINKS.items():
        assert_allclose(view._group_frames[group].position,model.transform(link)[:3,3])
        records=view.geometry_records[group]
        points=np.concatenate([r['vertices'] for r in records])
        # CAD part rendering covers exactly the same group as collision meshes.
        mesh=model.urdf.scene.geometry[next(node for node in model.urdf.scene.geometry
            if model.urdf.scene.graph.transforms.parents[node]==link)]
        assert_allclose([points.min(0),points.max(0)],mesh.bounds,atol=1e-6)


def test_select_station_does_not_move_and_button_uses_latest_selection(model,tmp_path):
    sim=simulator(model,tmp_path);sim.stop();sim.rail=2.
    sim.station_labels=[f'S{i+1} · {v:.2f} m' for i,v in enumerate(sim.config['stations_m'])]
    sim.station=NS(value=sim.station_labels[0])
    for index,label in enumerate(sim.station_labels):
        old=sim.rail
        sim.dispatch('station',label)
        assert sim.rail==old and sim.transfer is None
        sim.dispatch('go_station',None)
        start=sim.transfer[0]
        sim.advance_station(start+1.1)
        assert_allclose(sim.rail,(old+sim.config['stations_m'][index])/2)
        sim.advance_station(start+2.3)
        assert sim.rail==sim.config['stations_m'][index]
        assert sim.transfer is None and '已到达' in sim.feedback.content
    sim.dispatch('go_station',None)
    assert sim.transfer is None and '无需移动' in sim.feedback.content
    sim.dispatch('station',sim.station_labels[0]);sim.dispatch('go_station',None)
    sim.advance_station(sim.transfer[0]+.5);current=sim.rail
    sim.dispatch('station_stop',None)
    assert sim.transfer is None and sim.rail==current
