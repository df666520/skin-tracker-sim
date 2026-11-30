"""Point targeting, state ownership, cancellation, bounded motion and paged UI."""
import copy
from queue import SimpleQueue
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import uuid

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from skin_tracker import path_manager
from skin_tracker.path_manager import PathManager, point_target
from skin_tracker.trajectory import IKResult, RobotKinematics
from skin_tracker.config import ROOT, load_config
from skin_tracker.model import WorkcellModel
from tests.test_geometry_workbench import Handle, FakeGui, FakeScene


class Gui(FakeGui):
    def add_text(self,label,value):
        handle=Handle(label,value,_impl=SimpleNamespace(uuid=uuid.uuid4().hex))
        handle.on_update=lambda callback:None
        return handle


class Kin:
    gate=None
    calls=[]
    def __init__(self,model,nominal=True):
        assert nominal is False
    def pose(self,rail,arm):
        matrix=np.eye(4);matrix[:3,3]=np.asarray(arm[:3])/1000+[rail,0,0]
        matrix[:3,:3]=Rotation.from_euler('xyz',arm[3:],degrees=True).as_matrix()
        return matrix
    def solve(self,target,rail,seed,**options):
        self.calls.append((options,threading.get_ident()))
        if self.gate is not None:self.gate.wait(3.)
        goal=np.r_[(target[:3,3]-[rail,0,0])*1000,Rotation.from_matrix(target[:3,:3]).as_euler('xyz',degrees=True)]
        success=bool(np.max(np.abs(goal))<200)
        return IKResult(success,goal,0 if success else 1.,0.,'test',1,options['cancel_event'].is_set())


@pytest.fixture
def manager(monkeypatch):
    Kin.gate=None;Kin.calls=[]
    monkeypatch.setattr(path_manager,'RobotKinematics',Kin)
    route={'id':'p1','name':'边界一','target':'skin','definition':'position','coordinate_frame':'source_cad',
           'points_m':[[.01,0,0],[.05,.01,.01]],'mesh_sha256':'abc'}
    route2={**route,'id':'p2','name':'<边界二>','points_m':[[10.,0,0],[11.,0,0]]}
    world=np.eye(4);world[0,3]=1.
    targets={'skin':{'world_transform':world,'source_to_local':np.eye(4)}}
    gui=Gui();geometry=SimpleNamespace(state={'paths':[route,route2]},path_choice=Handle(value='边界一 · p1'),
        path_map={'边界一 · p1':route,'<边界二> · p2':route2},topologies={},preview=Handle(value=0.),draw_path=Mock(),set_pick=Mock())
    sim=SimpleNamespace(server=SimpleNamespace(gui=gui,scene=FakeScene(),get_clients=lambda:{}),geometry=geometry,
        scene=SimpleNamespace(geometry_targets=lambda:targets),model=SimpleNamespace(tcp_spec={'xyz_m':[0,0,0]}),
        config={},arm=np.zeros(6),rail=1.,skin_ui=Handle(value=True),events=SimpleQueue(),
        execution=Mock(),tcp_drag=Mock(),feedback=Handle(),stop=Mock(),persist_settings=Mock(),dirty=False,phase='manual')
    def remove_path(identifier):
        geometry.state['paths']=[p for p in geometry.state['paths'] if p['id']!=identifier]
        geometry.path_map={f"{p['name']} · {p['id']}":p for p in geometry.state['paths']}
        geometry.path_choice.value=next(iter(geometry.path_map),'暂无轨迹')
        sim.config['geometry_workbench']=copy.deepcopy(geometry.state)
    geometry.remove_path=remove_path
    sim.watch=lambda h,a:h
    sim.button=lambda label,action,**kwargs:gui.add_button(label,**kwargs)
    return PathManager(sim)


def finish_worker(manager):
    manager._thread.join(3.)
    assert not manager._thread.is_alive()
    while not manager.sim.events.empty():
        action,value=manager.sim.events.get_nowait();manager.dispatch(action,value)


def test_tree_multiple_paths_page_limits_and_escaped_names(manager):
    assert '&lt;边界二&gt;' in manager.tree.content
    route=manager.path('p1');route['points_m']=[[i*.00001,0,0] for i in range(153)]
    manager.dispatch('paths:toggle',{'session':manager.session,'path':'p1'})
    assert manager.tree.content.count('class="path-point-row"')==50
    manager.dispatch('paths:page',{'session':manager.session,'path':'p1','page':3})
    assert manager.tree.content.count('class="path-point-row"')==3
    assert 'P0153' in manager.tree.content and '151–153 / 153' in manager.tree.content
    assert manager.sim.arm.tolist()==[0.]*6
    before=manager.tree.content
    manager.select('p1',151);manager.update()
    assert manager.tree.content==before,'selection must not replace a row between click and dblclick'
    manager.expanded.add('p2')
    manager.dispatch('paths:toggle',{'session':manager.session,'path':'p2'})
    assert manager.selected==('p1',151),'collapsing another trajectory must not change the selected point'


@pytest.mark.parametrize('mode',['position','normal','pose'])
def test_point_pose_uses_scaled_world_and_own_definition(mode):
    rotation=Rotation.from_euler('xyz',[15,25,35],degrees=True).as_matrix()
    path={'points_m':[[0,0,0],[1,2,3]],'definition':mode,'normals_m':[rotation[:,2]]*2,'rotations':[rotation]*2}
    world=np.diag([2.,.5,3.,1.]);world[:3,3]=[4,5,6]
    target,constraint=point_target(path,1,world)
    assert constraint==mode
    assert_allclose(target[:3,3],[6,6,15])
    assert_allclose(target[:3,:3].T@target[:3,:3],np.eye(3),atol=1e-12)
    if mode!='position':
        normal=np.linalg.solve(world[:3,:3].T,rotation[:,2]);normal/=np.linalg.norm(normal)
        assert_allclose(target[:3,2],normal)


def test_worker_and_smooth_positioning_obey_speed_limit_and_fixed_rail(manager):
    original=manager.sim.arm.copy()
    manager.begin('p1',1)
    assert manager.stage=='solving'
    assert_allclose(manager.sim.arm,original)
    finish_worker(manager)
    assert manager.stage=='moving'
    assert Kin.calls[0][1]!=threading.get_ident()
    assert Kin.calls[0][0]['constraint']=='position'
    previous=manager.sim.arm.copy()
    for _ in range(1000):
        manager.tick(.01)
        assert np.max(np.abs(manager.sim.arm-previous))<=manager.speed*.01+1e-8
        assert manager.sim.rail==1.
        previous=manager.sim.arm.copy()
        if not manager.active:break
    assert manager.stage=='complete'
    assert_allclose(manager.sim.arm[:3],[50,10,10])
    assert '已到达' in manager.status.content


def test_unreachable_point_does_not_move_and_reports_residual(manager):
    before=manager.sim.arm.copy()
    manager.begin('p2',0);finish_worker(manager)
    assert manager.stage=='failed'
    assert not manager.tick(.1)
    assert_allclose(manager.sim.arm,before)
    assert '无法到达' in manager.status.content and '1000.000 mm' in manager.status.content
    assert manager.marker.color==(235,55,65)


def test_stopped_or_stale_ik_cannot_start_motion(manager):
    Kin.gate=threading.Event()
    manager.begin('p1',1);cancel=manager._cancel
    manager.stop();Kin.gate.set();finish_worker(manager)
    assert cancel.is_set() and manager.stage=='idle'
    assert_allclose(manager.sim.arm,np.zeros(6))
    Kin.gate=threading.Event()
    manager.begin('p1',1)
    manager.sim.scene.geometry_targets()['skin']['world_transform'][0,3]+=.01
    Kin.gate.set();finish_worker(manager)
    assert manager.stage=='idle' and '过期' in manager.status.content
    assert_allclose(manager.sim.arm,np.zeros(6))


def test_tcp_or_joint_change_cancels_before_any_further_command(manager):
    manager.begin('p1',1);finish_worker(manager)
    manager.sim.model.tcp_spec={'xyz_m':[.01,0,0]}
    assert manager.tick(.001) is False
    assert_allclose(manager.sim.arm,np.zeros(6))
    manager.begin('p1',1);finish_worker(manager)
    manager.sim.arm[3]=8.
    assert manager.tick(.001) is False
    assert manager.sim.arm[3]==8.


def test_cancellation_on_other_motion_and_point_selection(manager):
    manager.begin('p1',1);finish_worker(manager)
    manager.before_action('menu:inspector');assert manager.active
    manager.before_action('joint:a1');assert not manager.active
    manager.begin('p1',1);finish_worker(manager)
    manager.select('p2',0);assert not manager.active
    manager.dispatch('paths:goto',{'session':'old-scene','path':'p1','index':1})
    assert not manager.active


def test_point_indices_exact_and_removed_path_clears_marker(manager):
    manager.select('p1',1)
    assert manager.point_ui.value==2
    assert manager.marker.position[0]==1.05
    manager.sim.geometry.state['paths'].pop(0)
    manager.update()
    assert manager.selected is None and not manager.marker.visible
    for index in (True,-1,2,1.5):
        with pytest.raises(ValueError):point_target(manager.path('p2'),index,np.eye(4))


def test_delete_selected_path_cancels_pending_ik_preserves_other_path_and_saves(manager):
    other=copy.deepcopy(manager.path('p2'))
    Kin.gate=threading.Event()
    manager.begin('p1',1);cancel=manager._cancel
    # The other editor may have a different dropdown selection; delete by ID.
    manager.sim.geometry.path_choice.value='<边界二> · p2'
    manager.dispatch('paths:delete')
    assert cancel.is_set() and not manager.active
    Kin.gate.set();finish_worker(manager)
    assert manager.sim.geometry.state['paths']==[other]
    assert manager.sim.config['geometry_workbench']['paths']==[other]
    assert manager.selected is None and manager.delete_button.disabled
    assert not manager.marker.visible and not manager.label.visible
    assert_allclose(manager.sim.arm,np.zeros(6))
    manager.sim.persist_settings.assert_called_once()
    assert '已删除轨迹' in manager.status.content
    manager.select('p2',0);manager.dispatch('paths:delete')
    assert manager.sim.geometry.state['paths']==[]
    assert '暂无轨迹' in manager.tree.content
    assert manager.move_button.disabled and manager.delete_button.disabled
    manager.dispatch('paths:delete')
    assert '请先点开要删除的轨迹' in manager.status.content
    assert manager.sim.persist_settings.call_count==2


def test_actual_robot_ik_with_parameter_errors_and_all_three_constraints():
    config=load_config(ROOT/'configs/kr300_scene.json')
    config['tool_tcp']={'parent_link':'flange','xyz_m':[.265,0,-.4],'rpy_deg':[0,0,0]}
    from skin_tracker.robot_errors import example_errors
    config['robot_parameter_errors']=example_errors()
    model=WorkcellModel(config)
    kin=RobotKinematics(model,nominal=False)
    seed=np.array([18.,-64.,112.,-76.,-78.,6.])
    goal=kin.pose(1.7,seed+[1.,-.4,.5,.8,-.2,.5])
    path={'points_m':[goal[:3,3].tolist()]*2,'rotations':[goal[:3,:3].tolist()]*2,
          'normals_m':[goal[:3,2].tolist()]*2}
    for mode in ('position','normal','pose'):
        target,constraint=point_target({**path,'definition':mode},0,np.eye(4))
        result=kin.solve(target,1.7,seed,constraint=constraint,multi_seed=True,max_nfev=180)
        assert result.success
        model.update(1.7,result.arm_deg)
        actual=model.tcp_transform
        assert np.linalg.norm(actual[:3,3]-goal[:3,3])<=.0002
        if mode!='position':assert np.rad2deg(np.arccos(np.clip(actual[:3,2]@goal[:3,2],-1,1)))<=.2
