from contextlib import nullcontext
from queue import SimpleQueue
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
import pytest
import trimesh

from skin_tracker.collision import CollisionObject, CollisionContact, CollisionReport
from skin_tracker.detection import DetectionController, validate_detection, _worker, optical_obstacles, OPTICAL_WINDOWS
from skin_tracker.scene_geometry import SceneGeometry
from skin_tracker.visibility import Occlusion


class Gui:
    def add_folder(self,*args,**kwargs): return nullcontext()
    def add_markdown(self,text): return NS(content=text)
    def add_checkbox(self,*args,**kwargs): return NS()
    def add_slider(self,*args,**kwargs): return NS()
    def add_number(self,*args,**kwargs): return NS()


def controller():
    scene=NS(add_line_segments=lambda *a,**k:NS(visible=False),
             add_icosphere=lambda *a,**k:NS(visible=False),add_label=lambda *a,**k:NS(visible=False))
    sim=NS(config={},server=NS(gui=Gui(),scene=scene),watch=lambda h,e:h,
           scene=NS(beam=NS(colors=None,visible=False)),events=SimpleQueue())
    return DetectionController(sim)


def test_fixed_assembly_and_adjacent_filter_does_not_exclude_distal_collision():
    inventory=SceneGeometry.__new__(SceneGeometry)
    inventory._fixed=[("wrist","flange"),("flange","tool"),("flange","stsbase")]
    inventory._adjacent=[("elbow","wrist"),("stsbase","stsyaw"),("stsyaw","stshead")]
    inventory.objects=[NS(id=x,link=x,category="robot") for x in
        ("base","elbow","wrist","flange","tool","stsbase","stsyaw","stshead")]
    inventory.objects += [NS(id=x,link=None,category="environment") for x in ("skin","fixture")]
    excluded={frozenset(pair) for pair in inventory._exclusions()}
    assert frozenset(("tool","stsbase")) in excluded
    assert frozenset(("elbow","tool")) in excluded
    assert frozenset(("base","tool")) not in excluded
    assert frozenset(("stsbase","stshead")) not in excluded
    assert frozenset(("tool","skin")) not in excluded
    assert frozenset(("skin","fixture")) in excluded


@pytest.mark.parametrize("data",[{"frequency_hz":0},{"occlusion":1},
    {"start_margin_mm":float("nan")},{"end_margin_mm":201},{"unknown":True}])
def test_detection_preflight(data):
    with pytest.raises(ValueError): validate_detection(data)


def test_setting_change_does_not_start_second_worker_on_same_checker():
    c=controller(); old=c._token
    c._pending=True; c._busy=old
    c.dispatch("detect:occlusion",False)
    assert c._pending and c._token is not old
    c.dispatch("detect:error",dict(token=old,message="outdated"))
    assert not c._pending
    assert "outdated" not in c.collision_status.content


def test_old_scene_report_does_not_overwrite_current_display():
    c=controller(); old=c._token
    c.close()
    c.dispatch("detect:result",dict(token=old))
    assert c.result is None


@pytest.mark.parametrize("motion",["demo","path_point"])
def test_optional_collision_pause_leaves_manual_reposition_available(motion):
    c=controller()
    c.settings["pause_on_collision"]=True
    sim=c.sim
    sim.playing=motion=="demo"; sim.entry=None; sim.transfer=None
    sim.path_manager=NS(active=motion=="path_point",stop=Mock())
    sim.execution=NS(playing=False,pause=Mock())
    sim.tcp_drag=NS(enabled=False,manual_stop=Mock())
    sim.stop=Mock(); sim.feedback=NS(content="")
    objects=[CollisionObject(x,x,trimesh.creation.box(),category=kind) for x,kind in (("arm","robot"),("skin","environment"))]
    report=CollisionReport([CollisionContact("arm","skin","arm","skin","surface",0.)],"FCL",.001,1,1,[])
    c.dispatch("detect:result",dict(token=c._token,checker=None,report=report,
        obstruction=Occlusion(False),objects=objects,aligned=True,sampled=0.))
    sim.stop.assert_called_once(); sim.execution.pause.assert_called_once()
    if motion=="path_point":sim.path_manager.stop.assert_called_once()
    assert "环境碰撞 1" in c.collision_status.content
    assert c.boxes.visible


def test_zero_length_beam_reports_error_not_clear_line():
    events=SimpleQueue(); token=object()
    _worker(events,token,[],[],None,{"collision":False,"occlusion":True,
            "start_margin_mm":0.,"end_margin_mm":0.},np.zeros(3),np.zeros(3),True,0.)
    action,value=events.get_nowait()
    assert action=="detect:error" and value["token"] is token


@pytest.mark.parametrize("phase, allow_tip", [("lead_in", True), ("lead_out", True), ("transfer", False)])
def test_replay_tangent_leads_apply_the_planned_tip_contact_rule(phase, allow_tip):
    events = SimpleQueue()
    checker = Mock()
    contact = Mock()
    checker.check.return_value.colliding = True
    _worker(events, object(), [], [], checker, {"collision": True, "occlusion": False},
            np.zeros(3), np.ones(3), True, 0., sample_phase=phase, cutting_contact=contact)
    assert events.get_nowait()[0] == "detect:result"
    assert contact.filter.called == allow_tip


def test_replay_uses_current_playback_collision_and_ignores_old_reports():
    c=controller()
    c.settings["pause_on_collision"]=True
    playback=NS(active=True,paused=False,motion_token=object(),pause=Mock(),status="多站位仿真已暂停")
    c.sim.multistation=NS(playback=playback)
    c.sim.feedback=NS(content="")
    objects=[CollisionObject(x,x,trimesh.creation.box(),category=k)
             for x,k in (("arm","robot"),("fixture","environment"))]
    report=CollisionReport([CollisionContact("arm","fixture","arm","fixture","surface",0.)],"FCL",.001,1,1,[])
    value=dict(token=c._token,checker=None,report=report,obstruction=Occlusion(False),
               objects=objects,aligned=True,sampled=0.)
    c.dispatch("detect:result",value)
    assert c.result is None
    playback.pause.assert_not_called()
    c.dispatch("detect:result",{**value,"playback_token":playback.motion_token})
    playback.pause.assert_called_once()
    assert "fixture" in playback.pause.call_args.args[0]


def test_optical_window_identity_alone_does_not_ignore_other_geometry(monkeypatch):
    import hashlib
    mesh=trimesh.creation.box()
    obj=CollisionObject("sts:p0019","window",mesh)
    obstacles,windows=optical_obstacles([obj],True)
    assert obstacles==[obj] and windows==[]
    signature=hashlib.sha256(np.asarray(mesh.vertices,dtype="<f8").tobytes()+np.asarray(mesh.faces,dtype="<i8").tobytes()).hexdigest()
    monkeypatch.setitem(OPTICAL_WINDOWS,"sts:p0019",signature)
    obstacles,windows=optical_obstacles([obj],True)
    assert not obstacles and windows==[obj.id]
    assert optical_obstacles([obj],False)==([obj],[])


def test_transfer_replay_stops_only_for_current_blocked_beam():
    c = controller()
    transfer = NS(playing=True, motion_token=object(), stop_playback=Mock())
    c.sim.transfer_planning = transfer
    c.sim.feedback = NS(content="")
    value = dict(token=c._token, checker=None, report=None, objects=[], aligned=True,
                 obstruction=Occlusion(True, "fixture", "夹具", np.zeros(3), .1), sampled=0.)
    c.dispatch("detect:result", value)
    transfer.stop_playback.assert_not_called()
    c.dispatch("detect:result", {**value, "playback_token":transfer.motion_token})
    transfer.stop_playback.assert_called_once()
    assert "夹具" in c.sim.feedback.content
    assert not c.hit.visible and not c.hit_label.visible
    c.sim.scene.beam.visible=True
    c.update_visuals()
    assert c.hit.visible and c.hit_label.visible
    c.sim.scene.beam.visible=False
    c.update_visuals()
    assert not c.hit.visible and not c.hit_label.visible
