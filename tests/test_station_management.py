"""Station edits must preserve names, movement targets, and saved scenes."""
import copy
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from skin_tracker.config import KR300_CONFIG, load_config, save_config
from skin_tracker.interface_language import _markup, english
from skin_tracker.model import WorkcellModel
from skin_tracker.scene import WorkcellScene
from skin_tracker.stations import removed_station, station_labels
from tests.test_robot_setup import simulator


def make_sim(tmp_path):
    sim=simulator(WorkcellModel(load_config(KR300_CONFIG)),tmp_path)
    sim.stop()
    sim.station_labels=station_labels(sim.config)
    sim.station=NS(value=sim.station_labels[0],options=sim.station_labels)
    sim.station_delete_button=NS()
    sim.station_delete_note=NS()
    sim.station_cancel_button=NS()
    sim.station_confirm_button=NS()
    sim._show_station_delete()
    sim.station_name_ui=NS(value="工件中间站")
    sim.station_position_ui=NS(value=2100.)
    scene=WorkcellScene.__new__(WorkcellScene)
    scene.config=sim.config
    scene.server=NS(scene=Mock())
    scene.physical_meshes={}
    scene.station_root=Mock()
    scene.refresh_stations(sim.config)
    sim.scene=scene
    return sim


def test_add_capture_sort_move_and_reload(tmp_path):
    sim=make_sim(tmp_path)
    old_names=sim.config['station_names'].copy()
    old_positions=sim.config['stations_m'].copy()
    old_handles=sim.scene.station_handles.copy()
    root=sim.scene.station_root
    sim.rail=2.1
    sim.dispatch('station_capture',None)
    assert sim.station_position_ui.value==2100.
    sim.dispatch('station_add',None)
    assert sim.rail==2.1 and sim.transfer is None
    assert sim.config['station_names']==old_names[:2]+['工件中间站']+old_names[2:]
    assert sim.config['stations_m']==old_positions[:2]+[2.1]+old_positions[2:]
    assert sim.station.value==station_labels(sim.config)[2]
    assert sim.station_name_ui.value=='S5'
    assert sim.scene.station_root is root
    assert len(sim.scene.station_handles)==10
    assert len(sim.scene.physical_meshes)==5
    for handle in old_handles:assert handle.remove.called
    assert sim.scene.server.scene.add_label.call_args_list[-3].args[1].startswith('工件中间站')
    restored=load_config(sim.scene_path.value)
    assert restored['station_names']==sim.config['station_names']
    assert restored['stations_m']==sim.config['stations_m']
    # Inserting before S3 must not change S3's physical target.
    sim.dispatch('station',station_labels(sim.config)[3])
    sim.dispatch('go_station',None)
    sim.advance_station(sim.transfer[0]+3)
    assert sim.rail==old_positions[2]
    sim.dispatch('station',station_labels(sim.config)[2])
    sim.dispatch('go_station',None)
    sim.advance_station(sim.transfer[0]+3)
    assert sim.rail==2.1 and '工件中间站' in sim.feedback.content


def test_bad_station_inputs_do_not_change_scene_or_motion(tmp_path):
    sim=make_sim(tmp_path)
    original=copy.deepcopy(sim.config)
    handles=sim.scene.station_handles.copy()
    for name,position in [('S1',2100.),('重复位置',900.),('越界',999999.),
                          ('非法值',float('nan')),('',2100.),('a\nb',2100.)]:
        sim.station_name_ui.value=name;sim.station_position_ui.value=position
        transfer=(123.,1.,2.);sim.transfer=transfer
        with pytest.raises(ValueError):sim.dispatch('station_add',None)
        assert sim.config==original and sim.transfer==transfer
        assert sim.scene.station_handles==handles
    assert not Path(sim.scene_path.value).exists()


def test_legacy_scenes_get_stable_names_and_invalid_names_fail_load(tmp_path):
    config=load_config(KR300_CONFIG)
    config.pop('station_names',None)
    path=save_config(config,tmp_path/'legacy.json')
    loaded=load_config(path)
    assert loaded['station_names']==['S1','S2','S3','S4']
    for names in [['S1'],['S1','S1','S3','S4'],['S1','S2',' ','S4']]:
        config['station_names']=names
        save_config(config,path)
        with pytest.raises(ValueError):load_config(path)


def test_delete_current_station_refreshes_scene_and_planning_without_moving(tmp_path):
    sim=make_sim(tmp_path)
    sim.multistation=Mock()
    sim.multistation.playback.active=True
    sim.mdp_tests=Mock()
    labels=sim.station_labels.copy()
    handles=sim.scene.station_handles.copy()
    rail,arm=sim.rail,sim.arm.copy()
    sim.transfer=(0.,rail,2.5)
    sim.progress=.5
    sim.dispatch("station_delete",None)
    assert sim.station_confirm_button.visible and sim.station_cancel_button.visible
    assert labels[0] in sim.station_delete_note.content
    assert sim.transfer and not Path(sim.scene_path.value).exists()
    sim.multistation.playback.stop.assert_not_called()
    sim.dispatch("station_delete_confirm",None)
    assert sim.rail==rail and (sim.arm==arm).all()
    assert sim.transfer is None and sim.progress==0
    assert sim.station.options==labels[1:] and sim.station.value==labels[1]
    assert not sim.station_confirm_button.visible and sim.station_delete_button.visible
    assert len(sim.scene.station_handles)==6 and len(sim.scene.physical_meshes)==3
    for handle in handles:assert handle.remove.called
    sim.multistation.playback.stop.assert_called_once()
    sim.multistation.update.assert_called_once_with(force=True)
    sim.mdp_tests.update.assert_called_once_with(force=True)
    assert english(sim.feedback.content).startswith("Deleted station "+labels[0]+". Rail position unchanged. Saved to ")
    restored=load_config(sim.scene_path.value)
    assert station_labels(restored)==labels[1:]
    assert restored["initial_rail_m"]==rail
    sim.dispatch("station_delete_confirm",None)
    assert sim.station.options==labels[1:]
    sim.dispatch("station",labels[2])
    sim.dispatch("go_station",None)
    sim.advance_station(sim.transfer[0]+3)
    assert sim.rail==2.5


def test_cancel_changed_target_and_unrelated_client_cannot_delete(tmp_path):
    sim=make_sim(tmp_path)
    original=copy.deepcopy(sim.config)
    handles=sim.scene.station_handles.copy()
    sim.transfer=(0.,sim.rail,1.7)
    client=object()
    for action,value in [("station_delete_cancel",client),("station",sim.station_labels[2]),
                         ("station_delete_confirm",object())]:
        sim.dispatch("station_delete",client)
        sim.dispatch(action,value)
        assert not sim.station_confirm_button.visible
        sim.dispatch("station_delete_confirm",client)
    sim.dispatch("station_delete",client)
    sim.station.value=sim.station_labels[1]  # Viser updates the control before dispatch.
    sim.dispatch("station_delete_confirm",client)
    assert sim.config==original and sim.scene.station_handles==handles
    assert sim.transfer and not Path(sim.scene_path.value).exists()


def test_minimum_station_count_and_add_after_delete(tmp_path):
    sim=make_sim(tmp_path)
    original=sim.station_labels.copy()
    for index in (1,-1):
        sim.dispatch("station",sim.station_labels[index])
        sim.dispatch("station_delete",None)
        sim.dispatch("station_delete_confirm",None)
    assert sim.station.options==[original[0],original[2]]
    assert sim.station.value==original[2]
    assert sim.station_delete_button.disabled and sim.station_delete_note.visible
    assert "two stations" in english(sim.station_delete_note.content)
    with pytest.raises(ValueError,match="两个站位"):
        removed_station(sim.config,original[0])
    sim.dispatch("station_delete",None)
    assert not sim.station_confirm_button.visible
    sim.dispatch("station_delete_confirm",None)
    assert len(load_config(sim.scene_path.value)["stations_m"])==2
    sim.station_position_ui.value=1700.
    sim.dispatch("station_add",None)
    assert not sim.station_delete_button.disabled and not sim.station_delete_note.visible
    assert sim.station.options==original[:3]


def test_delete_prompt_escapes_station_name_and_checks_exact_label(tmp_path):
    sim=make_sim(tmp_path)
    sim.station_name_ui.value="<Test & 1>"
    sim.dispatch("station_add",None)
    sim.dispatch("station_delete",None)
    prompt=_markup(sim.station_delete_note.content)
    assert "Station to delete" in prompt and "&lt;Test &amp; 1&gt; · 2.1000 m" in prompt
    assert "<Test" not in prompt
    with pytest.raises(ValueError,match="重新选择"):
        removed_station(sim.config,"<Test & 1> · 2.1100 m")
