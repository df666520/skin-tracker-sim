"""Calibration dataset isolation, units, coordinate frames, and persistence contracts."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from numpy.testing import assert_allclose
import pytest

from skin_tracker.calibration import (validate_calibration,make_dataset,poe_poses,flange_kinematics,
    mm,scene_fingerprint,observation_world_points,export_report,result_html,prepare_run)
from skin_tracker.config import load_config,KR300_CONFIG,save_config
from skin_tracker.model import WorkcellModel
from skin_tracker.robot_errors import example_errors


@pytest.fixture
def sim():
    c=load_config(KR300_CONFIG);c['robot_base_rpy_deg']=[3.,-5.,67.]
    c['tool_tcp']=dict(parent_link='flange',xyz_m=[.265,0,-.4],rpy_deg=[180,2,-270])
    m=WorkcellModel(c)
    return NS(config=c,model=m,rail=1.3,arm=np.array(c['initial_arm_deg']),tracker=np.array(c['tracker_position_m']))


def small(**extra):
    return validate_calibration(dict(candidates=24,selected=12,validation=16,**extra))


def test_dataset_preserves_robot_tcp_sts_and_config_and_matches_physical_fk(sim):
    sim.model.set_parameter_errors(example_errors());sim.config['robot_parameter_errors']=example_errors()
    cfg=copy.deepcopy(sim.model.config);q=sim.model.urdf.cfg.copy();sts=sim.model.attachment.cfg.copy()
    tcp=sim.model.tcp_spec;original=copy.deepcopy(sim.config)
    data=make_dataset(sim,small(x_translation_mm=[.2,-.1,.3],x_rotation_deg=[.1,-.2,.3]))
    a=data['arrays'];physical,_=flange_kinematics(sim.model,False)
    assert sim.model.config==cfg and sim.config==original and sim.model.tcp_spec==tcp
    assert_allclose(sim.model.urdf.cfg,q);assert_allclose(sim.model.attachment.cfg,sts)
    assert_allclose(sim.model.tcp_spec['xyz_m'],[.265,0,-.4])
    for i in range(24):
        true_flange=mm(np.linalg.inv(a['base_world'])@physical.pose(sim.rail,a['qCalControllerDeg'][i]))
        assert_allclose(a['Bcal_true'][i],np.linalg.inv(a['Y_true'])@true_flange@a['X_true'],atol=1e-8)
    assert_allclose(np.rad2deg(a['qCal'])+a['q_reference_deg'],a['qCalControllerDeg'])
    assert observation_world_points(data).shape==(24,3)
    assert not any(np.allclose(q,v) for q in a['qCal'] for v in a['qVal'])


def test_true_geometry_only_changes_observations_and_validation_never_has_noise(sim):
    ideal=make_dataset(sim,small(noise_position_mm=0,noise_rotation_deg=0))
    sim.model.set_parameter_errors(example_errors());sim.config['robot_parameter_errors']=example_errors()
    noisy=make_dataset(sim,small(noise_position_mm=.1,noise_rotation_deg=.01))
    clean=make_dataset(sim,small(noise_position_mm=0,noise_rotation_deg=0))
    repeat=make_dataset(sim,small(noise_position_mm=.1,noise_rotation_deg=.01))
    for key in ('xi_nom','M_fixed','Acal','qCal','qVal'):
        assert_allclose(ideal['arrays'][key],clean['arrays'][key],atol=1e-12)
    assert np.max(abs(ideal['arrays']['Bcal_true']-clean['arrays']['Bcal_true']))>.01
    assert_allclose(noisy['arrays']['Bval_true'],clean['arrays']['Bval_true'])
    assert_allclose(noisy['arrays']['Bcal_meas'],repeat['arrays']['Bcal_meas'],atol=0)
    assert_allclose(clean['arrays']['Bcal_meas'],clean['arrays']['Bcal_true'],atol=0)
    assert scene_fingerprint(sim)==noisy['fingerprint']


def test_ideal_poe_prediction_has_zero_heldout_residual_and_right_handeye_bias(sim):
    data=make_dataset(sim,small(noise_position_mm=0,noise_rotation_deg=0))
    a=data['arrays']
    predicted=np.linalg.inv(a['Y_nom'])@poe_poses(a['xi_nom'],a['M_fixed'],a['qVal'])@a['X_nom']
    assert_allclose(predicted,a['Bval_true'],atol=1e-10)
    changed=make_dataset(sim,small(x_translation_mm=[1,0,0]))['arrays']
    assert_allclose(changed['X_true'][:3,3]-a['X_nom'][:3,3],a['X_nom'][:3,0],atol=1e-12)


@pytest.mark.parametrize('kwargs',[{'selected':90},{'seed':True},{'candidates':20.5},
    {'noise_position_mm':float('nan')},{'x_translation_mm':[0,0]},
    {'sample_half_range_deg':[0]*6},{'d_retention':1.1},{'unknown':1}])
def test_invalid_calibration_settings_rejected(kwargs):
    with pytest.raises(ValueError):validate_calibration(kwargs)


def test_calibration_settings_scene_round_trip_and_failure_report(sim,tmp_path):
    sim.config['system_calibration']=small(x_translation_mm=[.3,.1,-.2])
    path=save_config(sim.config,tmp_path/'scene.json')
    assert load_config(path)['system_calibration']==sim.config['system_calibration']
    result=dict(status='completed_with_failures',rows=[dict(method='poe_joint',selection='random',status='failed',error='<bad>')])
    export_report(tmp_path,result)
    assert '失败' in result_html(result) and '—' in result_html(result)
    assert (tmp_path/'summary.csv').is_file() and (tmp_path/'report.html').is_file()
    assert 'RMS' in result_html(result)


def test_missing_matlab_fails_before_creating_run(sim,tmp_path):
    data=make_dataset(sim,small(matlab_path=str(tmp_path/'missing.exe')))
    with pytest.raises(ValueError,match='MATLAB'):prepare_run(data,'single')
