"""Comparison ownership, immutable references, failure accounting and streamed output."""
from collections import deque
import copy
import csv
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from skin_tracker.closed_loop import validate_settings,CONTROLLER_LABELS
from skin_tracker.controller_comparison import ControllerComparison,METHODS,comparison_html


class Execution:
    def __init__(self,loop):
        self.loop=loop;self.plan=NS(rail_m=.9,arm_deg=np.array([[0.]*6,[.1]*6]),
            distance_m=np.array([0.,.1]),points_world=np.array([[0.,0.,0.],[.1,0.,0.]]),
            rotations_world=np.array([np.eye(3),np.eye(3)]))
        self._fingerprint='same';self._snapshot={'path_name':'轨迹 <one>'}
        self.speed_mm_s=30.;self.entry_speed_deg_s=15.;self.mode='position'
        self._distance=0.;self.planning=False;self.stage='ready';self.playing=False
        self.status_ui=NS(content='ready');self.starts=[];self.plan_calls=0
    @property
    def paused(self):return self.stage in {'entry','path'} and not self.playing
    def stop(self):self.playing=False;self.stage='ready';self._distance=0.
    def pause(self):self.playing=False
    def _validate_playback(self):return self.plan is not None
    def _start(self):
        if not self.paused:
            self.starts.append((self.plan,self.loop.settings['mode']))
            self.loop.clear();self.loop.run_settings=copy.deepcopy(self.loop.settings)
        self.playing=True;self.stage='path'
    def dispatch(self,action):
        assert action=='exec:plan';self.plan_calls+=1;self.planning=True;self.stage='planning'


@pytest.fixture
def batch(tmp_path,monkeypatch):
    def gui(self):
        for name in ('start_button','pause_button','skip_button','stop_button','export_button','progress','status','results_ui'):
            setattr(self,name,NS(value=0.,content='',disabled=False))
        self.show_open=NS(value=True);self.output=NS(value=str(tmp_path))
    monkeypatch.setattr(ControllerComparison,'gui',gui)
    loop=NS(settings=validate_settings({'mode':'task_pi','noise_position_mm':.05}),errors={'enabled':True},
            mode_ui=NS(value=CONTROLLER_LABELS['task_pi']),status_ui=NS(content=''),run_settings=None,
            _sync_method_fields=lambda:None,_check_reference_speed=lambda ex:None,
            measurement_problem=lambda:None,records=deque(maxlen=1))
    def clear():
        loop.count=0;loop.sums=np.zeros(4);loop.maxima=np.zeros(4);loop.saturated=0;loop.records.clear()
    loop.clear=clear;clear()
    loop.sim=NS(config={'closed_loop':copy.deepcopy(loop.settings)},rail=.9,arm=np.zeros(6),stop=lambda:None,
        tcp_drag=NS(manual_stop=lambda:None),detection=NS(settings={'pause_on_collision':True},result=None),
        feedback=NS(content=''))
    loop.sim.execution=Execution(loop)
    result=ControllerComparison(loop);loop.comparison=result
    return result


def record(batch,t=0.,distance=0.,error=1.):
    loop=batch.loop;T=np.eye(4)
    sample=dict(time_s=t,distance_m=distance,q=np.zeros(6),q_ref=np.zeros(6),
        errors=np.array([error,.02,1.,.03]),measured_errors=[error,.02],desired=T,actual=T,measured=T)
    loop.count+=1;loop.sums+=sample['errors']**2;loop.maxima=np.maximum(loop.maxima,sample['errors'])
    loop.records.append(sample);batch.record(sample)


def test_reuses_one_plan_resets_each_method_and_restores_selection(batch):
    plan=batch.sim.execution.plan;original=copy.deepcopy(batch.loop.settings)
    batch.start()
    for method in METHODS:
        assert batch.loop.settings['mode']==method
        assert batch.loop.count==0
        record(batch);record(batch,1.,.1,.2)
        batch.sim.execution.stage='complete';batch.sim.execution.playing=False;batch.tick()
    assert not batch.active and batch.phase=='complete'
    assert batch.loop.settings==original and batch.sim.config['closed_loop']==original
    assert [m for p,m in batch.sim.execution.starts]==list(METHODS)
    assert all(p is plan for p,m in batch.sim.execution.starts)
    assert batch.sim.execution.plan_calls==0
    assert all(r['status']=='complete' and r['samples']==2 for r in batch.rows)
    meta=json.loads((batch.directory/'summary.json').read_text(encoding='utf-8'))
    assert meta['phase']=='complete' and meta['context']['plan_sha256']
    assert np.array_equal(np.load(batch.directory/'reference_plan.npz')['arm_deg'],plan.arm_deg)
    assert '&lt;one&gt;' in (batch.directory/'report.html').read_text(encoding='utf-8')


def test_missing_plan_is_created_once_then_shared(batch):
    ex=batch.sim.execution;plan=ex.plan;ex.plan=None
    batch.start();assert batch.phase=='planning' and ex.plan_calls==1
    batch.tick();assert ex.starts==[]
    ex.plan=plan;ex.planning=False;ex.stage='ready';batch.tick()
    assert batch.phase=='running' and ex.plan_calls==1
    batch.cancel('test cleanup')


def test_control_failure_is_partial_and_next_method_runs(batch):
    batch.start();record(batch,1.,.02,.4)
    batch.fail('correction limit');batch.sim.execution.pause();batch.tick()
    assert batch.rows[0]['status']=='failed' and batch.rows[0]['completion_pct']==20.
    assert batch.rows[0]['reason']=='correction limit' and batch.index==1
    assert batch.loop.count==0 and batch.loop.settings['mode']=='ik_p'
    batch.cancel('cleanup')


def test_pause_and_measurement_loss_do_not_reset_or_advance(batch):
    batch.start();record(batch,1.,.02)
    starts=len(batch.sim.execution.starts);batch.pause_resume();batch.tick()
    assert batch.active and batch.index==0 and batch.loop.count==1
    batch.loop.measurement_problem=lambda:'blocked'
    with pytest.raises(ValueError,match='blocked'):batch.pause_resume()
    assert batch.sim.execution.paused
    batch.loop.measurement_problem=lambda:None
    batch.pause_resume();assert len(batch.sim.execution.starts)==starts
    batch.cancel('cleanup')


def test_user_mutation_cancels_before_apply_but_view_and_detector_events_do_not(batch):
    batch.start();record(batch,1.,.02)
    for action in ['menu:mode','detect:result','detect:error','compare:display','save','loop:measurement_valid']:
        assert not batch.before_action(action,None) and batch.active
    assert batch.before_action('exec:play',None) and batch.active and batch.sim.execution.paused
    assert not batch.before_action('exec:speed',50.)
    assert not batch.active and batch.rows[0]['status']=='cancelled'
    assert all(r['status']=='not_run' for r in batch.rows[1:])
    assert batch.loop.settings['mode']=='task_pi'


def test_streaming_csv_survives_bounded_single_run_memory(batch):
    batch.start()
    for i in range(100):record(batch,i*.004,i*.001)
    assert len(batch.loop.records)==1
    batch.cancel('stop')
    with (batch.directory/'open_loop.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==100 and batch.rows[0]['samples']==100
    assert float(rows[-1]['time_s'])==99*.004
    assert batch.rows[1]['rms']==[None,None]


def test_failed_and_skipped_results_have_no_full_path_improvement(batch):
    batch.start();record(batch,1.,.1)
    batch.sim.execution.stage='complete';batch.tick()
    record(batch,.1,.01,.001);batch.dispatch('compare:skip')
    assert batch.rows[1]['status']=='skipped'
    html=comparison_html(batch.rows,batch.curves,batch.length,detailed=True)
    assert '99.90%' not in html
    batch.cancel('cleanup')


def test_invalidated_reference_cancels_remaining_runs(batch):
    batch.start();batch.sim.execution.plan=None;batch.tick()
    assert not batch.active and batch.phase=='cancelled'
    assert len(batch.rows)==5
