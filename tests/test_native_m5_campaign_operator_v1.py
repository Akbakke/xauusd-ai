"""Finite supervisor ordering and permission closure, without SSH or NN."""
from pathlib import Path
from types import SimpleNamespace
import copy
import pytest
from scripts import gx1_native_ta_campaign_controller as controller
from scripts import gx1_native_ta_campaign_ops as ops


def test_admission_waits_for_separate_source_backup_and_closure_precedes_final(monkeypatch):
 events=[];binding={'path':'exact','sha256':'0'*64}
 def action(name,run,*args):
  events.append(name)
  return {'plan':binding}if name=='prepare'else {'report':{'state':{'phase':'EPOCH_COMPLETE'}}}
 def launch(*args):events.append('preflight_launch'if args[-1]else'NN_launch');return 0,'log'
 monkeypatch.setattr(controller,'ops',action);monkeypatch.setattr(controller,'launch',launch)
 monkeypatch.setattr(controller,'backup',lambda run,label:events.append('backup_'+label))
 controller.one('epoch','NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_001')
 assert events==['prepare','preflight_launch','record_preflight','backup_SOURCE','admit','NN_launch','close','backup_FINAL']


@pytest.mark.parametrize('failed_at',['preflight','source_backup','admit','close','final_backup'])
def test_failure_never_launches_or_continues_past_failed_boundary(monkeypatch,failed_at):
 events=[]
 def action(name,run,*args):
  events.append(name)
  if name==failed_at:raise RuntimeError('test boundary')
  return {'plan':{'path':'exact','sha256':'0'*64}}
 def launch(*args):
  name='preflight'if args[-1]else'NN';events.append(name)
  return (1 if failed_at=='preflight'else 0),'log'
 def backup(run,label):
  name=label.lower()+'_backup';events.append(name)
  if name==failed_at:raise RuntimeError('test backup')
 monkeypatch.setattr(controller,'ops',action);monkeypatch.setattr(controller,'launch',launch);monkeypatch.setattr(controller,'backup',backup)
 with pytest.raises((RuntimeError,AssertionError)):controller.one('epoch','NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_001')
 if failed_at in('preflight','source_backup','admit'):assert 'NN'not in events
 if failed_at=='close':assert 'final_backup'not in events


@pytest.mark.parametrize('stop_epoch',[3,30])
def test_controller_stops_at_patience_or_exact_maximum_with_explicit_parent(monkeypatch,tmp_path,stop_epoch):
 events=[]
 def one(role,name,parent):
  j=len(events)+1;events.append((role,name,parent));phase='EARLY_STOP'if j==stop_epoch<30 else'MAX_EPOCHS'if j==30 else'EPOCH_COMPLETE'
  return {'report':{'state':{'completed_epochs':j,'phase':phase,'best_epoch':0,'best_metric':0.69,'bad_epochs':3 if phase=='EARLY_STOP'else 0},'last_checkpoint':{'path':'checkpoint_'+str(j)}}}
 monkeypatch.setattr(controller,'one',one);monkeypatch.setattr(controller,'B',tmp_path);monkeypatch.setattr(controller.sys,'platform','darwin')
 monkeypatch.setattr(controller,'ops',lambda *a,**k:{'registry':None,'next_sequence':1})
 monkeypatch.setattr(controller.shutil,'disk_usage',lambda _:SimpleNamespace(free=1000*1024**3))
 monkeypatch.setattr(controller.sys,'argv',['controller','--campaign']);controller.main()
 assert len(events)==stop_epoch and events[0][0]=='epoch'and events[0][2]is None
 assert all(role=='resume'and parent=='checkpoint_'+str(j)for j,(role,name,parent)in enumerate(events[1:],1))


def test_operator_close_revokes_all_authorities_before_verification():
 p={k:True for k in ops.r.GLOBAL_FLAGS};g={'remaining_invocations':1,'execution_authorized':True,'training_authorized':True,
  'optimizer_authorized':True,'main_fit_authorized':True,'development_VAL_authorized':True,'relaunch_allowed':True}
 ops.close(p,g,'CLOSED_PENDING_VERIFICATION')
 assert all(p[k]is False for k in ops.r.GLOBAL_FLAGS)and type(g['remaining_invocations'])is int and g['remaining_invocations']==0
 assert all(g[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed'))


@pytest.mark.parametrize('phase',['TRAIN','VAL_PENDING','EPOCH_COMPLETE'])
def test_controller_restarts_from_registered_LAST_with_new_sequence(monkeypatch,tmp_path,phase):
 events=[];registry={'phase':phase,'completed_epochs':7,'latest_checkpoint':{'path':'registered_LAST','sha256':'0'*64}}
 monkeypatch.setattr(controller,'B',tmp_path);monkeypatch.setattr(controller.sys,'platform','darwin')
 monkeypatch.setattr(controller.shutil,'disk_usage',lambda _:SimpleNamespace(free=1000*1024**3))
 monkeypatch.setattr(controller,'ops',lambda *a,**k:{'registry':registry,'next_sequence':12})
 def one(role,name,parent):
  events.append((role,name,parent));return {'report':{'state':{'completed_epochs':8,'phase':'EARLY_STOP','best_epoch':4,'best_metric':0.61,'bad_epochs':3}}}
 monkeypatch.setattr(controller,'one',one);monkeypatch.setattr(controller.sys,'argv',['controller','--campaign']);controller.main()
 assert events==[('resume','NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_RESUME_20261129_012','registered_LAST')]


@pytest.mark.parametrize('phase',['EARLY_STOP','MAX_EPOCHS'])
def test_terminal_campaign_does_not_start_another_fit(monkeypatch,tmp_path,phase):
 registry={'phase':phase};monkeypatch.setattr(controller,'B',tmp_path);monkeypatch.setattr(controller.sys,'platform','darwin')
 monkeypatch.setattr(controller.shutil,'disk_usage',lambda _:SimpleNamespace(free=1000*1024**3))
 monkeypatch.setattr(controller,'ops',lambda *a,**k:{'registry':registry,'next_sequence':31})
 monkeypatch.setattr(controller,'one',lambda *a,**k:pytest.fail('terminal campaign relaunched'))
 monkeypatch.setattr(controller.sys,'argv',['controller','--campaign']);controller.main()
