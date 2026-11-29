"""Campaign permission boundaries; no model/data decodes or hardware required."""
import copy,hashlib,json
from pathlib import Path
import pytest
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as owner


@pytest.mark.parametrize('role,state,expected',[
 ('epoch',None,(0,3694,'BASELINE_VAL_PENDING')),
 ('qualification_reference',None,(0,2,'BASELINE_VAL_PENDING')),
 ('qualification_interrupted',None,(0,1,'TRAIN')),
 ('qualification_cold',None,(1,2,'TRAIN')),
 ('resume',{'global_optimizer_updates':256,'phase':'TRAIN'},(256,3694,'TRAIN')),
 ('resume',{'global_optimizer_updates':3694,'phase':'VAL_PENDING'},(3694,3694,'VAL_PENDING')),
 ('resume',{'global_optimizer_updates':110820,'phase':'VAL_PENDING'},(110820,110820,'VAL_PENDING')),
 ('resume',{'global_optimizer_updates':3694,'phase':'EPOCH_COMPLETE'},(3694,7388,'EPOCH_COMPLETE')),
 ('resume',{'global_optimizer_updates':29*3694,'phase':'EPOCH_COMPLETE'},(29*3694,30*3694,'EPOCH_COMPLETE')),
])
def test_segment_has_exact_remaining_epoch_or_validation_permission(role,state,expected):
 assert owner.segment_bounds(role,state)==expected


@pytest.mark.parametrize('state',[
 {'global_optimizer_updates':110820,'phase':'EPOCH_COMPLETE'},
 {'global_optimizer_updates':True,'phase':'TRAIN'},
 {'global_optimizer_updates':-1,'phase':'TRAIN'},
 {'global_optimizer_updates':3693,'phase':'VAL_PENDING'},
 {'global_optimizer_updates':3694,'phase':'EARLY_STOP'},
 {'global_optimizer_updates':3694,'phase':'MAX_EPOCHS'},
])
def test_terminal_forged_and_nonboundary_continuation_rejected(state):
 with pytest.raises((ValueError,AssertionError)):owner.segment_bounds('resume',state)


@pytest.fixture
def inspector(tmp_path,monkeypatch):
 repo=tmp_path/'repo';repo.mkdir();(repo/'configs/research').mkdir(parents=True);e=tmp_path/'e';e.mkdir()
 name='NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_001';path=repo/'configs/research'/(name+'.json')
 def publish(path,value):
  path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,sort_keys=True)+'\n')
  return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 def read(binding):
  p=Path(binding['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==binding['sha256'];return json.loads(p.read_text())
 plan={'run_id':name,'stage':name.lower(),'role':'epoch','output_root':'/home/andre2/GX1_RUNS/'+name,
  'starting_cursor':0,'ending_cursor':3694,'metadata':{'runtime':{'stub':'no GPU'}},'source_qualification':{},
  'validation_manifest':{},'parent_campaign_checkpoint':None,'qualification_reference':None,
  'metadata_input_roles':[],'inputs':{},'payload_stat':{}}
 binding=publish(path,plan);policy={k:False for k in owner.GLOBAL_FLAGS}
 selected=owner.read(owner.DESIGN)['stage'];policy['current_work']={'active_stage':selected,'current_research_id':selected}
 policy[name.lower()]={
  'status':'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'role':'epoch','source_design':owner.DESIGN,
  'source_qualification':{},'execution_authorized':False,'training_authorized':False,'optimizer_authorized':False,
  'main_fit_authorized':False,'development_VAL_authorized':False,'remaining_invocations':0,'relaunch_allowed':False,
  'test_authorized':False,'spending_authorized':False}
 policy_path=repo/'NEXT_RUN_POLICY.json';publish(policy_path,policy)
 monkeypatch.setattr(owner,'REPO',repo);monkeypatch.setattr(owner,'E',e);monkeypatch.setattr(owner,'read',read)
 monkeypatch.setattr(owner.o,'POLICY',policy_path)
 monkeypatch.setattr(owner,'build_campaign_plan',lambda *args,**kwargs:copy.deepcopy(plan))
 monkeypatch.setattr(owner.core,'collect_future_cuda_runtime_metadata',lambda:{'stub':'no GPU'})
 monkeypatch.setattr(owner.core,'future_cuda_runtime_matches',lambda a,b:None if a==b else (_ for _ in()).throw(ValueError('runtime')))
 monkeypatch.setattr(owner.subprocess,'check_output',lambda *a,**k:'work/gx1-current\n')
 monkeypatch.chdir(repo)
 return repo,e,plan,binding,policy,policy_path,publish


def test_preflight_never_grants_training_permission(inspector):
 _,_,_,binding,_,_,_=inspector
 observed=owner.require_current_ta_campaign_metadata(plan_path=binding['path'],plan_sha256=binding['sha256'])
 assert observed['preflight']is True


@pytest.mark.parametrize('flag',owner.GLOBAL_FLAGS)
def test_preflight_rejects_any_open_global_permission(inspector,flag):
 _,_,_,binding,p,path,publish=inspector;p[flag]=True;publish(path,p)
 with pytest.raises((ValueError,AssertionError)):owner.require_current_ta_campaign_metadata(plan_path=binding['path'],plan_sha256=binding['sha256'])


@pytest.mark.parametrize('fault',['other_invocation','other_authority','other_bool_invocation','own_invocation','own_authority','own_integer_authority','nested_lane','snapshot','selector'])
def test_no_concurrent_gate_or_stale_admission(inspector,fault):
 _,e,plan,binding,p,path,publish=inspector
 if fault.startswith('other_'):
  p['native_other_route']={'remaining_invocations':0,'training_authorized':False}
  key={'other_invocation':'remaining_invocations','other_authority':'training_authorized','other_bool_invocation':'remaining_invocations'}[fault]
  p['native_other_route'][key]=True if fault!='other_invocation'else 1
 elif fault=='own_invocation':p[plan['stage']]['remaining_invocations']=1
 elif fault=='own_authority':p[plan['stage']]['execution_authorized']=True
 elif fault=='own_integer_authority':p[plan['stage']]['execution_authorized']=0
 elif fault=='nested_lane':p['native_other_route']={'lane_gates':{'x':{'remaining_invocations':1,'execution_authorized':False,'training_authorized':False,'relaunch_allowed':False}}}
 elif fault=='selector':p['current_work']['active_stage']='other'
 else:publish(e/(plan['run_id']+'_ADMITTED_POLICY.json'),p)
 publish(path,p)
 with pytest.raises((ValueError,AssertionError)):owner.require_current_ta_campaign_metadata(plan_path=binding['path'],plan_sha256=binding['sha256'])


@pytest.mark.parametrize('role,updates,main,val',[
 ('epoch',3694,True,True),('resume',0,False,True),('qualification_reference',2,False,False),
 ('qualification_interrupted',1,False,False),('qualification_cold',1,False,False)])
def test_gate_authority_follows_actual_segment_permissions(monkeypatch,role,updates,main,val):
 monkeypatch.setattr(owner,'read',lambda _: {'role':role,'source_qualification':{},'starting_cursor':0,'ending_cursor':updates})
 g=owner.gate_campaign({'path':'test','sha256':'0'*64},True)
 assert g['main_fit_authorized']is main and g['development_VAL_authorized']is val
 assert g['optimizer_authorized']is bool(updates)
 assert g['remaining_invocations']==1 and g['test_authorized']is g['relaunch_allowed']is False
