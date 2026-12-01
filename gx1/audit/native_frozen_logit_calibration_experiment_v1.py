"""One fixed frozen probability pool; no fit, whole TRAIN baseline before VAL."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,signal,subprocess,sys,time
import numpy as np
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
if __name__=='__main__':install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as campaign
core=campaign.core;o=campaign.o;cold=campaign.cold;need=campaign.need;read=o.read;ref=o.ref;REPO=campaign.REPO
E=Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TA_FIXED_POOL_PREPARATION_20261201_001')
DESIGN={'path':str(E/'SOURCE_DESIGN.json'),'sha256':'b386c13bed4545bfea50a3c681917ce674a9ecacaef9df3b9accc93ff19cc584'}
RUN_ID='NATIVE_TA_FIXED_POOL_20261201_001'
FLAGS=('--calibration-plan-json','--calibration-plan-sha256')
METHOD=read(DESIGN)['method']
GLOBAL_FLAGS=campaign.GLOBAL_FLAGS
NEW_OWNERS={'gx1/models/native_frozen_logit_calibration_v1.py','tests/test_native_frozen_logit_calibration_v1.py',
 'gx1/audit/native_frozen_logit_calibration_experiment_v1.py','tests/test_native_frozen_logit_calibration_experiment_v1.py',
 'tests/test_native_structured_calibration_execution_guard_v1.py','gx1/models/native_frozen_task_probability_pool_v1.py','tests/test_native_frozen_task_probability_pool_v1.py'}
CHANGED_OWNERS={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh',
 'gx1/audit/native_future_state_accuracy_bias_metrics_v1.py','tests/test_native_future_state_accuracy_bias_metrics_v1.py'}


def source_qualification(binding):
    d=read(DESIGN);old=read(d['previous_source_qualification']);q=read(binding)
    need(binding['path']==str(E/'SOURCE_QUALIFICATION.json') and q.get('status')=='PASS_SOURCE_ONLY'
        and q.get('source_design')==DESIGN and q.get('previous_source_qualification')==d['previous_source_qualification'],'CALIBRATION_SOURCE_QUALIFICATION')
    need(set(q['source_owners'])==set(old['source_owners'])|NEW_OWNERS,'CALIBRATION_OWNER_SET')
    before=read(ref(E/'SOURCE_BEFORE_CAPTURE.json'))['before_source']
    before.update(read(ref(E/'METRICS_SOURCE_BEFORE_CAPTURE.json'))['owners'])
    need(set(before)==CHANGED_OWNERS,'CALIBRATION_EXACT_CHANGED_OWNERS')
    for n,h in old['source_owners'].items():
        if n in before:need(before[n]['sha256']==h and ref(before[n]['path'])==before[n],'CALIBRATION_AUTHENTIC_BEFORE:'+n)
        else:need(q['source_owners'][n]==h,'CALIBRATION_FROZEN_NUMERICAL_SOURCE:'+n)
    for n,h in q['source_owners'].items():
        f=REPO/n;need(not Path(n).is_absolute() and '..'not in Path(n).parts and f.resolve()==f and not f.is_symlink() and ref(f)['sha256']==h,'CALIBRATION_CURRENT_SOURCE:'+n)
    from gx1.contracts.gx1_capped_execution_v1 import native_ta_structured_calibration_source_bridge
    bridge=native_ta_structured_calibration_source_bridge({n:before[n]['sha256']for n in before if n not in {'gx1/audit/native_future_state_accuracy_bias_metrics_v1.py','tests/test_native_future_state_accuracy_bias_metrics_v1.py'}})
    need(q.get('operational_source_bridge')==bridge,'CALIBRATION_OPERATIONAL_SOURCE_BRIDGE')
    t=q.get('focused_tests',{});need(type(t.get('passed'))is int and t['passed']>0 and t.get('failed')==0 and t.get('exit_code')==0,'CALIBRATION_FOCUSED_TESTS')
    for b in t['receipts']:need(ref(b['path'])==b,'CALIBRATION_TEST_RECEIPT')
    return d,q


def input_metadata(d):
    inputs=d['inputs'];ts=read(inputs['TRAIN_score']);vs=read(inputs['VAL_score']);control=read(inputs['control_VAL_score'])
    need(ts['paired_archive']==inputs['TRAIN_logits'] and vs['paired_archive']==inputs['VAL_logits'],'CALIBRATION_AUTHENTIC_ARCHIVES')
    need(ts['metrics']['rows']==354550 and vs['metrics']['rows']==control['metrics']['rows']==34934
        and ts['checkpoint']==inputs['base_checkpoint_envelope'] and ts['checkpoint_state_unchanged']is True
        and ts['full10_before']==ts['full10_after'],'CALIBRATION_FROZEN_POPULATIONS')
    cp=read(inputs['base_checkpoint_envelope']);need(cp['execution_plan']==inputs['base_execution_plan'] and ts['full10_before']==cp['proof'],'CALIBRATION_BASE_CHECKPOINT')
    state=read({'path':cp['campaign_state'],'sha256':cp['campaign_state_sha256']}) if type(cp['campaign_state'])is str else read(cp['campaign_state'])
    need(state['completed_epochs']==2 and state['global_optimizer_updates']==7388 and state['phase']=='EPOCH_COMPLETE' and state['qualification_only']is False,'CALIBRATION_FIXED_CP2_ONLY')
    p=read(inputs['base_execution_plan']);need(p['output_root']==str(Path(inputs['VAL_score']['path']).parent),'CALIBRATION_VAL_PRODUCER')
    for prefix in ['TRAIN','base']:
        a=read(inputs[prefix+'_acceptance']);rr=read(a['result']);tt=read(a['terminal']);claim=read(a['claim']);core.future_cpu_parent_stopped(claim['process_identity'])
        need(a['status']=='PASS' and a['hardware']['accepted']is True and rr['error']is None and all(x is True for x in rr['bookends'].values())
            and rr['firewall_denied_attempts']==0 and rr['test_data_used']is False and tt['status']=='COMPLETE' and tt['exit_code']==0,'CALIBRATION_ACCEPTED_PRODUCER')
        required=[inputs['TRAIN_score'],inputs['TRAIN_logits']]if prefix=='TRAIN'else[inputs['VAL_score'],inputs['VAL_logits'],inputs['base_checkpoint_envelope']]
        b=cold.require_backup(inputs[prefix+'_physical_FINAL'],required,p['source_owners']if prefix=='base'else read(read(a['plan'])['source_qualification'])['source_owners'])
        need(b['label']=='FINAL','CALIBRATION_PHYSICAL_FINAL')
    need(vs['metrics']['issue_ns_sha256']==control['metrics']['issue_ns_sha256'],'CALIBRATION_SAME_FULL_VAL_ISSUES')
    for family in ['conditional_side_metrics','activity_metrics']:
        for tf in METHOD['TF_order']:
            a=vs['metrics'][family]['per_TF'][tf];b=control['metrics'][family]['per_TF'][tf]
            for k in ['known_count','true_positive_count','true_negative_count','selected_mask_sha256','issue_ns_sha256','unique_target_starts']:
                need(a[k]==b[k],'CALIBRATION_SAME_VAL_POPULATION:'+family+':'+tf+':'+k)
    old=read(inputs['old_TRAIN_score']);control=read(inputs['control_VAL_score']);oldcp=read(inputs['old_checkpoint_envelope'])
    need(old['checkpoint']==control['checkpoint']==inputs['old_checkpoint_envelope'] and old['paired_archive']==inputs['old_TRAIN_logits']
        and control['paired_archive']==inputs['old_VAL_logits'] and old['full10_before']==old['full10_after']==oldcp['proof'],'POOL_AUTHENTIC_ORIGINAL_PRODUCER')
    for new,previous in [(ts['metrics'],old['metrics']),(vs['metrics'],control['metrics'])]:
        need(new['rows']==previous['rows']and new['issue_ns_sha256']==previous['issue_ns_sha256'],'POOL_SAME_ISSUES')
        for family in ['conditional_side_metrics','activity_metrics']:
            for tf in METHOD['TF_order']:
                for k in ['known_count','true_positive_count','true_negative_count','selected_mask_sha256','issue_ns_sha256','unique_target_starts']:
                    need(new[family]['per_TF'][tf][k]==previous[family]['per_TF'][tf][k],'POOL_SAME_MASK_SUPPORT')
    for prefix,required in [('old_readout',[inputs[k]for k in ['old_TRAIN_score','old_TRAIN_logits','control_VAL_score','old_VAL_logits']]),
        ('frozen_calibration',[inputs[k]for k in ['frozen_calibration_model','frozen_calibration_TRAIN_score','frozen_calibration_VAL_score','frozen_calibration_result']])]:
        a=read(inputs[prefix+'_acceptance']);rr=read(a['result']);tt=read(a['terminal']);core.future_cpu_parent_stopped(read(a['claim'])['process_identity'])
        need(a['status']=='PASS'and rr['error']is None and all(x is True for x in rr['bookends'].values())and rr['firewall_denied_attempts']==0
            and rr['test_data_used']is False and tt['status']=='COMPLETE'and tt['exit_code']==0,'POOL_ACCEPTED_FROZEN_PARENT')
        bp=read(rr['plan']);b=cold.require_backup(inputs[prefix+'_physical_FINAL'],required,bp['source_owners']);need(b['label']=='FINAL','POOL_PHYSICAL_PARENT')
        if prefix=='frozen_calibration':need(rr['report']['model']==inputs['frozen_calibration_model']and a['result']==inputs['frozen_calibration_result'],'POOL_FROZEN_CALIBRATOR')
    return p


def limits():
    return {'calibration_fits':0,'neural_forwards':0,'model_constructions':0,'optimizer_constructions':0,'optimizer_steps':0,'backward_calls':0,
        'PT_checkpoint_loads':0,'TRAIN_rows':354550,'development_VAL_rows':34934,'TEST_rows':0,'GC_rows':0,'M1_rows':0,'input_logit_archives':4,'fitted_parameters':0}


def build_plan(runtime,source_qualification_ref):
    d,q=source_qualification(source_qualification_ref);base=input_metadata(d)
    from gx1.contracts.gx1_capped_execution_v1 import _native_ta_structured_calibration_execution
    inputs=dict(d['inputs']);helper=Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TA_BATCH_ORDER_PREPARATION_20261130_002/COMPARE_FIXED_ENDPOINT.py');inputs['comparison_owner']=ref(helper)
    for k,b in inputs.items():
        need(set(b)=={'path','sha256'} and Path(b['path']).is_absolute() and Path(b['path']).resolve()==Path(b['path']) and not Path(b['path']).is_symlink(),'CALIBRATION_INPUT_PATH:'+k)
        if k not in ['TRAIN_logits','VAL_logits','old_TRAIN_logits','old_VAL_logits']:read(b)if Path(b['path']).suffix=='.json'else need(ref(b['path'])==b,'CALIBRATION_COMPARISON_OWNER')
    return {'schema_version':'gx1_native_ta_structured_calibration_plan_v1','run_id':RUN_ID,'stage':RUN_ID.lower(),'role':'evaluation',
        'input_scope':'frozen_logits_no_fit_probability_pool_full_TRAIN_then_VAL','source_design':DESIGN,'method':METHOD,
        'source_qualification':source_qualification_ref,'source_owners':q['source_owners'],
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),'inputs':inputs,
        'metadata_input_roles':[k for k in inputs if k not in ['TRAIN_logits','VAL_logits','old_TRAIN_logits','old_VAL_logits']],
        'payload_stat':{k:{'size':Path(inputs[k]['path']).stat().st_size,'mtime_ns':Path(inputs[k]['path']).stat().st_mtime_ns}for k in ['TRAIN_logits','VAL_logits','old_TRAIN_logits','old_VAL_logits']},
        'metadata':{'runtime':runtime},'model_contract':{'base_checkpoint':d['inputs']['base_checkpoint_envelope'],'base_model_contract':base['model_contract'],
            'calibration_method':METHOD,'prediction_owner':'gx1.models.native_frozen_task_probability_pool_v1','old_checkpoint':d['inputs']['old_checkpoint_envelope'],'frozen_calibrator':d['inputs']['frozen_calibration_model'],'new_ONLINE_profile':True,'NN_frozen':True},
        'execution':_native_ta_structured_calibration_execution(),'limits':limits(),'output_root':str(Path('/home/andre2/GX1_RUNS')/RUN_ID),
        'archive_names':[],'remaining_invocations':1,'relaunch_allowed':False,'TEST_allowed':False}


def gate_plan(binding,admitted):
    return {'status':'ADMITTED_EXACT_CPU_CALIBRATION_ONCE'if admitted else'PREPARED_CLOSED', 'plan':binding,'source_design':DESIGN,
        'execution_authorized':admitted,'training_authorized':False,'calibration_fit_authorized':False,'evaluation_authorized':admitted,
        'optimizer_authorized':False,'main_fit_authorized':False,'development_VAL_authorized':admitted,
        'neural_training_authorized':False,'test_authorized':False,'spending_authorized':False,'remaining_invocations':1 if admitted else 0,'relaunch_allowed':False}


def require_policy_snapshot(snapshot,policy_ref):
    need(ref(snapshot)['sha256']==policy_ref['sha256'],'CALIBRATION_EXACT_POLICY_SNAPSHOT')


def inspect(*,plan_path,plan_sha256,admitted=False):
    path=Path(plan_path);binding={'path':str(path),'sha256':plan_sha256};p=read(binding);root=Path(p['output_root']);policy_ref=ref(o.POLICY);policy=read(policy_ref)
    need(Path.cwd()==REPO and path==REPO/'configs/research'/(RUN_ID+'.json') and path.resolve()==path and not path.is_symlink()
        and root==Path('/home/andre2/GX1_RUNS')/RUN_ID and not root.exists(),'CALIBRATION_CANONICAL_FRESH_PATHS')
    need(p==build_plan(p['metadata']['runtime'],p['source_qualification']),'CALIBRATION_CANONICAL_PLAN')
    need(subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='work/gx1-current','CALIBRATION_CANONICAL_BRANCH')
    need(all(policy[k]is False for k in GLOBAL_FLAGS),'POOL_ALL_TRAINING_FLAGS_CLOSED')
    need(policy['current_work']['active_stage']==policy['current_work']['current_research_id']==E.name.lower(),'CALIBRATION_ACTIVE_STAGE')
    for name,g in policy.items():
        if not(name.startswith('native_')and name!=p['stage']and type(g)is dict):continue
        need(all(k not in g or g[k]is False for k in ['execution_authorized','evaluation_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','calibration_fit_authorized','relaunch_allowed'])
            and ('remaining_invocations'not in g or type(g['remaining_invocations'])is int and g['remaining_invocations']==0),'CALIBRATION_OTHER_ROUTES_CLOSED')
        for lane in g.get('lane_gates',g.get('phase_gates',{})).values():
            need(lane.get('remaining_invocations')==0 and all(lane.get(k)is False for k in ['execution_authorized','training_authorized','relaunch_allowed']),'CALIBRATION_OTHER_LANES_CLOSED')
    g=policy[p['stage']];expected=gate_plan(binding,admitted)
    need(type(g.get('remaining_invocations'))is int and all((g.get(k)is v)if type(v)is bool else g.get(k)==v for k,v in expected.items()),'CALIBRATION_EXACT_ONE_USE_GATE')
    proof=read(g['actual_metadata_proof']);need(proof['status']=='PASS_ACTUAL_BUILDER_METADATA_ONLY' and proof['plan_sha256']==plan_sha256
        and all(type(v)is int and v==0 for v in proof['forbidden_attempt_counts'].values()) and len(proof['forbidden_attempt_counts'])==7,'CALIBRATION_METADATA_PROOF')
    snap=E/(RUN_ID+'_ADMITTED_POLICY.json')
    if admitted:
        require_policy_snapshot(snap,policy_ref)
        pre=read(g['preflight']);x=pre['preflight']
        need(pre['status']=='PASS_METADATA_ONLY' and pre['canonical_outer_exit0']is True and x['status']=='PREFLIGHT_NATIVE_TA_STRUCTURED_CALIBRATION_METADATA_ONLY'
            and x['plan']==binding and all(type(x[k])is int and x[k]==0 for k in ['models','optimizers','payloads_decoded','calibration_fits'])
            and x['CUDA_initialized']is x['CLAIM_created']is False and pre['hardware']['accepted']is True and pre['hardware']['stop_or_fatal']is False,'CALIBRATION_PREFLIGHT')
        for k in ['hardware_guard_log','stdio_log','launch_log']:need(ref(pre[k]['path'])==pre[k],'CALIBRATION_PREFLIGHT_LOG')
        required=[binding,DESIGN,p['source_qualification'],g['actual_metadata_proof'],g['preflight']]+[p['inputs'][k]for k in p['metadata_input_roles']]
        b=cold.require_backup(g['source_backup'],required,p['source_owners']);need(b['run_id']==RUN_ID and b['label']=='SOURCE','CALIBRATION_PHYSICAL_SOURCE')
    else:need(not snap.exists(),'CALIBRATION_NO_PREMATURE_SNAPSHOT')
    for k,st in p['payload_stat'].items():
        f=Path(p['inputs'][k]['path']);v=f.stat();need({'size':v.st_size,'mtime_ns':v.st_mtime_ns}==st,'CALIBRATION_PAYLOAD_STAT')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(p['metadata']['runtime'],live)
    return {'preflight':not admitted,'role':'evaluation','plan':binding,'output_root':str(root),'plan_value':p,'live_runtime':live,'policy':policy_ref}


def population(archive,*,rows,train):
    keys={'issue_ns','side_logits','activity_logits','side_up','activity','side_mask','activity_mask','source_rows','target_start_ns'}
    with np.load(archive['path'],allow_pickle=False)as z:
        need(set(z.files)==keys,'CALIBRATION_EXACT_PAIRED_ARRAYS');a={k:z[k].copy()for k in keys}
    need(a['issue_ns'].dtype==np.int64 and a['issue_ns'].shape==(rows,)and np.all(np.diff(a['issue_ns'])>0),'CALIBRATION_ISSUE_CLOCK')
    dates=a['issue_ns'].astype('datetime64[ns]');start=np.datetime64('2021-01-01'if train else'2026-01-01');end=np.datetime64('2026-01-01'if train else'2026-07-01')
    need(bool(np.all((dates>=start)&(dates<end))),'CALIBRATION_EXACT_DATE_SCOPE')
    if train:need(set((dates.astype('datetime64[Y]').astype(int)+1970).tolist())=={2021,2022,2023,2024,2025},'CALIBRATION_ALL_TRAIN_YEARS')
    for k in ['side_logits','activity_logits']:need(a[k].dtype==np.float32 and a[k].shape==(rows,5)and np.isfinite(a[k]).all(),'CALIBRATION_FROZEN_LOGITS')
    for k in ['side_up','activity','side_mask','activity_mask']:need(a[k].dtype==np.bool_ and a[k].shape==(rows,5),'CALIBRATION_OWN_MASKS')
    need(not np.any(a['side_mask']&~(a['activity_mask']&a['activity'])),'CALIBRATION_UNKNOWN_NEVER_FLAT')
    need(a['target_start_ns'].dtype==np.int64 and a['target_start_ns'].shape==(rows,5),'CALIBRATION_TARGET_CLOCK')
    return a


def array_digests(a):
    return {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()for k,v in a.items()}


def metrics_for(a,logits,prior):
    from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import summarize
    return summarize(logits=logits,truth={k:a[k]for k in ['side_up','activity']},masks={'side':a['side_mask'],'activity':a['activity_mask']},
        issue_ns=a['issue_ns'],prior=prior,target_start_ns=a['target_start_ns'])


def require_identity_metrics(actual,original):
    x=dict(actual);x['probability_score_precision']=original['probability_score_precision']
    need(x==original,'CALIBRATION_IDENTITY_METRICS_AUTHENTIC')


def evaluate(plan,root,allowed):
    from gx1.models import native_frozen_task_probability_pool_v1 as model
    from gx1.models import native_frozen_logit_calibration_v1 as parent
    counts=dict.fromkeys(limits(),0);inputs=plan['inputs'];cp=inputs['base_checkpoint_envelope'];oldcp=inputs['old_checkpoint_envelope'];calref=inputs['frozen_calibration_model'];prior=read(inputs['frozen_TRAIN_prior'])
    publish=lambda name,value:o.development_publish(root,name,value)
    profile=model.make_model(candidate_nn_checkpoint=cp,control_nn_checkpoint=oldcp,frozen_calibrator=read(calref),frozen_calibrator_ref=calref)
    modelref=publish('INITIAL_MODEL.json',profile)
    seal=publish('FROZEN_PROFILE_SEALED.json',{'model':modelref,'model_contract':plan['model_contract'],'fixed_probability_weights':[0.5,0.5],
        'new_fits':0,'trainable_parameters':0,'payloads_decoded':0,'new_composite_INITIAL':True,'NN_factory_INITIAL':False})
    def predict(a,b,loaded):
        return model.apply(loaded,candidate_logits={k:a[k]for k in ['side_logits','activity_logits']},control_logits={k:b[k]for k in ['side_logits','activity_logits']},
            candidate_nn_checkpoint=cp,control_nn_checkpoint=oldcp,frozen_calibrator_ref=calref)
    scores={};reproduction={};bounds={}
    for label,train,rows,newkey,oldkey,newscore,oldscore in [
        ('TRAIN',True,354550,'TRAIN_logits','old_TRAIN_logits','frozen_calibration_TRAIN_score','old_TRAIN_score'),
        ('VAL',False,34934,'VAL_logits','old_VAL_logits','frozen_calibration_VAL_score','control_VAL_score')]:
        need(ref(modelref['path'])==modelref and read(seal)['model']==modelref,'POOL_IMMUTABLE_PROFILE_BEFORE_POPULATION')
        allowed.update(str(Path(inputs[k]['path']).resolve())for k in [newkey,oldkey])
        a=population(inputs[newkey],rows=rows,train=train);b=population(inputs[oldkey],rows=rows,train=train);counts['input_logit_archives']+=2
        for k in ['issue_ns','side_up','activity','side_mask','activity_mask','target_start_ns']:need(np.array_equal(a[k],b[k]),'POOL_SAME_ROW_OWN_MASKS_TRUTH')
        before=[array_digests(a),array_digests(b)];z=predict(a,b,read(modelref));candidate=parent.apply(read(calref),{k:a[k]for k in ['side_logits','activity_logits']},frozen_nn_checkpoint=cp)
        need(np.array_equal(z['side_logits'],candidate['side_logits']),'POOL_FROZEN_SIDE_BITIDENTITY')
        summary=metrics_for(a,z,prior);newmetrics=read(inputs[newscore])['metrics'];oldmetrics=read(inputs[oldscore])['metrics']
        need(summary['conditional_side_metrics']==newmetrics['conditional_side_metrics'],'POOL_SIDE_METRICS_UNCHANGED')
        for year in summary['per_UTC_year']:need(summary['per_UTC_year'][year]['conditional_side_metrics']==newmetrics['per_UTC_year'][year]['conditional_side_metrics'],'POOL_YEAR_SIDE_UNCHANGED')
        bounds[label]={}
        for tf in METHOD['TF_order']:
            upper=(newmetrics['activity_metrics']['per_TF'][tf]['Brier_mean']+oldmetrics['activity_metrics']['per_TF'][tf]['Brier_mean'])/2
            measured=summary['activity_metrics']['per_TF'][tf]['Brier_mean'];need(measured<=upper+1e-12,'POOL_SQUARED_LOSS_CONVEXITY')
            bounds[label][tf]={'Brier':measured,'mean_parent_Brier_upper_bound':upper}
        scores[label]=publish('INITIAL_TRAIN_SCORE.json'if train else'FITTED_VAL_SCORE.json',{'model':modelref,'metrics':summary,'candidate_archive':inputs[newkey],
            'control_archive':inputs[oldkey],'frozen_profile_seal':seal,'new_fits':0,'whole_TRAIN_baseline_before_VAL':True,'TEST_rows':0})
        out={k:np.empty_like(v)for k,v in z.items()};loaded=read(modelref)
        for first in range(0,rows,256):
            part=predict({k:v[first:first+256]for k,v in a.items()},{k:v[first:first+256]for k,v in b.items()},loaded)
            for k in out:out[k][first:first+256]=part[k]
        need(all(np.array_equal(out[k],z[k])for k in out),'POOL_RELOADED_CHUNK_BITIDENTITY')
        need([array_digests(a),array_digests(b)]==before,'POOL_INPUTS_UNCHANGED')
        reproduction[label]={'prediction_sha256':array_digests(out),'artifact_reloaded':True,'chunk_rows':256,'bitidentical_to_full_apply':True}
        counts['TRAIN_rows'if train else'development_VAL_rows']=rows
    helper=inputs['comparison_owner'];need(ref(helper['path'])==helper,'POOL_FROZEN_COMPARISON_OWNER')
    spec=importlib.util.spec_from_file_location('gx1_frozen_original_comparison',helper['path']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    comparison=module.compare(read(inputs['strict_comparison_spec']),read(scores['VAL'])['metrics'])
    comparison.update(candidate_model=modelref,candidate_VAL_score=scores['VAL'],frozen_profile_seal=seal,method=METHOD,success_criteria_changed=False,
        old_strict_FAIL_preserved=inputs['old_strict_FAIL'],pre_pool_comparison=ref(Path(calref['path']).parent/'FIXED_COMPARISON.json'))
    comparisonref=publish('FIXED_COMPARISON.json',comparison)
    repro=publish('PREDICTION_REPRODUCTION.json',{'model':modelref,'populations':reproduction,'convex_Brier_bounds':bounds,'NN_state_or_checkpoint_writes':0,'new_fits':0})
    need(counts==limits()and ref(modelref['path'])==modelref,'POOL_EXACT_ZERO_FIT_COUNTS')
    return {'status':'COMPLETE_FIXED_PROBABILITY_POOL_FULL_POPULATIONS','model':modelref,'coefficient_seal':seal,'TRAIN_score':scores['TRAIN'],'VAL_score':scores['VAL'],
        'comparison':comparisonref,'prediction_reproduction':repro,'counts':counts,'all_comparison_requirements_pass':comparison['all_comparison_requirements_pass'],'TEST_used':False}


def run(plan_path,plan_sha256):
    from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_structured_calibration_execution
    from contextlib import ExitStack
    from unittest.mock import patch
    from gx1.models import native_frozen_logit_calibration_v1 as frozen_parent
    import torch
    execution=require_native_ta_structured_calibration_execution(plan_sha256=plan_sha256)
    observed=inspect(plan_path=plan_path,plan_sha256=plan_sha256,admitted=True);p=observed['plan_value'];binding=observed['plan'];live=observed['live_runtime'];policy=observed['policy'];root=Path(p['output_root']);root.mkdir(exist_ok=False)
    claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'policy_at_claim':policy,'execution':execution,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False})
    began=time.monotonic();report=error=None;handlers={s:signal.getsignal(s)for s in [signal.SIGALRM,signal.SIGTERM,signal.SIGINT]};forbidden_attempts={}
    def stop(sig,*_):raise InterruptedError('STRUCTURED_CALIBRATION_SIGNAL_'+str(sig))
    for s in handlers:signal.signal(s,stop)
    signal.setitimer(signal.ITIMER_REAL,p['execution']['internal_seconds'])
    try:
        for b in p['inputs'].values():need(ref(b['path'])==b,'CALIBRATION_BEFORE_INPUT_SHA')
        allowed={str(Path(p['inputs'][k]['path']).resolve())for k in ['TRAIN_logits','old_TRAIN_logits']}
        sys.addaudithook(lambda event,args:o.development_io_audit(allowed,event,args))
        def forbid(name):
            def f(*args,**kwargs):forbidden_attempts[name]=forbidden_attempts.get(name,0)+1;raise RuntimeError('CALIBRATION_FORBIDDEN_'+name)
            return f
        with ExitStack()as stack:
            for owner,name in [(frozen_parent,'fit_model'),(torch.cuda,'init'),(torch.cuda,'_lazy_init'),(torch.nn.Module,'__init__'),(torch.optim.Optimizer,'__init__'),(torch,'load'),(torch.Tensor,'backward'),(torch.autograd,'grad'),(torch.autograd,'backward')]:stack.enter_context(patch.object(owner,name,forbid(name)))
            report=evaluate(p,root,allowed)
        need(not forbidden_attempts,'CALIBRATION_ZERO_FORBIDDEN_NN_ATTEMPTS')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);checks,observations=campaign.bookends(p,binding,policy,live);denied=install_native_m5_direction_io_firewall()['denied_attempts']
        error=error or(None if all(checks.values())and denied==0 else'CALIBRATION_BOOKEND_OR_FIREWALL_FAILED')
        result=o.development_publish(root,'RESULT.json',{'status':'COMPLETE_NATIVE_TA_FIXED_PROBABILITY_POOL'if error is None else'FAILED_CONSUMED','plan':binding,'claim':claim,'report':report,
            'error':error,'bookends':checks,'bookend_errors':observations,'elapsed_seconds':time.monotonic()-began,'test_data_used':False,'firewall_denied_attempts':denied,'forbidden_NN_attempts':forbidden_attempts})
        terminal=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,
            'plan':binding,'claim':claim,'result':result,'remaining_invocations':0,'relaunch_allowed':False})
        for s,h in handlers.items():signal.signal(s,h)
    if error:raise RuntimeError(error)
    return {'result':result,'terminal':terminal}


def main():
    a=argparse.ArgumentParser();a.add_argument(FLAGS[0],required=True);a.add_argument(FLAGS[1],required=True);a.add_argument('--preflight',action='store_true');v=a.parse_args()
    path=getattr(v,FLAGS[0][2:].replace('-','_'));digest=getattr(v,FLAGS[1][2:].replace('-','_'))
    if v.preflight:
        from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_structured_calibration_execution
        require_native_ta_structured_calibration_execution(plan_sha256=digest)
        print(json.dumps({'status':'PREFLIGHT_NATIVE_TA_STRUCTURED_CALIBRATION_METADATA_ONLY','plan':{'path':path,'sha256':digest},'models':0,'optimizers':0,'payloads_decoded':0,'calibration_fits':0,'CUDA_initialized':False,'CLAIM_created':False}));return
    print(json.dumps(run(path,digest)))


if __name__=='__main__':main()
