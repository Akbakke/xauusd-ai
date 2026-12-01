"""Two one-use frozen-pool qualifications; no training, fitting or promotion."""
from pathlib import Path
import argparse,ast,hashlib,json,signal,subprocess,sys,time
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
if __name__=='__main__':install_native_m5_direction_io_firewall()
from gx1.audit import native_frozen_logit_calibration_experiment_v1 as old
from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
campaign=old.campaign;core=old.core;o=old.o;cold=old.cold
need=old.need;read=o.read;ref=o.ref;REPO=old.REPO
RUNS=Path('/home/andre2/GX1_RUNS')
E=RUNS/'GX1_FOUR_IMPROVEMENTS_PREPARATION_20261201_002'
DESIGN={'path':str(E/'SOURCE_DESIGN.json'),'sha256':'0b917cea44a8b82dcf5bb7c8b7691af468e1fff4d02a0a94062de316d4ca1052'}
KINDS={'cpu_review':'NATIVE_TA_F64_PROFILE_REVIEW_20261201_001','native_parity':'NATIVE_TA_TWO_NN_PARITY_20261201_002'}
GLOBAL_FLAGS=campaign.GLOBAL_FLAGS
FLAGS=('--pool-qualification-plan-json','--pool-qualification-plan-sha256')
SOURCE_SCHEMA='gx1_native_frozen_pool_source_qualification_v1'
ZERO_TRAPS={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions','calibration_fits'}
NEW_OWNERS={'gx1/audit/native_frozen_pool_qualification_v1.py','tests/test_native_frozen_pool_qualification_v1.py',
 'gx1/audit/native_frozen_pool_runtime_v1.py','tests/test_native_frozen_pool_runtime_v1.py',
 'gx1/audit/native_frozen_pool_reporting_v1.py','tests/test_native_frozen_pool_reporting_v1.py',
 'tests/test_native_campaign_atomic_publication_v1.py','tests/test_native_frozen_pool_qualification_execution_guard_v1.py'}
GUARDS={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh'}
METRICS={'gx1/audit/native_future_state_accuracy_bias_metrics_v1.py','tests/test_native_future_state_accuracy_bias_metrics_v1.py'}


def execution(kind):
    need(type(kind)is str and kind in KINDS,'POOL_QUAL_KIND')
    from gx1.contracts.gx1_capped_execution_v1 import _native_frozen_pool_qualification_execution
    return _native_frozen_pool_qualification_execution(kind)


def limits(kind):
    need(type(kind)is str and kind in KINDS,'POOL_QUAL_KIND')
    result=dict.fromkeys(('optimizer_steps','backward_calls','checkpoint_writes','calibration_fits','normalization_fits','prior_fits','TEST_rows','GC_rows','M1_rows'),0)
    result.update(target_archive_loads=2,truth_fields_decoded=28,logit_archive_loads=4,TRAIN_context_rows=354550,development_VAL_context_rows=34934)
    keys=('model_constructions','optimizer_constructions','checkpoint_loads','model_restores','neural_forwards','backbone_forwards','readout_forwards','feature_cache_payload_loads','feature_packet_gathers','TRAIN_forward_rows','development_VAL_forward_rows')
    result.update(zip(keys,(0,)*len(keys)if kind=='cpu_review'else(2,2,2,2,20,20,20,1,10,1004,760)))
    result.update(review_calls=2 if kind=='cpu_review'else 0,OOF_count_calls=int(kind=='cpu_review'))
    return result


def operational_source_bridge():
    from gx1.contracts.gx1_capped_execution_v1 import native_frozen_pool_qualification_source_bridge
    before=read(DESIGN)['before_source'];need(set(before)==GUARDS|METRICS|{'scripts/gx1_native_ta_campaign_ops.py'},'POOL_QUAL_CHANGED_OWNERS')
    proof={'guards':native_frozen_pool_qualification_source_bridge({n:before[n]['sha256']for n in GUARDS}),'metrics':{}}
    for n in METRICS:
        b=before[n];need(ref(b['path'])==b,'POOL_QUAL_METRICS_BEFORE')
        raw=(REPO/n).read_bytes();need(raw.startswith(Path(b['path']).read_bytes()),'POOL_QUAL_METRICS_OLD_PREFIX')
        proof['metrics'][n]={'before_sha256':b['sha256'],'after_sha256':hashlib.sha256(raw).hexdigest(),'old_bytes_prefix_exact':True}
    n='scripts/gx1_native_ta_campaign_ops.py';b=before[n];need(ref(b['path'])==b,'POOL_QUAL_ATOMIC_BEFORE')
    a=ast.parse(Path(b['path']).read_bytes());z=ast.parse((REPO/n).read_bytes())
    def split(tree):
        chosen=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))and x.name=='put']
        need(len(chosen)==1,'POOL_QUAL_ONE_ATOMIC_PUT')
        return chosen[0],ast.dump(ast.Module(body=[x for x in tree.body if x is not chosen[0]],type_ignores=[]),include_attributes=False)
    ap,ar=split(a);zp,zr=split(z)
    need(ar==zr and ast.dump(ap)!=ast.dump(zp)
        and any(isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute)and x.func.attr=='development_publish'for x in ast.walk(zp)),'POOL_QUAL_ONLY_ATOMIC_PUT_CHANGED')
    proof['atomic_put']={'before_sha256':b['sha256'],'after_sha256':ref(REPO/n)['sha256'],
        'only_put_AST_changed':True,'put_AST_sha256':hashlib.sha256(ast.dump(zp,include_attributes=False).encode()).hexdigest()}
    return proof


def source_qualification(binding):
    d=read(DESIGN);prior=read(d['previous_source_qualification']);q=read(binding)
    need(binding['path']==str(E/'SOURCE_QUALIFICATION.json')and q.get('schema_version')==SOURCE_SCHEMA
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN
        and q.get('previous_source_qualification')==d['previous_source_qualification'],'POOL_QUAL_SOURCE_QUALIFICATION')
    need(len(prior['source_owners'])==182 and set(q['source_owners'])==set(prior['source_owners'])|NEW_OWNERS,'POOL_QUAL_EXACT_190_OWNERS')
    for n,h in prior['source_owners'].items():
        if n in d['before_source']:need(d['before_source'][n]['sha256']==h and ref(d['before_source'][n]['path'])==d['before_source'][n],'POOL_QUAL_AUTHENTIC_BEFORE')
        else:need(q['source_owners'][n]==h,'POOL_QUAL_UNCHANGED_SOURCE:'+n)
    for n,h in q['source_owners'].items():
        f=REPO/n;need(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts and f.resolve()==f and not f.is_symlink()and f.is_file()and ref(f)['sha256']==h,'POOL_QUAL_CURRENT_SOURCE:'+n)
    need(q.get('operational_source_bridge')==operational_source_bridge(),'POOL_QUAL_EXACT_SOURCE_BRIDGE')
    t=q.get('focused_tests',{});need(type(t.get('passed'))is int and t['passed']>0 and t.get('failed')==0 and t.get('exit_code')==0 and t.get('receipts'),'POOL_QUAL_FOCUSED_TESTS')
    for b in t['receipts']:need(ref(b['path'])==b,'POOL_QUAL_TEST_RECEIPT')
    return d,q


def _producer(binding,source_plan,policy):
    e=read(binding);p=read(source_plan)
    checked=engine.require_campaign_checkpoint_envelope(binding,initial_score=p['initial_score'],trajectory=p['metadata']['trajectory'],original_binding=e['original_plan'])
    need(e['execution_plan']==source_plan and checked['state']['qualification_only']is False
        and checked['state']['completed_epochs']==2 and checked['state']['global_optimizer_updates']==7388,'POOL_QUAL_FROZEN_PRODUCER')
    root=Path(p['output_root']);need(root==Path(checked['checkpoint']['path']).parent and root.parent==RUNS,'POOL_QUAL_PRODUCER_ROOT')
    refs={'envelope':binding,'producer_plan':source_plan,'original_plan':e['original_plan'],'generic_receipt':e['generic_receipt'],'campaign_state':e['campaign_state'],'checkpoint':checked['checkpoint']}
    refs.update({k:ref(root/(k.upper()+'.json'))for k in('claim','result','terminal')})
    a=read(refs['claim']);r=read(refs['result']);t=read(refs['terminal']);g=policy[p['stage']]
    core.future_cpu_parent_stopped(a['process_identity'])
    need(a['plan']==r['plan']==t['plan']==source_plan and r['claim']==t['claim']==refs['claim']and t['result']==refs['result']
        and r['error']is None and r['test_data_used']is False and r['firewall_denied_attempts']==0
        and set(r['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(x is True for x in r['bookends'].values())
        and t['status']=='COMPLETE'and type(t['exit_code'])is int and t['exit_code']==0
        and t['remaining_invocations']==0 and t['relaunch_allowed']is False,'POOL_QUAL_PRODUCER_TERMINAL')
    need(g['status']=='CLOSED_CONSUMED_COMPLETE'and g['plan']==source_plan and g['remaining_invocations']==0
        and all(g.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed')),'POOL_QUAL_PRODUCER_CLOSED')
    refs.update(acceptance=g['acceptance'],physical_FINAL=g['final_backup']);accepted=read(refs['acceptance'])
    need(accepted['status']=='PASS'and accepted['plan']==source_plan and accepted['result']==refs['result']
        and accepted['claim']==refs['claim']and accepted['terminal']==refs['terminal']
        and accepted['hardware']['accepted']is True and accepted['hardware']['stop_or_fatal']is False,'POOL_QUAL_ACCEPTED_PRODUCER')
    original=read(e['original_plan']);og=policy[original['stage']]
    need(og['plan']==e['original_plan']and og['status'].startswith('CLOSED_CONSUMED_')
        and type(og['remaining_invocations'])is int and og['remaining_invocations']==0
        and all(og.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed')),'POOL_QUAL_ORIGINAL_PRODUCER_CLOSED')
    refs['original_physical_FINAL']=og['final_backup']
    original_backup=cold.require_backup(refs['original_physical_FINAL'],[e['original_plan']],original['source_owners'])
    need(original_backup['label']=='FINAL'and original_backup['run_id']==original['run_id'],'POOL_QUAL_ORIGINAL_FINAL')
    backup=cold.require_backup(refs['physical_FINAL'],[v for k,v in refs.items()if k not in('physical_FINAL','original_plan','original_physical_FINAL')],p['source_owners'])
    need(backup['label']=='FINAL'and backup['run_id']==p['run_id'],'POOL_QUAL_PRODUCER_FINAL')
    return refs,p


def input_metadata(d):
    base=old.input_metadata(d);inputs=d['inputs'];policy=read(ref(o.POLICY));producers={};plans={}
    for name,key in [('control','old_checkpoint_envelope'),('candidate','base_checkpoint_envelope')]:
        producers[name],plans[name]=_producer(inputs[key],inputs[name+'_source_plan'],policy)
    for p in plans.values():
        need(p['model_contract']==base['model_contract']and p['recipe']==base['recipe']
            and p['physical_metadata']['architecture']==base['physical_metadata']['architecture']
            and p['physical_metadata']['input_binding']==base['physical_metadata']['input_binding']
            and p['metadata']['target_contract']==p['physical_metadata']['target_contract']==d['target_contract'],'POOL_QUAL_SAME_MODEL_GEOMETRY')
        for k in('source_snapshot','normalization','prior','dataset','input_binding_ref','native_manifest'):
            need(p['physical_metadata'][k]==inputs[k],'POOL_QUAL_SAME_PHYSICAL_INPUT:'+k)
        for k in('feature_archive','target_arrays','validation_manifest'):need(p['inputs'][k]==inputs[k],'POOL_QUAL_SAME_PAYLOAD:'+k)
    profile=read(inputs['profile_model']);r=read(inputs['profile_result']);a=read(inputs['profile_acceptance']);pp=read(inputs['profile_plan']);t=read(a['terminal']);claim=read(a['claim'])
    core.future_cpu_parent_stopped(claim['process_identity'])
    need(a['status']=='PASS'and a['result']==inputs['profile_result']and a['plan']==r['plan']==t['plan']==inputs['profile_plan']
        and r['claim']==t['claim']==a['claim']and t['result']==inputs['profile_result']and r['error']is None
        and r['test_data_used']is False and r['firewall_denied_attempts']==0 and all(x is True for x in r['bookends'].values())
        and t['status']=='COMPLETE'and type(t['exit_code'])is int and t['exit_code']==0
        and a['hardware']['accepted']is True and a['hardware']['stop_or_fatal']is False
        and r['report']['model']==inputs['profile_model'],'POOL_QUAL_PROFILE_TERMINAL')
    need(profile['provenance']=={'candidate_nn_checkpoint':inputs['base_checkpoint_envelope'],'control_nn_checkpoint':inputs['old_checkpoint_envelope'],'frozen_calibrator_ref':inputs['frozen_calibration_model']}
        and profile['frozen_calibrator']==read(inputs['frozen_calibration_model']),'POOL_QUAL_EXACT_FROZEN_PROFILE')
    g=policy[pp['stage']];need(g['status']=='CLOSED_CONSUMED_COMPLETE'and g['plan']==inputs['profile_plan']and g['acceptance']==inputs['profile_acceptance']and g['final_backup']==inputs['profile_physical_FINAL']and g['remaining_invocations']==0,'POOL_QUAL_PROFILE_CLOSED')
    backup=cold.require_backup(inputs['profile_physical_FINAL'],[inputs[k]for k in('profile_model','profile_TRAIN_score','profile_VAL_score','profile_result','profile_acceptance')],pp['source_owners'])
    need(backup['label']=='FINAL'and backup['run_id']==pp['run_id'],'POOL_QUAL_PROFILE_FINAL')
    return base,producers


def build_plan(runtime,source_qualification_ref,kind):
    need(type(kind)is str and kind in KINDS,'POOL_QUAL_KIND');d,q=source_qualification(source_qualification_ref)
    need(d['kinds']==KINDS,'POOL_QUAL_EXACT_KINDS');base,producers=input_metadata(d);inputs=dict(d['inputs'])
    for name,values in producers.items():
        for key,b in values.items():inputs[name+'_'+key]=b
    payload={};metadata=[]
    for k,b in inputs.items():
        need(type(b)is dict and set(b)=={'path','sha256'},'POOL_QUAL_TYPED_INPUT')
        f=Path(b['path']);need(f.is_absolute()and f.resolve()==f and not f.is_symlink()and f.is_file(),'POOL_QUAL_CANONICAL_INPUT')
        if f.suffix in('.npz','.pt'):
            st=f.stat();payload[k]={'size':st.st_size,'mtime_ns':st.st_mtime_ns}
        else:
            need(ref(f)==b,'POOL_QUAL_METADATA_SHA');metadata.append(k)
            if f.suffix=='.json':read(b)
    name=KINDS[kind]
    return {'schema_version':'gx1_native_frozen_pool_qualification_plan_v1','kind':kind,'run_id':name,'stage':name.lower(),'role':'evaluation',
        'source_design':DESIGN,'source_qualification':source_qualification_ref,'source_owners':q['source_owners'],
        'source_commit':runtime['source_commit'],'metadata':{'runtime':runtime},'inputs':inputs,'metadata_input_roles':metadata,
        'payload_stat':payload,'producers':producers,'model_contract':base['model_contract'],'target_contract':d['target_contract'],
        'recipe':base['recipe'],'architecture':base['physical_metadata']['architecture'],
        'normalization':inputs['normalization'],'prior':inputs['prior'],'input_binding_ref':inputs['input_binding_ref'],
        'execution':execution(kind),'limits':limits(kind),'output_root':str(RUNS/name),
        'native_forward_protocols':d['native_forward_protocols'],'native_packets':d['native_packets'],'B1':d['B1'],'archive_names':[],'training_authorized':False,'calibration_fit_authorized':False,'relaunch_allowed':False}


def gate_plan(binding,kind,admitted=False):
    need(type(admitted)is bool and type(kind)is str and kind in KINDS,'POOL_QUAL_TYPED_GATE')
    return {'status':'ADMITTED_EXACT_FROZEN_POOL_QUALIFICATION'if admitted else'PREPARED_CLOSED','kind':kind,'plan':binding,'source_design':DESIGN,
        'execution_authorized':admitted,'evaluation_authorized':admitted,'training_authorized':False,'optimizer_authorized':False,'main_fit_authorized':False,
        'development_VAL_authorized':admitted,'calibration_fit_authorized':False,'test_authorized':False,'spending_authorized':False,
        'remaining_invocations':int(admitted),'relaunch_allowed':False}


def inspect(*,plan_path,plan_sha256,admitted=False):
    need(type(admitted)is bool,'POOL_QUAL_TYPED_ADMISSION');path=Path(plan_path);b={'path':str(path),'sha256':plan_sha256};p=read(b);kind=p['kind'];name=KINDS[kind];root=Path(p['output_root'])
    need(Path.cwd()==REPO and path==REPO/'configs/research'/(name+'.json')and path.resolve()==path and not path.is_symlink()
        and root==RUNS/name and not root.exists()and not root.is_symlink(),'POOL_QUAL_FRESH_CANONICAL_PATHS')
    need(p==build_plan(p['metadata']['runtime'],p['source_qualification'],kind),'POOL_QUAL_CANONICAL_PLAN')
    need(subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='work/gx1-current'
        and subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==p['source_commit'],'POOL_QUAL_BRANCH_HEAD')
    policy_ref=ref(o.POLICY);policy=read(policy_ref);work=policy['current_work']
    need(all(policy[k]is False for k in GLOBAL_FLAGS)and work['active_stage']==work['current_research_id']==E.name.lower(),'POOL_QUAL_FLAGS_SELECTION')
    for n,g in policy.items():
        if not(n.startswith('native_')and n!=p['stage']and type(g)is dict):continue
        need(all(k not in g or g[k]is False for k in('execution_authorized','evaluation_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','calibration_fit_authorized','relaunch_allowed'))
            and('remaining_invocations'not in g or type(g['remaining_invocations'])is int and g['remaining_invocations']==0),'POOL_QUAL_OTHER_ROUTES_CLOSED')
        for lane in g.get('lane_gates',g.get('phase_gates',{})).values():need(type(lane)is dict and lane.get('remaining_invocations')==0 and all(lane.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed')),'POOL_QUAL_OTHER_LANES_CLOSED')
    g=policy[p['stage']];expected=gate_plan(b,kind,admitted)
    need(type(g.get('remaining_invocations'))is int and all((g.get(k)is v)if type(v)is bool else g.get(k)==v for k,v in expected.items()),'POOL_QUAL_EXACT_GATE')
    proofref=g['actual_metadata_proof'];need(proofref['path']==str(E/('ACTUAL_METADATA_PROOF_'+kind+'.json')),'POOL_QUAL_METADATA_PROOF_PATH');proof=read(proofref)
    z=proof['forbidden_attempt_counts']
    need(proof['status']=='PASS_ACTUAL_BUILDER_METADATA_ONLY'and proof['kind']==kind and proof['plan_sha256']==plan_sha256
        and set(z)==ZERO_TRAPS and all(type(v)is int and v==0 for v in z.values())
        and all(proof[k]is False for k in('plan_published','ROOT_created','CLAIM_created')),'POOL_QUAL_ACTUAL_METADATA_PROOF')
    snap=E/(name+'_ADMITTED_POLICY.json')
    if admitted:
        need(ref(snap)['sha256']==policy_ref['sha256'],'POOL_QUAL_SNAPSHOT_CONTENTS')
        pre=read(g['preflight']);x=pre['preflight'];need(pre['status']=='PASS_METADATA_ONLY'and pre['canonical_outer_exit0']is True
            and x['status']=='PREFLIGHT_NATIVE_FROZEN_POOL_QUALIFICATION_METADATA_ONLY'and x['kind']==kind and x['plan']==b
            and all(type(x[k])is int and x[k]==0 for k in('models','optimizers','payloads_decoded','calibration_fits'))
            and x['CUDA_initialized']is x['CLAIM_created']is False and pre['hardware']['accepted']is True
            and pre['hardware']['stop_or_fatal']is False and pre['hardware']['child_exit_code']==0,'POOL_QUAL_PREFLIGHT')
        for k in('hardware_guard_log','stdio_log','launch_log'):need(ref(pre[k]['path'])==pre[k],'POOL_QUAL_PREFLIGHT_LOG')
        required=[b,DESIGN,p['source_qualification'],proofref,g['preflight']]+[p['inputs'][k]for k in p['metadata_input_roles']]
        backup=cold.require_backup(g['source_backup'],required,p['source_owners']);need(backup['label']=='SOURCE'and backup['run_id']==name,'POOL_QUAL_SOURCE_BACKUP')
    else:need(not snap.exists(),'POOL_QUAL_NO_PREMATURE_SNAPSHOT')
    for k in p['metadata_input_roles']:need(ref(p['inputs'][k]['path'])==p['inputs'][k],'POOL_QUAL_CURRENT_METADATA')
    for k,v in p['payload_stat'].items():
        f=Path(p['inputs'][k]['path']);st=f.stat();need(f.resolve()==f and not f.is_symlink()and {'size':st.st_size,'mtime_ns':st.st_mtime_ns}==v,'POOL_QUAL_PAYLOAD_STAT')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(p['metadata']['runtime'],live)
    return {'plan':b,'plan_value':p,'output_root':str(root),'policy':policy_ref,'live_runtime':live,'preflight':not admitted,'role':'evaluation'}


def run(plan_path,plan_sha256):
    from gx1.contracts.gx1_capped_execution_v1 import require_native_frozen_pool_qualification_execution
    from contextlib import ExitStack
    from unittest.mock import patch
    import torch,numpy as np
    from gx1.models import native_frozen_logit_calibration_v1 as calibration
    from gx1.contracts import market_state_native_m5_feature_inputs_v1 as features
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    execution_proof=require_native_frozen_pool_qualification_execution(plan_sha256=plan_sha256)
    seen=inspect(plan_path=plan_path,plan_sha256=plan_sha256,admitted=True);p=seen['plan_value'];b=seen['plan'];root=Path(seen['output_root']);root.mkdir(exist_ok=False)
    claim=o.development_publish(root,'CLAIM.json',{'plan':b,'policy_at_claim':seen['policy'],'execution':execution_proof,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False})
    began=time.monotonic();report=error=None;counts=dict.fromkeys(p['limits'],0);forbidden={};handlers={s:signal.getsignal(s)for s in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    def stop(sig,*_):raise InterruptedError('POOL_QUAL_SIGNAL_'+str(sig))
    def deny(name):
        def denied(*a,**kw):forbidden[name]=forbidden.get(name,0)+1;raise RuntimeError('POOL_QUAL_FORBIDDEN_'+name)
        return denied
    for s in handlers:signal.signal(s,stop)
    signal.setitimer(signal.ITIMER_REAL,p['execution']['internal_seconds'])
    try:
        allowed={str(Path(v['path']).resolve())for v in p['inputs'].values()if Path(v['path']).suffix in('.npz','.pt')}
        sys.addaudithook(lambda event,args:o.development_io_audit(allowed,event,args))
        for v in p['inputs'].values():need(ref(v['path'])==v,'POOL_QUAL_BEFORE_INPUT_SHA')
        targets=[(calibration,'fit_model','calibration_fit'),(features,'fit_native_m5_feature_normalization','normalization_fit'),(objective,'fit_native_future_state_train_prior','prior_fit'),
            (torch.optim.AdamW,'step','optimizer_step'),(torch.optim.Optimizer,'step','optimizer_step'),(torch.Tensor,'backward','backward'),(torch.autograd,'backward','backward'),(torch.autograd,'grad','autograd')]
        if p['kind']=='cpu_review':targets += [(torch.cuda,'init','CUDA'),(torch.cuda,'_lazy_init','CUDA'),(torch.nn.Module,'__init__','model'),(torch.optim.Optimizer,'__init__','optimizer'),(torch,'load','PT')]
        real_load=np.load;cpu_payloads={str(Path(p['inputs'][k]['path']).resolve())for k in('TRAIN_logits','old_TRAIN_logits','VAL_logits','old_VAL_logits','target_arrays','development_VAL_targets')}
        def guarded_load(file,*a,**kw):
            if p['kind']=='cpu_review':need(isinstance(file,(str,Path))and str(Path(file).resolve())in cpu_payloads,'POOL_QUAL_CPU_PAYLOAD_ALLOWLIST')
            return real_load(file,*a,**kw)
        with ExitStack()as stack:
            for owner,name,label in targets:stack.enter_context(patch.object(owner,name,deny(label)))
            stack.enter_context(patch.object(np,'load',guarded_load))
            if p['kind']=='cpu_review':
                from gx1.audit import native_frozen_pool_reporting_v1 as reporting
                report=reporting.review(p,root,counts)
            else:
                from gx1.audit import native_frozen_pool_runtime_v1 as runtime
                report=runtime.qualify_native(p,root,seen['live_runtime'],counts)
        need(counts==p['limits']and all(type(v)is int for v in counts.values())and not forbidden,'POOL_QUAL_EXACT_ACTUAL_COUNTS')
        need(core.common.firewall_state()['denied_attempts']==0,'POOL_QUAL_ZERO_FIREWALL')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);checks,observations=campaign.bookends(p,b,seen['policy'],seen['live_runtime']);denied=install_native_m5_direction_io_firewall()['denied_attempts']
        error=error or(None if all(checks.values())and denied==0 else'POOL_QUAL_BOOKEND_OR_FIREWALL')
        result=o.development_publish(root,'RESULT.json',{'status':'COMPLETE_NATIVE_FROZEN_POOL_QUALIFICATION'if error is None else'FAILED_CONSUMED','kind':p['kind'],'plan':b,'claim':claim,'report':report,'counts':counts,
            'error':error,'bookends':checks,'bookend_errors':observations,'elapsed_seconds':time.monotonic()-began,'test_data_used':False,'firewall_denied_attempts':denied,'forbidden_attempts':forbidden})
        terminal=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':b,'claim':claim,'result':result,'remaining_invocations':0,'relaunch_allowed':False})
        for s,h in handlers.items():signal.signal(s,h)
    if error:raise RuntimeError(error)
    return {'result':result,'terminal':terminal}


def main():
    parser=argparse.ArgumentParser();parser.add_argument(FLAGS[0],required=True);parser.add_argument(FLAGS[1],required=True);parser.add_argument('--preflight',action='store_true');a=parser.parse_args()
    path=getattr(a,FLAGS[0][2:].replace('-','_'));digest=getattr(a,FLAGS[1][2:].replace('-','_'))
    if a.preflight:
        from gx1.contracts.gx1_capped_execution_v1 import require_native_frozen_pool_qualification_execution
        execution_proof=require_native_frozen_pool_qualification_execution(plan_sha256=digest)
        print(json.dumps({'status':'PREFLIGHT_NATIVE_FROZEN_POOL_QUALIFICATION_METADATA_ONLY','kind':execution_proof['kind'],'plan':{'path':path,'sha256':digest},
            'models':0,'optimizers':0,'payloads_decoded':0,'calibration_fits':0,'CUDA_initialized':False,'CLAIM_created':False}));return
    print(json.dumps(run(path,digest)))

if __name__=='__main__':main()
