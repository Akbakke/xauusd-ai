"""Exact offline extension stages; reuse the unchanged generation3 model/data owners.

No Entry, Exit, broker, order, spending, TEST or promotion authority. Each
selected worker has its own source scope; unrelated workers are not imported.
"""
from __future__ import annotations
if __name__ == '__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    install_native_m5_direction_io_firewall()
import argparse
from datetime import datetime, timezone
import importlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time
from gx1.audit import native_m5_price_path_research_v1 as base
from gx1.audit import native_m5_price_path_study_campaign_v1 as matched

SCHEMA='gx1_native_m5_price_path_research_extension_v1'
BASE_QUALIFICATION=base.EVIDENCE/'SOURCE_QUALIFICATION_003.json'
SELF_PATH='gx1/audit/native_m5_price_path_research_extension_v1.py'
SELF_TEST='tests/test_native_m5_price_path_research_extension_v1.py'
WORKERS={
 'survival_tcn':'native_m5_price_path_survival_study_v1',
 'past_autoencoder':'native_m5_price_path_representation_study_v1',
 'frozen_probe':'native_m5_price_path_representation_study_v1',
 'episode':'native_m5_price_path_episode_study_v1',
 'quotes':'native_m5_price_path_quote_study_v1',
 'frozen_pair':'native_m5_price_path_frozen_pair_study_v1',
 'native_probe':'native_m5_price_path_native_probe_study_v1',
}
TRAINING_ROLES=('warm','cold','scientific')
NEURAL_KINDS=('survival_tcn','past_autoencoder','frozen_probe')


def need(ok,why):
    if not bool(ok):raise ValueError('PATH_EXTENSION_'+why)


def source_scope(kind):
    need(kind in WORKERS,'KIND')
    qualification=base.read(base.ref(BASE_QUALIFICATION));old=qualification['source_owners']
    need(len(old)==222 and all(base.sha(base.REPO/f)==h for f,h in old.items()),'UNCHANGED_GENERATION3_SOURCE')
    module=WORKERS[kind]
    paths=(SELF_PATH,SELF_TEST,'gx1/audit/'+module+'.py','tests/test_'+module+'.py')
    return {**old,**{f:base.sha(base.REPO/f) for f in paths}}


def _worker(kind):
    need(kind in WORKERS,'KIND')
    return importlib.import_module('gx1.audit.'+WORKERS[kind])


def coordinates(fold_id,kind,role,sequence,probe_scope=None,primitive_run_id=None):
    need(fold_id in ('F1','F2','F3','F4') and kind in WORKERS and type(sequence)is int and 1<=sequence<=999,'COORDINATES')
    allowed=('probe','initial','warm','cold','scientific') if kind in NEURAL_KINDS else (
        ('probe','context','readout') if kind=='episode' else ('probe','readout'))
    need(role in allowed,'ROLE')
    if kind=='episode' and role=='probe':need(probe_scope in ('context_only','readout'),'EPISODE_PROBE_SCOPE')
    else:need(probe_scope is None,'NO_UNDECLARED_PROBE_VARIANT')
    if kind=='episode' and (role=='readout' or probe_scope=='readout'):
        need(type(primitive_run_id)is str and re.fullmatch(r'(STUDY|EXT)_'+fold_id+r'_[A-Z_]+_SCIENTIFIC_[0-9]{3}',primitive_run_id),'FROZEN_PRIMITIVE_COORDINATE')
    else:need(primitive_run_id is None,'NO_UNDECLARED_PRIMITIVE')
    suffix=('_'+probe_scope.upper()) if probe_scope else ''
    if primitive_run_id:suffix+='_'+primitive_run_id
    return 'EXT_'+fold_id+'_'+kind.upper()+'_'+role.upper()+suffix+'_'+format(sequence,'03d')


def _refs(value,output,prefix):
    matched._refs(value,output,prefix)


def closed(name):
    """Plan-bound physical ancestry, not merely a loose phase-completion file."""
    terminal_ref,result_ref,result,final=matched._complete(name)
    terminal=base.read(terminal_ref);plan_ref=terminal['plan'];plan=base.read(plan_ref)
    gate=json.loads(base.POLICY.read_text())[plan['stage']];claim_ref=terminal['claim'];claim=base.read(claim_ref)
    need(plan_ref==result['plan']==gate['plan']==claim['plan']
         and claim_ref==result['claim']==gate['claim'] and result_ref==gate['result']
         and gate.get('training_authorized')is False and gate.get('relaunch_authorized')is False
         and gate.get('TEST_authorized')is False,'PARENT_PLAN_CLAIM_AUTHORITY')
    receipt=base.read(final['receipt']);manifest=base.read(final['manifest'])
    need(receipt.get('plan')==manifest.get('plan')==plan_ref,'PARENT_PLAN_BOUND_FINAL')
    files={v['path']:v for v in manifest['files']}
    for binding in (plan_ref,claim_ref):need(files.get(binding['path'],{}).get('sha256')==binding['sha256'],'PARENT_FINAL_PLAN_CLAIM_MEMBERS')
    need(all(plan['source_owners'].get(f)==h for f,h in base.read(base.ref(BASE_QUALIFICATION))['source_owners'].items()),'PARENT_GENERATION3_IDENTITY')
    return {'terminal':terminal_ref,'result':result_ref,'plan':plan_ref,'claim':claim_ref,
            'FINAL_receipt':final['receipt'],'FINAL_manifest':final['manifest']},result,plan


def _parent(name,inputs,label):
    refs,document,plan=closed(name)
    for key,binding in refs.items():inputs[label+'_'+key]=binding
    return document,plan


def _features(fold_id,kind,inputs):
    report,_=_parent(matched.name_for(fold_id,'tcn','features',1),inputs,'features_parent')
    old_ref=report['identity']['inputs']['old_fold_manifest'];manifest=base.read(old_ref)
    inputs.update(old_fold_manifest=old_ref,normalization=manifest['normalization'],feature_qualification=report['feature_qualification'])
    for key in ('flat','category'):inputs['fit_'+key+'_view']=report['view_bindings']['fit'][key]
    if kind!='past_autoencoder':
        _refs(manifest,inputs,'old_manifest')
        _refs(base.read(manifest['source_snapshot']),inputs,'feature_snapshot')
        for key in ('flat','category'):inputs['score_'+key+'_view']=report['view_bindings']['score'][key]
    return report,manifest


def _events(fold_id,inputs):
    report,_=_parent('EVENTS_001',inputs,'events_parent');fold=report['folds'][fold_id]
    inputs.update(fit_population_certificate=fold['populations']['fit']['certificate'],
        score_population_certificate=fold['populations']['score']['certificate'],
        model_schema=fold['model_schema'],fit_levels=fold['levels'])
    for pop in ('fit','score'):
        certificate=base.read(inputs[pop+'_population_certificate']);_refs(certificate,inputs,'events_'+pop)
    raw_complete=base.read(base.read(inputs['fit_population_certificate'])['raw_parent'])
    _refs(raw_complete,inputs,'raw_parent')
    inputs['raw_certificate']=raw_complete['raw_certificate']
    return report,fold


def _positive(value,why):
    need(type(value)in(int,float) and math.isfinite(value) and value>0,why)
    return value


def _budget(role,kind,parents,manifest,probe_scope):
    allowance=base.QUALIFICATION_SECONDS
    if role=='probe':return allowance,{'scope':'existing qualification allowance; bounded genuine probe only'}
    probe=parents.get('probe')
    if kind in NEURAL_KINDS:
        need(probe is not None,'GENUINE_PROBE_REQUIRED')
        seconds=_positive(probe.get('probe_compute_seconds'),'MEASURED_PROBE_SECONDS')
        rows=probe.get('probe_rows');need(type(rows)is int and rows>0,'MEASURED_PROBE_ROWS')
        fit=manifest['fit']['rows'];score=manifest['score']['rows']
        budget=allowance+math.ceil(seconds*fit/rows)
        basis={'genuine_probe_rows':rows,'genuine_probe_compute_seconds':seconds,'whole_FIT_rows':fit,'allowance_seconds':allowance}
        if role=='scientific':
            warm=parents['warm'];timing=warm.get('technical_timing')
            need(type(timing)is list and timing,'MEASURED_WARM_TIMING')
            maximum=max(_positive(v['compute_seconds'],'WARM_STEP_SECONDS') for v in timing)
            updates=2*math.ceil(fit/96)
            budget=allowance+math.ceil(maximum*updates)+math.ceil(seconds*(3*fit+(0 if kind=='past_autoencoder' else score))/rows)
            basis.update(maximum_genuine_warm_step_seconds=maximum,updates=updates,SCORE_rows=0 if kind=='past_autoencoder' else score)
        elif role in ('warm','cold'):budget=allowance
        return budget,basis
    if kind=='episode':
        need(probe is not None,'GENUINE_EPISODE_PROBE_REQUIRED')
        if role=='context':
            sec=_positive(probe.get('context_seconds'),'GENUINE_CONTEXT_SECONDS')
            n=probe.get('native_rows');total=probe.get('full_native_rows')
            need(type(n)is int and type(total)is int and 0<n<=total,'GENUINE_NATIVE_COUNTS')
        else:
            readout=probe.get('readout',{})
            need(probe.get('readout_completed')is True and readout.get('readout_completed')is True
                 and readout.get('full_episode_readout_completed')is False,'GENUINE_READOUT_PROBE_REQUIRED')
            sec=_positive(readout['timing']['association_seconds'],'GENUINE_READOUT_SECONDS')
            n=readout.get('complete_leg_denominator');total=readout.get('full_complete_leg_denominator')
            need(type(n)is int and type(total)is int and 0<n<=total,'GENUINE_LEG_COUNTS')
            need(readout.get('all_certified_SCORE_issues')is True
                 and readout.get('issues_evaluated')==manifest['score']['rows'],'SAME_FULL_ISSUE_COUNT')
        return allowance+math.ceil(sec*total/n),{'measured_seconds':sec,'measured_items':n,'full_items':total,'allowance_seconds':allowance}
    raise ValueError('PATH_EXTENSION_UNIMPLEMENTED_NON_NEURAL_BUDGET')


def build_plan(*,fold_id,kind,role,sequence,probe_scope=None,primitive_run_id=None):
    name=coordinates(fold_id,kind,role,sequence,probe_scope,primitive_run_id)
    scope=source_scope(kind);inputs={'base_source_qualification':base.ref(BASE_QUALIFICATION)};parents={}
    if kind in NEURAL_KINDS:
        features,manifest=_features(fold_id,kind,inputs)
        if kind!='past_autoencoder':_events(fold_id,inputs)
        if kind=='frozen_probe':
            doc,_=_parent(coordinates(fold_id,'past_autoencoder','scientific',1),inputs,'pretraining_parent')
            inputs['pretrained_checkpoint']=doc['checkpoint'];inputs['pretraining_reference']=inputs['pretraining_parent_result']
        if role!='probe':
            doc,_=_parent(coordinates(fold_id,kind,'probe',1),inputs,'probe_parent');parents['probe']=doc
        if role in TRAINING_ROLES:
            doc,p=_parent(coordinates(fold_id,kind,'initial',1),inputs,'initial_parent');parents['initial']=doc
            need(p['source_owners']==scope,'SAME_INITIAL_SOURCE_SCOPE')
        if role in ('cold','scientific'):
            doc,p=_parent(coordinates(fold_id,kind,'warm',1),inputs,'warm_parent');parents['warm']=doc
            need(p['source_owners']==scope,'SAME_WARM_SOURCE_SCOPE')
            if role=='cold':inputs['warm_checkpoint']=doc['checkpoint']
        if role=='scientific':
            doc,p=_parent(coordinates(fold_id,kind,'cold',1),inputs,'cold_parent');parents['cold']=doc
            need(p['source_owners']==scope,'SAME_COLD_SOURCE_SCOPE')
    elif kind=='episode':
        _,fold=_events(fold_id,inputs);inputs['old_fold_manifest']=fold['old_fold_manifest'];manifest=base.read(inputs['old_fold_manifest'])
        inputs['context_contract']=base.ref(base.EVIDENCE/'EPISODE_CONTEXT_CONTRACT_001.json')
        inputs['events_plan']=inputs['events_parent_plan']
        old=base.read(base.ref(base.RAW_RESULT));raw_plan=base.read(old['plan'])
        inputs.update(raw_result=base.ref(base.RAW_RESULT),raw_plan=old['plan'],raw_tape=old['target_tape'],native_manifest=raw_plan['source_spec']['manifest'])
        if role=='context':
            parents['probe'],_=_parent(coordinates(fold_id,kind,'probe',1,'context_only'),inputs,'context_probe_parent')
        if role=='readout' or probe_scope=='readout':
            doc,_=_parent(coordinates(fold_id,kind,'context',1),inputs,'context_parent')
            inputs['episode_context_result']=inputs['context_parent_result'];inputs['episode_context_arrays']=doc['private_arrays']['EPISODE_CONTEXT']['arrays']
            primitive,pp=_parent(primitive_run_id,inputs,'primitive_parent')
            need(pp['fold_id']==fold_id and pp['kind']in('linear_logistic','tcn','patch','frozen_probe'),'GENERIC_FROZEN_PRIMITIVE_KIND')
            inputs['primitive_result']=inputs['primitive_parent_result'];inputs['primitive_prediction_arrays']=primitive['SCORE_predictions']['arrays']
        if role=='readout':
            parents['probe'],_=_parent(coordinates(fold_id,kind,'probe',1,'readout',primitive_run_id),inputs,'readout_probe_parent')
    else:raise ValueError('PATH_EXTENSION_FUTURE_WORKER_NOT_YET_ADMITTED')
    budget,basis=_budget(role,kind,parents,manifest,probe_scope)
    rule=None
    if kind=='episode':
        from gx1.audit.native_m5_price_path_readout_v1 import fixed_diagnostic_rule
        inputs['diagnostic_rule_plan']=base.ref(base.EVIDENCE/'EPISODE_DIAGNOSTIC_RULE_001.json')
        rule=base.read(inputs['diagnostic_rule_plan'])
        need(rule['rule']==fixed_diagnostic_rule() and rule['trading_authority']is False,'FIXED_DIAGNOSTIC_RULE')
        rule={'plan':inputs['diagnostic_rule_plan'],'rule':rule['rule']}
    limits={}
    if kind=='episode':
        raw=base.read(inputs['raw_result']);n=raw['report']['array_shapes']['issue_ns'][0]
        limits={'max_native_rows':n,'max_issues':manifest['score']['rows'],'max_legs':5*n,
                'chunk_rows':96,'probe_native_rows':96,'probe_leg_rows':192,'probe_issue_rows':manifest['score']['rows']}
    return {'schema_version':SCHEMA+'_plan','status':'PREPARED_NOT_ADMITTED','name':name,'kind':kind,'role':role,
        'fold_id':fold_id,'device':'cpu','probe_scope':probe_scope,'primitive_run_id':primitive_run_id,'frozen_rule_binding':rule,
        'stage':base.STAGE+'_'+name.lower(),'source_commit':base.git('rev-parse','HEAD'),'source_owners':scope,
        'worker':WORKERS[kind],'inputs':inputs,'parents':parents,'limits':limits,
        'output_root':str(base.EVIDENCE/name),'max_invocations':1,'training_authorized':kind in NEURAL_KINDS and role in TRAINING_ROLES,
        'execution':{'class':'producer','memory':'12G','swap':'512M','internal_seconds':budget},
        'runtime_budget_basis':{**basis,'completion_guarantee':False},'input_normalizer_fits':0,
        'TEST_read_allowed':False,'M1_used':False,'Entry_Exit_broker_orders_spending_promotion_authority':False,
        'forecast_or_economic_edge_proven':False}


def validate_gate(policy,plan,binding,*,admitted):
    authorized=plan['kind']in NEURAL_KINDS and plan['role']in TRAINING_ROLES
    need(type(plan.get('training_authorized'))is bool and plan['training_authorized']is authorized,'ROLE_TRAINING_AUTHORITY')
    training=admitted and authorized
    for key in base.CLOSED_FLAGS:need(policy.get(key)is(training if key in('training_enabled','native_training_enabled')else False),'GLOBAL_FLAG_'+key)
    g=policy.get(plan['stage'],{})
    need(g.get('status')==('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
        and g.get('execution_authorized')is admitted and g.get('training_authorized')is training
        and g.get('plan')==binding and type(g.get('remaining_invocations'))is int and g['remaining_invocations']==int(admitted)
        and type(g.get('max_invocations'))is int and g['max_invocations']==1
        and type(g.get('claimed_invocations'))is int and g['claimed_invocations']==0
        and type(g.get('completed_invocations'))is int and g['completed_invocations']==0
        and g.get('relaunch_authorized')is False and g.get('TEST_authorized')is False,'EXACT_GATE')
    q=base.read(g['source_qualification'])
    need(q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and q['source_owner_scopes'].get(plan['worker'])==plan['source_owners'],'QUALIFIED_WORKER_SCOPE')


def inspect(path,sha256,*,admitted):
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current','CURRENT')
    binding={'path':str(path),'sha256':sha256};p=base.read(binding)
    need(p==build_plan(fold_id=p['fold_id'],kind=p['kind'],role=p['role'],sequence=int(p['name'][-3:]),
        probe_scope=p['probe_scope'],primitive_run_id=p['primitive_run_id']),'CANONICAL_PLAN')
    need(Path(path)==base.EVIDENCE/(p['name']+'_PLAN.json') and not Path(p['output_root']).exists(),'FRESH_ROOT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'FROZEN_SOURCE')
    policy_ref=base.ref(base.POLICY);validate_gate(base.read(policy_ref),p,binding,admitted=admitted)
    return p,binding,policy_ref


def _ae_guard(plan):
    if plan['kind']!='past_autoencoder':return None
    allowed={plan['inputs'][key]['path'] for key in ('fit_flat_view','fit_category_view')}
    if 'warm_checkpoint'in plan['inputs']:allowed.add(plan['inputs']['warm_checkpoint']['path'])
    allowed.add(str(Path(plan['output_root'])/'CHECKPOINT.pt'))
    state={'schema_version':SCHEMA+'_past_only_payload_guard','denied_attempts':0,'allowed_array_paths':sorted(allowed),
        'future_targets_masks_availability_arrays_authorized':False}
    def check(event,args):
        if event!='open' or not args or isinstance(args[0],int):return
        try:path=os.fsdecode(os.fspath(args[0]))
        except TypeError:return
        suffix=Path(path).suffix.lower()
        if suffix in('.npz','.parquet','.npy','.pt')and path not in allowed:
            state['denied_attempts']+=1;raise PermissionError('PAST_ONLY_FUTURE_OR_UNBOUND_PAYLOAD_FORBIDDEN:'+path)
    sys.addaudithook(check);return state


def worker_plan(plan,worker):
    """Keep full authority/bookends; expose only declared REP payload inputs."""
    if plan['kind'] not in ('past_autoencoder','frozen_probe'):return plan
    allowed=set(worker.AE_INPUTS if plan['kind']=='past_autoencoder' else worker.PROBE_INPUTS)
    if plan['role']=='cold':allowed.add('warm_checkpoint')
    need(allowed<=set(plan['inputs']),'WORKER_REQUIRED_INPUTS')
    return {**plan,'inputs':{key:plan['inputs'][key] for key in sorted(allowed)}}


def _publish(root,report):
    report=dict(report);private=report.pop('private_arrays',None)
    report=matched.publish_outputs(root,report)
    if private is not None:
        import numpy as np
        from gx1.audit.native_m5_price_path_dataset_v1 import _publish_npz
        report['private_arrays']={}
        for name,arrays in private.items():
            need(re.fullmatch('[A-Z][A-Z0-9_]*',name)is not None and type(arrays)is dict and arrays,'PRIVATE_ARRAY_NAME')
            need(all(isinstance(a,np.ndarray) and a.dtype.hasobject is False for a in arrays.values()),'PRIVATE_ARRAY_TYPES')
            headers={k:{'shape':list(a.shape),'dtype':a.dtype.str,'sha256':base.digest(a),
                        **({'descr':a.dtype.descr}if a.dtype.fields else {})}for k,a in arrays.items()}
            report['private_arrays'][name]={'arrays':_publish_npz(root,name+'.npz',arrays),'array_headers':headers}
    return report


def run(path,sha256,*,preflight=False):
    firewall=matched.firewall_state()
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution
    execution=require_capped_cpu_research_producer_execution()
    preliminary=base.read({'path':str(path),'sha256':sha256});ae=_ae_guard(preliminary)
    plan,binding,policy_ref=inspect(path,sha256,admitted=not preflight)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD','plan':binding,'execution':execution,
                         'clean_process_io_firewall':matched.firewall_state(),'past_only_payload_guard':ae}
    root=Path(plan['output_root']);root.mkdir()
    claim=base.publish_json(root,'CLAIM.json',{'plan':binding,'policy':policy_ref,'pid':os.getpid(),
        'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':execution})
    def timeout(_s,_f):raise TimeoutError('PATH_EXTENSION_DEADLINE')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);start=time.monotonic()
    try:
        worker=_worker(plan['kind']);active_plan=worker_plan(plan,worker);prepared=worker.prepare(active_plan);kwargs={}
        print(json.dumps({'phase':'PREPARED','kind':plan['kind'],'role':plan['role'],'fold_id':plan['fold_id']}),flush=True)
        if plan['role']in TRAINING_ROLES:kwargs['initial_reference']=plan['parents']['initial']
        if plan['role']=='cold':
            import torch
            cp=plan['inputs']['warm_checkpoint'];need(base.ref(cp['path'])==cp,'WARM_CHECKPOINT_BYTES')
            kwargs.update(resume_checkpoint=torch.load(cp['path'],map_location='cpu',weights_only=False),expected_next_proof=plan['parents']['warm'])
        report=_publish(root,worker.run_stage(active_plan,prepared,**kwargs))
        report['worker_input_keys']=sorted(active_plan['inputs'])
        report['authority_and_input_bookends_scope']='full original canonical plan; worker projection is payload withholding only'
        need(base.ref(base.POLICY)==policy_ref and all(base.sha(base.REPO/f)==h for f,h in plan['source_owners'].items()),'SOURCE_POLICY_BOOKENDS')
        need(all(base.ref(v['path'])==v for v in plan['inputs'].values()),'ALL_INPUT_BOOKENDS')
        need(ae is None or ae['denied_attempts']==0,'PAST_ONLY_PAYLOAD_WITHHOLDING')
        result=base.publish_json(root,'RESULT.json',{**report,'plan':binding,'claim':claim,'stage':plan['stage'],
            'source_owners':plan['source_owners'],'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,
            'elapsed_seconds':time.monotonic()-start,'clean_process_io_firewall':matched.firewall_state(),
            'past_only_payload_guard':ae,'TEST_accessed':False,'test_data_used':False,'Entry_authority':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':binding,'claim':claim,'result':result,'test_data_used':False}
    except BaseException as exc:
        base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':binding,'claim':claim,
            'error_type':type(exc).__name__,'error':str(exc),'test_data_used':False,'past_only_payload_guard':ae});raise
    finally:signal.alarm(0)
    base.publish_json(root,'TERMINAL.json',terminal);return terminal


def main():
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--plan-json',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    print(json.dumps(run(a.plan_json,a.plan_sha256,preflight=a.preflight),allow_nan=False))


if __name__=='__main__':main()
