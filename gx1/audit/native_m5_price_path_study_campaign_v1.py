"""Source-bound, one-shot matched research stages. No Entry or trading authority."""
from __future__ import annotations
if __name__ == '__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    install_native_m5_direction_io_firewall()
import argparse
from datetime import datetime, timezone
import gc
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import time
import numpy as np
import torch
from gx1.audit import native_m5_price_path_research_v1 as owner
from gx1.audit import native_m5_price_path_model_study_v1 as study
from gx1.models import native_m5_price_path_research_v1 as models

SCHEMA = 'gx1_native_m5_price_path_study_campaign_v1'
ROLES = ('probe', 'features', 'initial', 'warm', 'cold', 'scientific')
KINDS = ('linear_logistic', 'tcn', 'patch')
TRAINING_ROLES = ('warm', 'cold', 'scientific')


def need(ok, why):
    if not bool(ok): raise ValueError('PATH_CAMPAIGN_' + why)


def name_for(fold, kind, role, sequence):
    need(fold in ('F1','F2','F3','F4') and kind in KINDS and role in ROLES
         and type(sequence) is int and 1 <= sequence <= 999, 'COORDINATES')
    need(role not in ('probe','features') or kind == 'tcn', 'ONE_SHARED_VIEW_OWNER')
    return 'STUDY_' + fold + '_' + kind.upper() + '_' + role.upper() + '_' + format(sequence, '03d')


def firewall_state():
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    state=install_native_m5_direction_io_firewall()
    need(state['denied_attempts']==0 and state['denied_operations']=={}, 'CLEAN_IO_FIREWALL')
    return json.loads(json.dumps(state))


def _complete(name):
    terminal_ref = owner.ref(owner.EVIDENCE / name / 'TERMINAL.json')
    terminal = owner.read(terminal_ref); result = owner.read(terminal['result'])
    gate = json.loads(owner.POLICY.read_text()).get(result['stage'], {})
    need(result['clean_process_io_firewall']['denied_attempts']==0
         and result['clean_process_io_firewall']['denied_operations']=={}, 'PARENT_IO_FIREWALL')
    need(terminal['status'] == 'COMPLETE' and type(terminal['exit_code']) is int and terminal['exit_code'] == 0
         and terminal.get('test_data_used') is False
         and result['source_unchanged'] is result['policy_unchanged'] is result['all_input_bookends'] is True
         and gate.get('status') == 'CLOSED_CONSUMED_COMPLETE'
         and type(gate.get('claimed_invocations')) is type(gate.get('completed_invocations')) is int
         and gate.get('claimed_invocations') == gate.get('completed_invocations') == 1
         and type(gate.get('remaining_invocations')) is int and gate.get('remaining_invocations') == 0 and gate.get('execution_authorized') is False
         and gate.get('terminal') == terminal_ref and gate.get('FINAL_backup_verified') is True,
         'CLOSED_COMPLETE_PARENT')
    final = gate['FINAL_backup']; receipt = owner.read(final['receipt']); manifest = owner.read(final['manifest'])
    need(receipt['label'] == 'FINAL' and all(receipt.get(k) is True for k in
         ('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
         and receipt['manifest_sha256'] == final['manifest']['sha256'], 'PHYSICAL_PARENT')
    files = {v['path']:v for v in manifest['files']}
    artifacts={}; _refs(result,artifacts,'child')
    used=[terminal_ref,terminal['result']]+[v for v in artifacts.values()
        if Path(v['path']).parent == owner.EVIDENCE/name]
    for binding in used:
        need(binding['path'] in files and files[binding['path']]['sha256'] == binding['sha256'], 'PHYSICAL_PARENT_CONTENTS')
    return terminal_ref, terminal['result'], result, final


def _refs(value, output, prefix):
    if type(value) is dict:
        if set(value) == {'path','sha256'}:
            need(value['path'].startswith('/home/andre2/'), 'INPUT_ROOT')
            if value not in output.values(): output[prefix] = value.copy()
        else:
            for key, child in sorted(value.items()): _refs(child, output, prefix + '_' + key)
    elif isinstance(value, (list,tuple)):
        for i, child in enumerate(value): _refs(child, output, prefix + '_' + str(i))


def build_plan(*, fold_id, kind, role, sequence):
    name = name_for(fold_id, kind, role, sequence)
    plan = owner.build_qualification_plan(sequence)
    event_terminal, event_result, event, final = _complete('EVENTS_001')
    need(event['materialization_stage'] == 'events' and event['generic_targets_available'] is True
         and event['raw_continuous_gathers'] == event['statistical_level_fit_populations'] == 0,
         'GENUINE_EVENTS_PARENT')
    outputs = event['folds'][fold_id]
    inputs = {**plan['inputs'],'event_terminal':event_terminal,'event_result':event_result,
        'event_FINAL_receipt':final['receipt'],'event_FINAL_manifest':final['manifest'],
        'old_fold_manifest':outputs['old_fold_manifest'],
        'fit_population_certificate':outputs['populations']['fit']['certificate'],
        'score_population_certificate':outputs['populations']['score']['certificate']}
    inputs['reference_source_plan']=owner.ref(owner.REFERENCE_PLAN)
    _refs(outputs, inputs, 'event_fold')
    from gx1.audit import native_future_state_oof_prefix_data_v1 as prefix
    checked = prefix.metadata(inputs['old_fold_manifest']); old = checked['manifest_value']
    _refs(old, inputs, 'old_manifest')
    _refs(owner.read(old['source_snapshot']), inputs, 'feature_snapshot')
    parents = {}; seconds = owner.QUALIFICATION_SECONDS
    if role != 'probe':
        probe_name = name_for(fold_id,'tcn','probe',1)
        a,b,r,f = _complete(probe_name); parents['probe'] = r
        _refs({'terminal':a,'result':b,'FINAL':f}, inputs, 'probe')
        need(r['source_owners'] == plan['source_owners'], 'SAME_PROBE_SOURCE')
        rows = old['fit']['rows'] + old['score']['rows']
        if role == 'features':
            seconds += math.ceil(r['view_seconds'] * rows / r['logical_rows'])
        else:
            a,b,r,f = _complete(name_for(fold_id,'tcn','features',1)); parents['features'] = r
            _refs({'terminal':a,'result':b,'FINAL':f}, inputs, 'features')
            inputs['feature_qualification'] = r['feature_qualification']
            for pop in ('fit','score'):
                for key in ('flat','category'): inputs[pop+'_'+key+'_view'] = r['view_bindings'][pop][key]
            need(r['source_owners'] == plan['source_owners'], 'SAME_FEATURE_SOURCE')
            seconds += math.ceil(parents['probe']['model_forward_seconds'][kind] * rows / parents['probe']['logical_rows'])
    if role in TRAINING_ROLES:
        a,b,r,f = _complete(name_for(fold_id,kind,'initial',1)); parents['initial'] = r
        _refs({'terminal':a,'result':b,'FINAL':f}, inputs, 'initial')
        need(r['source_owners'] == plan['source_owners'], 'SAME_INITIAL_SOURCE')
        if role == 'cold':
            a,b,r,f = _complete(name_for(fold_id,kind,'warm',1)); parents['warm'] = r
            _refs({'terminal':a,'result':b,'FINAL':f}, inputs, 'warm')
            inputs['warm_checkpoint'] = r['checkpoint']
        elif role == 'scientific':
            a,b,cold,f = _complete(name_for(fold_id,kind,'cold',1)); parents['cold'] = cold
            _refs({'terminal':a,'result':b,'FINAL':f}, inputs, 'cold')
            a,b,warm,f = _complete(name_for(fold_id,kind,'warm',1)); parents['warm'] = warm
            _refs({'terminal':a,'result':b,'FINAL':f}, inputs, 'warm')
            updates = models.PASSES * math.ceil(old['fit']['rows']/models.BATCH_ROWS)
            seconds += math.ceil(warm['seconds'] / warm['optimizer_updates'] * updates)
            seconds += math.ceil(parents['probe']['model_forward_seconds'][kind]
                          * (3*old['fit']['rows']+old['score']['rows'])/parents['probe']['logical_rows'])
    plan.update(schema_version=SCHEMA+'_plan',kind=kind,role=role,fold_id=fold_id,name=name,
        stage=owner.STAGE+'_'+name.lower(),device='cpu',inputs=inputs,output_root=str(owner.EVIDENCE/name),
        training_authorized=role in TRAINING_ROLES, recipe=models.recipe(), parents=parents,
        fits=(1 if role in TRAINING_ROLES else 0), normalization_fits=0,
        event_BCE_scope='known-outcome conditional reference; not unconditional event probability',
        execution={'class':'producer','memory':'12G','swap':'512M','internal_seconds':seconds})
    for key in ('query_rule','batch_rows','NN_forwards','updates'): plan.pop(key,None)
    return plan


def validate_gate(policy, plan, binding, *, admitted):
    training = admitted and plan['role'] in TRAINING_ROLES
    for key in owner.CLOSED_FLAGS:
        expected = training if key in ('training_enabled','native_training_enabled') else False
        need(policy.get(key) is expected, 'GLOBAL_FLAG_'+key)
    gate = policy.get(plan['stage'], {})
    need(gate.get('status') == ('ADMITTED_ONE_USE' if admitted else 'PREPARED_NOT_ADMITTED')
         and gate.get('execution_authorized') is admitted and gate.get('training_authorized') is training
         and gate.get('plan') == binding and type(gate.get('remaining_invocations')) is int
         and gate['remaining_invocations'] == int(admitted)
         and type(gate.get('max_invocations')) is int and gate['max_invocations'] == 1
         and type(gate.get('claimed_invocations')) is int and gate['claimed_invocations'] == 0
         and type(gate.get('completed_invocations')) is int and gate['completed_invocations'] == 0
         and gate.get('relaunch_authorized') is False and gate.get('TEST_authorized') is False,
         'EXACT_GATE')
    qualified = owner.read(gate['source_qualification'])
    need(qualified['status'] == 'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and qualified['source_owners'] == plan['source_owners'], 'QUALIFIED_SOURCE')


def inspect(path, sha256, *, admitted):
    need(Path.cwd().resolve() == owner.REPO and owner.git('branch','--show-current') == 'work/gx1-current','CURRENT')
    binding = {'path':str(path),'sha256':sha256}; plan = owner.read(binding)
    need(plan == build_plan(fold_id=plan['fold_id'],kind=plan['kind'],role=plan['role'],sequence=int(plan['name'][-3:])), 'CANONICAL_PLAN')
    need(Path(path) == owner.EVIDENCE/(plan['name']+'_PLAN.json')
         and not Path(plan['output_root']).exists(), 'FRESH_CANONICAL_ROOT')
    dirty = set(owner.git('diff','--name-only').splitlines()) | set(owner.git('diff','--cached','--name-only').splitlines())
    need(dirty <= {'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'}, 'FROZEN_SOURCE')
    policy_ref = owner.ref(owner.POLICY); validate_gate(owner.read(policy_ref),plan,binding,admitted=admitted)
    return plan,binding,policy_ref


def _phase(name, **values):
    print(json.dumps({'phase':name,**values},sort_keys=True,allow_nan=False),flush=True)


def probe(plan, prepared):
    started=time.monotonic(); view_seconds=0.; forward={k:0. for k in KINDS}; populations={}; rows_total=0
    factories = {k:study._build({**plan,'kind':k},prepared) for k in KINDS}
    for pop,data in prepared['populations'].items():
        rows = data['rows']; selected=np.unique(np.concatenate((rows[:96],rows[-96:]))); chunks=[selected[:96],selected[96:]]
        records=[]
        for take in chunks:
            if not len(take): continue
            start=time.monotonic(); view=study._reader(prepared,pop)(take); elapsed=time.monotonic()-start; view_seconds+=elapsed
            record={'rows':len(take),'row_sha256':models._array_sha(take),'view_sha256':models._array_sha(view['flat_f32']),
                    'view_seconds':elapsed,'view_bytes':sum(v.nbytes for v in view.values() if isinstance(v,np.ndarray))}
            for kind,model in factories.items():
                model.eval(); before=models.state_proof(model.state_dict()); t=time.monotonic()
                with torch.no_grad(): out=model(*models._tensors(model,view))
                forward[kind]+=time.monotonic()-t
                need(before == models.state_proof(model.state_dict()) and all(bool(torch.isfinite(v).all()) for v in out.values()),'PROBE_NONMUTATION_FINITE')
            rows_total+=len(take);records.append(record)
        populations[pop]=records
    return {'schema_version':SCHEMA+'_probe','populations':populations,'logical_rows':rows_total,
            'view_seconds':view_seconds,'model_forward_seconds':forward,'seconds':time.monotonic()-started,
            'peak_RSS_bytes':study._rss(),'model_fits':0,'optimizer_updates':0,'whole_FIT_INITIAL':False,
            'own_FIT_statistics_passes':prepared['target_statistics_passes'],'identity':prepared['identity']}


def features(plan, prepared, root):
    arrays={}; bindings={}; nflat=prepared['view']['flat_width']; ncat=len(prepared['view']['ctx_cat_names'])
    for pop,data in prepared['populations'].items():
        arrays[pop]={key:np.lib.format.open_memmap(root/(pop.upper()+'_'+key.upper()+'.npy'),mode='w+',dtype=dtype,
                    shape=(len(data['rows']),width)) for key,dtype,width in (('flat',np.float32,nflat),('category',np.int64,ncat))}
    def writer(pop,rows,view):
        arrays[pop]['flat'][rows]=view['flat_f32'];arrays[pop]['category'][rows]=view['static_cat_i64']
    report=study.qualify_features({**plan,'role':'feature_qualification'},prepared,view_writer=writer)
    for pop,entries in arrays.items():
        bindings[pop]={}
        for key,array in entries.items():
            array.flush(); path=Path(array.filename)
            with path.open('rb') as stream:os.fsync(stream.fileno())
            bindings[pop][key]=owner.ref(path)
    qualification=owner.publish_json(root,'FEATURE_QUALIFICATION.json',report)
    return {**report,'feature_qualification':qualification,'view_bindings':bindings,'model_fits':0}


def _publish_npz(root,name,arrays):
    from gx1.audit.native_m5_price_path_dataset_v1 import _publish_npz
    return _publish_npz(root,name,arrays)


def publish_outputs(root,result):
    result=dict(result)
    if 'checkpoint' in result:
        buffer=io.BytesIO();torch.save(result.pop('checkpoint'),buffer)
        from gx1.contracts.immutable_event_authority_v1 import _publish_bytes
        _publish_bytes(root/'CHECKPOINT.pt',buffer.getvalue());result['checkpoint']=owner.ref(root/'CHECKPOINT.pt')
    for key in ('full_FIT_predictions','SCORE_predictions'):
        if key in result:
            packet=result.pop(key); arrays={k:v for k,v in packet.items() if isinstance(v,np.ndarray)}
            metadata={k:v for k,v in packet.items() if k not in arrays}
            result[key]={'arrays':_publish_npz(root,key.upper()+'.npz',arrays),'metadata':metadata}
    return result


def execute(plan,root):
    prepared=study.prepare_fold(plan)
    _phase('PREPARED',fold_id=plan['fold_id'],role=plan['role'],peak_RSS_bytes=study._rss())
    if plan['role']=='probe': return probe(plan,prepared)
    if plan['role']=='features': return features(plan,prepared,root)
    bindings={pop:{key:plan['inputs'][pop+'_'+key+'_view'] for key in ('flat','category')} for pop in ('fit','score')}
    study.attach_qualified_views(prepared,plan['inputs']['feature_qualification'],bindings)
    # Cached views carry the same authenticated original own-normalization. Release
    # the original multi-surface cache before repeated model passes.
    prepared['provider']=None;gc.collect()
    kwargs={}
    if plan['role'] in TRAINING_ROLES:kwargs['initial_reference']=plan['parents']['initial']
    if plan['role']=='cold':
        checkpoint_ref=plan['inputs']['warm_checkpoint'];need(owner.ref(checkpoint_ref['path'])==checkpoint_ref,'WARM_CHECKPOINT_BYTES')
        kwargs['resume_checkpoint']=torch.load(checkpoint_ref['path'],map_location='cpu',weights_only=False)
        kwargs['expected_next_proof']=plan['parents']['warm']
    report=study.run_stage(plan,prepared,**kwargs)
    if plan['role'] in ('initial','scientific'):
        if plan['role']=='initial': model=study._build(plan,prepared)
        else:
            model,_=models.restore_checkpoint(report['checkpoint'],profile_binding=prepared['view']['profile_binding'],
                stats=prepared['stats'],normalization_sha256=prepared['normalization']['contract_sha256'],device=plan['device'])
        rows=prepared['populations']['fit']['rows']; tail=len(rows)%models.BATCH_ROWS
        panel={'first_B96':rows[:96]}
        if tail: panel['actual_tail']=rows[-tail:]
        report['task_gradient_panels']={name:study.task_gradient_panel(prepared,model,take,training=False)
            for name,take in panel.items()}
        report['gradient_scope']='prebound first B96 and actual own-FIT tail; no optimizer update; no population-wide claim'
    return publish_outputs(root,report)


def run(path,sha256,*,preflight=False):
    from gx1.contracts.gx1_capped_execution_v1 import require_capped_cpu_research_producer_execution
    firewall_state()
    execution=require_capped_cpu_research_producer_execution()
    plan,binding,policy_ref=inspect(path,sha256,admitted=not preflight)
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD','plan':binding,'execution':execution}
    root=Path(plan['output_root']);root.mkdir()
    claim=owner.publish_json(root,'CLAIM.json',{'plan':binding,'policy':policy_ref,'pid':os.getpid(),
            'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':execution})
    def timeout(_sig,_frame):raise TimeoutError('PATH_CAMPAIGN_DEADLINE')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);start=time.monotonic()
    try:
        report=execute(plan,root)
        need(owner.ref(owner.POLICY)==policy_ref and all(owner.sha(owner.REPO/name)==h for name,h in plan['source_owners'].items()),'SOURCE_POLICY_BOOKENDS')
        need(all(owner.ref(v['path'])==v for v in plan['inputs'].values()),'INPUT_BOOKENDS')
        clean=firewall_state()
        result=owner.publish_json(root,'RESULT.json',{**report,'plan':binding,'claim':claim,'stage':plan['stage'],
            'clean_process_io_firewall':clean,
            'source_owners':plan['source_owners'],'source_unchanged':True,'policy_unchanged':True,'all_input_bookends':True,
            'elapsed_seconds':time.monotonic()-start,'TEST_accessed':False,'Entry_authority':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':binding,'claim':claim,'result':result,'test_data_used':False}
    except BaseException as exc:
        owner.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':binding,'claim':claim,
            'error_type':type(exc).__name__,'error':str(exc),'test_data_used':False});raise
    finally:signal.alarm(0)
    owner.publish_json(root,'TERMINAL.json',terminal);return terminal


def main():
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--plan-json',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    print(json.dumps(run(a.plan_json,a.plan_sha256,preflight=a.preflight),allow_nan=False))


if __name__=='__main__':main()
