"""Exact opt-in full-TRAIN H48 native worker. No work or authority at import."""
from __future__ import annotations
_FIREWALL=None
if __name__=='__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    _FIREWALL=install_native_m5_direction_io_firewall()
import argparse,copy,hashlib,json,math,os,re,signal,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from gx1.contracts import native_m5_horizon_path_execution_v1 as execution
from gx1.audit import native_m5_price_path_research_v1 as base

SCHEMA=execution.SCHEMA
REVERSE_SCHEMA=execution.REVERSE_SCHEMA
ORDER_SCOPE={'path':str(execution.EVIDENCE/'M5_H48_ORDER_ONLY_SOURCE_PREPARATION_SCOPE_20261207_001.json'),
             'sha256':'d03068866df76f7ea7c4b923931afcc3c385e717d7fa4d1c14085d772a580078'}
SELF=execution.WORKER
WORK='direction_low_adverse_work'
SCOPE={'path':str(execution.EVIDENCE/'M5_HORIZON_PATH_NATIVE_RUNTIME_SOURCE_PREPARATION_SCOPE_20261206_001.json'),
       'sha256':'0783673862143eda273c5b71e4b0f9daf575bbe5224a14757c8154e1aa38f9d3'}
MEAN_KEY='m5_horizon_path_mean_atr'
VALID_KEY='m5_horizon_path_prediction_valid'
FLAGS=('training_enabled','native_training_enabled','full_epoch_training_allowed','full_val_allowed',
       'native_launch_authorized','exit_training_and_evaluation_this_wave')
CORE_INPUTS={'scope_authorization','data_result','data_terminal','data_qualification','target_arrays',
    'target_certificate','task_contract','fit_statistics','feature_snapshot','feature_archive',
    'normalization','input_binding','recipe_reference'}
SCI_PREREQUISITES={'warm_plan','warm_result','warm_terminal','cold_plan','cold_result','cold_terminal',
    'warm_restore_receipt','warm_reference_receipt','cold_replay_receipt'}


def need(ok,reason):
    if not bool(ok):raise ValueError('NATIVE_M5_HORIZON_STUDY_'+reason)


def _count(counts,key,value=1):counts[key]+=value


def _source(plan):
    required={SELF,'gx1/contracts/native_m5_horizon_path_execution_v1.py',
        'gx1/contracts/native_m5_horizon_path_targets_v1.py','gx1/models/native_m5_horizon_path_mean_v1.py',
        'gx1/models/native_m5_low_adverse_mean_v1.py','gx1/audit/native_future_state_training_v1.py',
        'gx1/audit/native_m5_full_direction_study_v1.py','gx1/audit/build_native_m5_ta_feature_cache_v1.py',
        'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh',
        'gx1/contracts/native_m5_direction_io_firewall_v1.py','gx1/contracts/immutable_event_authority_v1.py'}
    owners=plan['source_owners']
    need(type(owners)is dict and required<=set(owners)and type(plan['source_owner_count'])is int
         and len(owners)==plan['source_owner_count'],'SOURCE_OWNER_SET')
    for name,h in owners.items():
        path=base.REPO/name
        need(not Path(name).is_absolute()and '..'not in Path(name).parts and path.is_file()
             and not path.is_symlink()and path.resolve()==path and base.sha(path)==h,'SOURCE_BYTES:'+name)


def _physical_backups(refs,required):
    members=set()
    for pair in refs.values():
        receipt,manifest=(base.read(pair[k])for k in('receipt','manifest'))
        need(receipt['manifest_sha256']==pair['manifest']['sha256']
             and receipt['plan']==manifest['plan']
             and all(receipt.get(k)is True for k in('separate_mac_disk','F_FULLFSYNC','independent_member_readback'))
             and type(receipt['members_verified'])is int and receipt['members_verified']==len(manifest['files']),
             'PHYSICAL_PRESERVATION_RECEIPT')
        members.update((item['path'],item['sha256'])for item in manifest['files'])
    need(all((ref['path'],ref['sha256'])in members for ref in required),'PHYSICAL_PRESERVATION_MEMBERS')


def _plan_scope(plan):return ORDER_SCOPE if execution.is_reverse(plan)else SCOPE


def _plan_schema(plan):return REVERSE_SCHEMA if execution.is_reverse(plan)else SCHEMA


def _schedule(plan):
    support=plan['metadata']['train_batch_support'];b=support['batches'];reverse=execution.is_reverse(plan)
    technical=plan['role']in('warm','cold');order=list(range(b-1,-1,-1))if reverse else list(range(b))
    canonical=[order[0],order[-1]]if technical else order
    flags=[support['any_known_by_batch'][i]for i in canonical]
    value={'batch_rows':96,'batches_per_pass':b,'tail_rows':22,'logical_batches':len(flags),
        'update_flags':flags,'passes':1,'qualification_batch_order':canonical if technical else[],
        'scope':'first_and_last_whole_issue_batches_NOT_scientific_prefix'if technical else'one_complete_chronological_full_TRAIN_pass'}
    if reverse:
        value.update(training_order_identity=execution.REVERSE_ORDER_IDENTITY,canonical_batch_order=canonical,
            scope='first_and_last_reverse_visit_batches_NOT_scientific_prefix'if technical else'one_complete_reverse_whole_batch_full_TRAIN_pass')
    return value


def _reverse_scope(plan,scope,specification):
    need(scope['schema_version']=='gx1_h48_order_only_source_preparation_scope_v1'
         and scope['source_preparation_authorized']is scope['focused_synthetic_tests_authorized']is True
         and scope['execution_authorized']is scope['training_authorized']is scope['TEST_authorized']is False
         and scope['new_plan_schema']==plan['schema_version']==REVERSE_SCHEMA
         and scope['training_order_identity']==plan['training_order_identity']==execution.REVERSE_ORDER_IDENTITY
         and scope['names_by_role'][plan['role']]==plan['name']
         and scope['scientific_canonical_order']==execution.batch_order(plan['recipe'],reverse=True)
         and scope['baseline_model_contract']==specification and scope['unchanged_recipe']==plan['recipe']
         and all(plan['inputs'][k]==v for k,v in scope['unchanged_core_inputs'].items())
         and all(plan['inputs'][k]==v for k,v in scope['reused_full_INITIAL'].items()),'EXACT_REVERSE_ORDER_SCOPE')
    owners=plan['source_owners'];baseline=scope['baseline_source_owners'];allowed=scope['allowed_R_source_edits']
    need(set(owners)==set(baseline)and set(scope['frozen_other_runtime_owners'])==set(baseline)-set(allowed)
         and all(owners[k]==v for k,v in scope['frozen_other_runtime_owners'].items()),'UNCHANGED_278_ONLINE_FACTORY_OWNERS')


def validate_gate(policy,plan,binding,*,admitted):
    training=admitted and plan['role']!='initial'
    need(all(policy.get(k)is(training if k in('training_enabled','native_training_enabled')else False)
             for k in FLAGS),'GLOBAL_FLAGS')
    node=policy['current_work'][WORK]['multi_hour_path_alignment']['order_control'if execution.is_reverse(plan)else'next_native_runtime']
    gate=policy.get(plan['stage'],{});job=node.get('jobs',{}).get(plan['role'],{})
    need(node['scope_authorization']==_plan_scope(plan)and node['source_preparation_authorized']is True
         and job.get('stage')==plan['stage']and job.get('plan')==binding
         and node.get('source_qualification',{}).get(_plan_schema(plan))==gate.get('source_qualification'),'SCOPE_JOB')
    need(gate.get('status')==('ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED')
         and gate.get('execution_authorized')is admitted and gate.get('training_authorized')is training
         and gate.get('bounded_optimizer_updates_authorized')is(admitted and plan['role']in('warm','cold'))
         and gate.get('scientific_fit_authorized')is(admitted and plan['role']=='scientific')
         and all(gate.get(k)is False for k in('relaunch_authorized','TEST_authorized'))
         and gate.get('plan')==binding and all(type(gate.get(k))is int and gate[k]==v for k,v in
             {'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':int(admitted)}.items()),
         'EXACT_ONE_USE_GATE')
    q=base.read(gate['source_qualification'])
    need(q.get('status')=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
         and q.get('source_owner_scopes',{}).get(_plan_schema(plan))==plan['source_owners'],'SOURCE_QUALIFICATION')
    if admitted:
        work=policy['current_work'][WORK]
        need(work.get('active_stage')==plan['stage']and work.get('active_plan')==binding
             and work.get('prepared_plan')is None and gate.get('SOURCE_backup_verified')is True,'ACTIVE_SOURCE_OWNER')
        refs=gate['SOURCE_backup']
        required=[binding,gate['source_qualification']]+[v for v in plan['inputs'].values()if Path(v['path']).suffix=='.json']
        required += [{'path':str(base.REPO/k),'sha256':v}for k,v in plan['source_owners'].items()]
        _physical_backups({'SOURCE':refs},required)


def payload_guard(plan):
    inputs={plan['inputs'][k]['path']for k in('feature_archive','target_arrays')}
    if plan['role']=='cold':inputs.add(plan['inputs']['restore_checkpoint']['path'])
    root=Path(plan['output_root']);outputs={str(root/n)for n in plan['output_names']if Path(n).suffix in('.npz','.pt')}
    state={'enabled':False,'denied_attempts':0,'physical_payload_opens':{}}
    def deny(path):
        state['denied_attempts']+=1;raise PermissionError('H48_UNBOUND_OR_WRITE_PAYLOAD:'+path)
    def audit(event,args):
        if event!='open'or not args or isinstance(args[0],int):return
        try:path=os.fsdecode(os.fspath(args[0]))
        except TypeError:return
        p=Path(path);suffixes=('.npz','.npy','.pt','.parquet','.safetensors')
        stage_like=any(ext+'.'in p.name.lower()for ext in suffixes)
        if p.suffix.lower()not in suffixes and not stage_like:return
        if not state['enabled']:deny(path)
        mode=args[1]if len(args)>1 else None;flags=args[2]if len(args)>2 else 0
        if stage_like:
            m=re.fullmatch(r'\.(.+)\.staging\.([0-9a-f]{32})',p.name)
            canonical=str(root/m.group(1))if m else None
            allowed=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0)
            if not m or p.parent!=root or path!=str(p)or canonical not in outputs or mode is not None or type(flags)is not int or flags not in(allowed,allowed|getattr(os,'O_CLOEXEC',0)):deny(path)
            path=canonical
        else:
            if path not in inputs|outputs:deny(path)
            writing=(isinstance(mode,str)and any(c in mode for c in'wa+x'))or(isinstance(flags,int)and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
            if writing:deny(path)
        state['physical_payload_opens'][path]=state['physical_payload_opens'].get(path,0)+1
    sys.addaudithook(audit);return state


def _scientific_prerequisites(plan,docs,specification):
    """Require own completed technical evidence; return preservation refs, never PT IO."""
    support=plan['metadata']['train_batch_support'];flags=support['any_known_by_batch']
    reverse=execution.is_reverse(plan);expected_schema=_plan_schema(plan)
    factory=docs['initial_result']['factory'];warm=docs['warm_result'];cold=docs['cold_result']
    for role in('warm','cold'):
        prior=docs[role+'_plan'];result=docs[role+'_result'];terminal=docs[role+'_terminal']
        binding=plan['inputs'][role+'_plan']
        need(prior['schema_version']==expected_schema and prior['role']==result['role']==role
             and prior['source_owners']==plan['source_owners']and prior['recipe']==plan['recipe']
             and prior['architecture']==plan['architecture']and prior['metadata']['model_contract']==specification
             and prior['metadata']['train_batch_support']==support
             and all(prior['inputs'][k]==plan['inputs'][k]for k in CORE_INPUTS|{'initial_result','initial_terminal'})
             and result['factory']==factory and result['old_weights_loaded']is False,
             'SCI_OWN_'+role.upper()+'_IDENTITY')
        if reverse:
            need(prior['name']==execution.REVERSE_NAMES[role]
                 and prior['training_order_identity']==plan['training_order_identity']==execution.REVERSE_ORDER_IDENTITY,
                 'SCI_OWN_REVERSE_ROLE_IDENTITY')
        need(result['complete']is result['source_unchanged']is result['policy_unchanged']is result['all_input_bookends']is True
             and result['test_data_used']is False and result['SCORE_rows']==0
             and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
             and terminal['source_unchanged']is True and terminal['test_data_used']is False
             and result['plan']==terminal['plan']==binding
             and terminal['result']==plan['inputs'][role+'_result']and terminal['claim']==result['claim']
             and prior['limits']==result['counts']==execution.role_limits(role,plan['recipe'],flags,reverse=reverse)
             and result['payload_guard']['denied_attempts']==result['direction_io_firewall']['denied_attempts']==0,
             'SCI_COMPLETED_'+role.upper()+'_BOOKENDS_AND_COUNTS')
        trajectory=result['trajectory']
        need(trajectory['schema_version']==expected_schema+'_trajectory'and trajectory['model_function']==execution.MODEL_FUNCTION
             and trajectory['model_contract']==specification and trajectory['recipe']==plan['recipe']
             and trajectory['source_owners']==plan['source_owners']
             and trajectory['data_refs']=={k:plan['inputs'][k]for k in
                 ('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')}
             and trajectory['TRAIN_issue_ns_sha256']==docs['task_contract']['issue_ns_sha256']
             and trajectory['TRAIN_source_rows_sha256']==docs['task_contract']['source_rows_sha256']
             and trajectory['optimizer_parameter_names']==factory['optimizer_parameter_names']
             and trajectory['schedule']==_schedule({**plan,'role':role}),
             'SCI_OWN_'+role.upper()+'_TECHNICAL_TRAJECTORY')
    need(warm['trajectory']==cold['trajectory'],'SCI_WARM_COLD_SAME_TRAJECTORY')
    cr,rr,ar=(docs[k]for k in('warm_restore_receipt','warm_reference_receipt','cold_replay_receipt'))
    wc=warm['checkpoints'];cc=cold['checkpoints'];cp=docs['cold_plan']
    need(set(wc)=={'CURSOR001','REFERENCE_CURSOR002'}and set(cc)=={'REPLAYED_CURSOR002'}
         and wc['CURSOR001']['receipt']==plan['inputs']['warm_restore_receipt']
         and wc['REFERENCE_CURSOR002']['receipt']==plan['inputs']['warm_reference_receipt']
         and cc['REPLAYED_CURSOR002']['receipt']==plan['inputs']['cold_replay_receipt']
         and cp['inputs']['restore_plan']==plan['inputs']['warm_plan']
         and cp['inputs']['restore_result']==plan['inputs']['warm_result']
         and cp['inputs']['restore_terminal']==plan['inputs']['warm_terminal']
         and cp['inputs']['restore_receipt']==plan['inputs']['warm_restore_receipt']
         and cp['inputs']['reference_receipt']==plan['inputs']['warm_reference_receipt']
         and cp['inputs']['restore_checkpoint']==cr['checkpoint'],'SCI_COLD_RESTORE_LINEAGE')
    proof_keys={'trajectory','position','model_state','optimizer_state','scheduler_state','rng_state',
                'training','optimizer_parameter_names','steps','scores'}
    for slot,receipt,cursor in((wc['CURSOR001'],cr,1),(wc['REFERENCE_CURSOR002'],rr,2),(cc['REPLAYED_CURSOR002'],ar,2)):
        need(slot['receipt_document']==receipt and slot['checkpoint']==receipt['checkpoint']
             and receipt['plan']==plan['inputs']['warm_plan']and receipt['cursor']==cursor
             and receipt['cursor_semantics']=='selected_qualification_batch_count_not_scientific_TRAIN_prefix'
             and receipt['selected_canonical_batches']==([3693,0]if reverse else[0,3693])and receipt['outside']==factory['outside']
             and set(receipt['proof'])==proof_keys
             and all(isinstance(v,str)and re.fullmatch('[0-9a-f]{64}',v)for v in receipt['proof'].values()),
             'SCI_OWN_FULL10_RECEIPTS')
        if reverse:need(receipt['consumed_canonical_batches']==[3693,0][:cursor],'SCI_REVERSE_RECEIPT_PREFIX')
    need(cold['restored_full10_proof']==cr['proof']and ar['proof']==rr['proof']
         and ar['parent_process']!=cr['parent_process']
         and cold['cold_parity']=={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True},
         'SCI_COLD_FRESH_PROCESS_FULL10_BITEXACT')
    gradient=warm['gradient_contact'];known=np.asarray(gradient['known_counts']);nonzero=np.asarray(gradient['nonzero_direct_gradient_counts'])
    norms=np.asarray(gradient['readout_weight_gradient_norm2'],np.float64)
    encoder=gradient['parameter_gradient_witness']['encoder_data_gradient_L2']
    need(known.shape==nonzero.shape==norms.shape==(48,7)and known.dtype.kind in'iu'and nonzero.dtype.kind in'iu'
         and np.array_equal(known,np.asarray(support['known_counts_first_batch']))
         and np.all(known>=0)and np.all(nonzero>=0)and np.all(nonzero<=known)
         and np.all(nonzero[known==0]==0)and np.isfinite(norms).all()and np.all(norms>=0)and np.any(norms>0)
         and type(encoder)in(int,float)and math.isfinite(encoder)and encoder>0
         and gradient['unknown_direct_gradient_zero']is True and gradient['old_one_bar_gradient_evidence_reused']is False,
         'SCI_GENUINE_H48_GRADIENT_CONTACT')
    return [plan['inputs'][k]for k in SCI_PREREQUISITES]+[cr['checkpoint'],rr['checkpoint'],ar['checkpoint']]


def inspect(path,sha256,*,admitted):
    from gx1.contracts import native_m5_horizon_path_targets_v1 as targets
    from gx1.models import native_m5_horizon_path_mean_v1 as model
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    facts=execution.launch_facts(path,sha256);plan=execution.read_plan(path,sha256)
    binding={'path':str(path),'sha256':sha256};guard=payload_guard(plan)
    need(Path.cwd().resolve()==base.REPO and base.git('branch','--show-current')=='work/gx1-current'
         and plan['source_commit']==base.git('rev-parse','HEAD'),'CURRENT')
    dirty=set(base.git('diff','--name-only').splitlines())|set(base.git('diff','--cached','--name-only').splitlines())
    need(dirty<={'CURRENT_HANDOVER.md','NEXT_RUN_POLICY.json'},'FROZEN_SOURCE')
    _source(plan)
    expected=set(CORE_INPUTS)
    if plan['role']!='initial':expected|={'initial_result','initial_terminal'}
    if plan['role']=='cold':expected|={'restore_plan','restore_result','restore_receipt','restore_checkpoint','reference_receipt','restore_terminal'}
    if plan['role']=='scientific':expected|=SCI_PREREQUISITES
    need(set(plan['inputs'])==expected and plan['inputs']['scope_authorization']==_plan_scope(plan),'EXACT_INPUTS')
    docs={k:base.read(v)for k,v in plan['inputs'].items()if Path(v['path']).suffix=='.json'}
    s=docs['scope_authorization'];d=docs['data_result'];terminal=docs['data_terminal'];q=docs['data_qualification']
    need((s.get('source_preparation_authorized')if execution.is_reverse(plan)else s.get('source_preparation_and_focused_synthetic_tests_authorized'))is True
         and d['complete']is d['data_qualified']is d['model_ready']is True
         and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['test_data_used']is False
         and terminal['result']==plan['inputs']['data_result'],'READY_COMPLETED_DATA')
    for key,output in [('target_arrays','model_targets'),('target_certificate','target_certificate'),
        ('task_contract','task_contract'),('fit_statistics','fit_statistics'),('data_qualification','data_qualification')]:
        need(d['outputs'][output]==plan['inputs'][key],'DATA_OUTPUT:'+key)
    task,cert,stats=targets.require_model_data(docs['task_contract'],docs['target_certificate'],docs['fit_statistics'])
    need(task['rows']==q['rows']==execution.TRAIN_ROWS and task['horizon_minutes']==q['horizon_minutes']==execution.HORIZON_MINUTES
         and task['nominal_batch_rows']==96 and cert['population_role']=='TRAIN'
         and cert['source_ref']==plan['inputs']['target_arrays']
         and q['schema_version']=='gx1_M5_horizon_path_data_qualification_v1'
         and q['model_ready']is q['data_qualified']is q['all_issue_axis_and_UNKNOWN_preserved']is True
         and q['all_target_queries_before_TRAIN_cutoff']is True
         and q['input_normalization_refit']is q['future_target_metadata_as_forward_input']is False
         and q['input_normalization']==plan['inputs']['normalization']and q['input_binding']==plan['inputs']['input_binding']
         and q['output_array_headers']['model_targets']==cert['array_headers']
         and q['issue_ns_sha256']==task['issue_ns_sha256']and q['source_rows_sha256']==task['source_rows_sha256'],
         'FULL_TRAIN_H48_DATA_IDENTITY')
    snapshot=docs['feature_snapshot']
    need(snapshot['archive']==plan['inputs']['feature_archive']and len(snapshot['arrays'])==27,'FEATURE_SNAPSHOT')
    recipe={**docs['recipe_reference']['recipe'],'passes':1}
    cadence=recipe.pop('checkpoint_every_optimizer_updates')
    recipe['checkpoint_every_logical_batches']=cadence
    need(plan['recipe']==recipe and plan['architecture']==docs['recipe_reference']['architecture'],'QUALIFIED_RECIPE_REUSE')
    batches,tail=execution.recipe_geometry(recipe);support=q['train_batch_support']
    need(support==plan['metadata']['train_batch_support']and support['nominal_batch_rows']==96
         and support['batches']==batches and support['tail_rows']==tail,'TRAIN_BATCH_SUPPORT')
    flags=support['any_known_by_batch']
    need(plan['limits']==execution.role_limits(plan['role'],recipe,flags,reverse=execution.is_reverse(plan))
         and plan['output_names']==execution.output_names(plan['role'],recipe)
         and plan['physical_io']==execution.physical_io(plan),'EXACT_WORK_AND_IO_COUNTS')
    specification=model.contract(input_normalization=docs['normalization'],input_binding=docs['input_binding'],
        architecture=plan['architecture'],task_contract=task,target_certificate=cert,fit_statistics=stats)
    need(specification==plan['metadata']['model_contract'],'EXACT_NEW_MODEL_CONTRACT')
    if execution.is_reverse(plan):_reverse_scope(plan,s,specification)
    if plan['role']!='initial':
        initial=docs['initial_result'];it=docs['initial_terminal']
        need(initial['complete']is True and initial['role']=='initial'and it['status']=='COMPLETE'
             and it['result']==plan['inputs']['initial_result']and it['test_data_used']is False
             and initial['factory']['initial_only']is True
             and initial['factory']['authority']=='INITIAL_ONLY_NOT_SCIENCE_INITIALIZER'
             and initial['factory']['model_contract']==specification,'OWN_INITIAL_REFERENCE_NOT_WEIGHTS')
    if plan['role']=='cold':
        warm=docs['restore_plan'];wr=docs['restore_result'];wt=docs['restore_terminal']
        cr,rr=docs['restore_receipt'],docs['reference_receipt']
        need(warm['role']=='warm'and wr['role']=='warm'and wr['complete']is True
             and wt['status']=='COMPLETE'and wt['exit_code']==0 and wt['test_data_used']is False
             and wt['plan']==wr['plan']==cr['plan']==rr['plan']==plan['inputs']['restore_plan']
             and wt['result']==plan['inputs']['restore_result']
             and wr['checkpoints']['CURSOR001']['checkpoint']==cr['checkpoint']==plan['inputs']['restore_checkpoint']
             and wr['checkpoints']['CURSOR001']['receipt']==plan['inputs']['restore_receipt']
             and wr['checkpoints']['REFERENCE_CURSOR002']['receipt']==plan['inputs']['reference_receipt']
             and cr['cursor']==1 and rr['cursor']==2
             and warm['metadata']['model_contract']==specification,'OWN_COMPLETED_WARM_CHECKPOINT_SCOPE')
        if execution.is_reverse(plan):
            need(warm['schema_version']==REVERSE_SCHEMA and warm['name']==execution.REVERSE_NAMES['warm']
                 and warm['training_order_identity']==plan['training_order_identity'],'OWN_REVERSE_WARM_ORDER_IDENTITY')
    required=[plan['inputs'][k]for k in('feature_archive','target_arrays')]
    if plan['role']=='cold':required.append(plan['inputs']['restore_checkpoint'])
    if plan['role']=='scientific':required+=_scientific_prerequisites(plan,docs,specification)
    _physical_backups(plan['existing_input_physical_backup'],required)
    pref=base.ref(base.POLICY);policy=base.read(pref);validate_gate(policy,plan,binding,admitted=admitted)
    import torch
    need(not torch.cuda.is_initialized()and guard['physical_payload_opens']=={},'METADATA_NO_CUDA_OR_PAYLOAD')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'policy':pref,'output_root':facts['output_root'],
        'preflight':not admitted,'live_runtime':live,'payload_guard':guard,'documents':docs}


def _context(plan,docs,counts):
    from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.contracts import native_m5_horizon_path_targets_v1 as targets
    provider=cache.load_snapshot(plan['inputs']['feature_snapshot'])
    _count(counts,'feature_archive_decodes');_count(counts,'feature_arrays_decoded',27);_count(counts,'context_loads')
    cert=docs['target_certificate'];target=old.decode_npz(plan['inputs']['target_arrays'],cert['array_headers'])
    _count(counts,'target_archive_decodes');_count(counts,'target_arrays_decoded',5)
    targets.validate_model_arrays(target,horizon_minutes=cert['horizon_minutes'],lower_ns=cert['lower_ns'],upper_ns=cert['upper_ns'])
    norm,binding=docs['normalization'],docs['input_binding']
    positions=np.searchsorted(provider.issue_ns,target['issue_ns'])
    need(provider.input_binding(norm)==binding and np.all(positions<len(provider.issue_ns))
         and np.array_equal(provider.issue_ns[positions],target['issue_ns'])
         and np.array_equal(provider.source_row[positions],target['source_rows'])
         and provider.input_ready[positions].all(),'EXACT_PROVIDER_TARGET_JOIN')
    support=plan['metadata']['train_batch_support'];flags=[]
    for left in range(0,len(target['issue_ns']),96):flags.append(bool(target['target_mask'][left:left+96].any()))
    need(flags==support['any_known_by_batch']
         and target['target_mask'][:96].sum(axis=0).tolist()==support['known_counts_first_batch']
         and target['target_mask'][-22:].sum(axis=0).tolist()==support['known_counts_last_batch'],'ACTUAL_BATCH_SUPPORT')
    return {'provider':provider,'normalization':norm,'input_binding':binding,'target':target,
            'statistics':docs['fit_statistics'],'rows':len(target['issue_ns'])}


def _forward(model,ctx,take,counts):
    import torch
    from gx1.models.entry_v10 import entry_v10_ctx_hybrid_transformer as body
    raw=ctx['provider'].gather(ctx['target']['source_rows'][take],max_rows=len(take))
    from gx1.contracts.market_state_ta_integrated_model_v1 import _native_bar_feature_keys
    need(set(raw)==set(_native_bar_feature_keys(ctx['input_binding']))and len(raw)==9
         and all(len(v)==len(take)and v.dtype in(np.dtype('float32'),np.dtype('int64'))and np.isfinite(v).all()for v in raw.values()),'NINE_GENUINE_FEATURES')
    _count(counts,'provider_packet_gathers');device=next(model.parameters()).device
    with torch.autocast(device_type=device.type,enabled=False),body.model_finite_check_scope('grouped'):
        out=model(**{k:torch.from_numpy(v).to(device)for k,v in raw.items()})
    _count(counts,'NN_forwards');_count(counts,'forward_rows',len(take))
    need(set(out)=={MEAN_KEY,VALID_KEY}and out[MEAN_KEY].dtype==torch.float32
         and out[VALID_KEY].dtype==torch.bool and out[MEAN_KEY].shape==out[VALID_KEY].shape==(len(take),48,7)
         and bool(torch.isfinite(out[MEAN_KEY]).all())and bool(out[VALID_KEY].all()),'H48_FORWARD')
    return out


def _loss(model,out,target,take):
    import torch
    from gx1.models import native_m5_horizon_path_mean_v1 as means
    device=out[MEAN_KEY].device;s=model.research_objective
    return means.masked_mse(out[MEAN_KEY],torch.as_tensor(target['target_atr'][take],device=device),
        torch.as_tensor(target['target_mask'][take],device=device),model.m5_horizon_path_fit_rms_atr,
        model.m5_horizon_path_train_known_counts,fit_rows=s['FIT_rows'],
        nominal_batch_rows=s['nominal_batch_rows'],head_horizon_weights=model.m5_horizon_path_head_weights)


def step(model,optimizer,ctx,take,counts,*,logical,canonical,forward=_forward,loss_function=_loss,gradient_witness=None):
    """All-null consumes this logical cursor without any optimizer-state update."""
    import torch
    optimizer.zero_grad(set_to_none=True)
    output=forward(model,ctx,take,counts);sums=loss_function(model,output,ctx['target'],take)
    applied=sums['loss']is not None
    if applied:
        need(sums['optimizer_step_allowed']is True,'SUPPORTED_STEP_PERMISSION')
        sums['loss'].backward();_count(counts,'backward_calls')
        witness=None if gradient_witness is None else gradient_witness(model)
        norm=torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),1.,error_if_nonfinite=True)
        optimizer.step();_count(counts,'optimizer_updates')
    else:
        need(sums['optimizer_step_allowed']is False and sums['all_null_batch']is True,'ALL_NULL_NO_UPDATE')
        witness=None;norm=None;_count(counts,'all_null_batches')
    optimizer.zero_grad(set_to_none=True);_count(counts,'logical_batches_consumed')
    need(all(p.grad is None for p in model.parameters()),'GRADS_NONE')
    return {'logical_index':logical,'canonical_batch':canonical,'rows':len(take),'optimizer_update_applied':applied,
        'known_counts':[list(row)for row in sums['known_counts']],
        'raw_squared_sums':sums['raw_squared_sums'].detach().cpu().tolist(),
        'normalized_squared_sums':sums['loss_sums'].detach().cpu().tolist(),
        'loss':None if not applied else float(sums['loss'].detach()),
        'preclip_total_norm':None if norm is None else float(norm),
        'gradient_witness':witness}


def _metric(values):
    values=np.asarray(values,np.float64)
    return {'count':len(values),'sum':math.fsum(values),'mean':math.fsum(values)/len(values)if len(values)else None,
            'min':float(values.min())if len(values)else None,'max':float(values.max())if len(values)else None}


def score_packet(prediction,target,statistics,horizon_minutes):
    """Frozen cohort scores; no future side/horizon selection or fitted statistic."""
    y=target['target_atr'];known=target['target_mask'];p=prediction[MEAN_KEY];valid=prediction[VALID_KEY]
    need(p.dtype==np.float32 and valid.dtype==np.bool_ and p.shape==valid.shape==y.shape
         and np.array_equal(prediction['issue_ns'],target['issue_ns'])
         and np.array_equal(prediction['source_rows'],target['source_rows'])
         and y.dtype==np.float64 and known.dtype==np.bool_ and y.shape==known.shape==p.shape
         and len(horizon_minutes)==p.shape[1]and np.isfinite(p[valid]).all()and np.isfinite(y[known]).all(),
         'SCORE_AXES')
    rms=np.asarray(statistics['fit_rms_atr_float64'],np.float64);constant=np.asarray(statistics['fit_mean_atr_float64'],np.float64)
    need(rms.shape==constant.shape==y.shape[1:]and np.isfinite(rms).all()and np.all(rms>0),'SCORE_FROZEN_STATISTICS')
    per={}
    for h,minutes in enumerate(horizon_minutes):
        coordinates=[]
        for j in range(7):
            use=known[:,h,j]&valid[:,h,j];count=int(use.sum());refs={}
            for name,forecast in(('model',p[:,h,j].astype(np.float64)),('frozen_TRAIN_constant',np.full(len(y),constant[h,j]))):
                error=forecast[use]-y[use,h,j];sse=math.fsum(error*error);normalized=math.fsum((error/rms[h,j])**2)
                refs[name]={'count':count,'SSE':sse,'normalized_SSE':normalized,
                    'MSE':sse/count if count else None,'normalized_MSE':normalized/count if count else None,
                    'status':'KNOWN'if count else'UNKNOWN_EMPTY'}
            coordinates.append({'known_count':int(known[:,h,j].sum()),'unknown_count':int((~known[:,h,j]).sum()),
                'known_invalid_prediction_count':int((known[:,h,j]&~valid[:,h,j]).sum()),'references':refs})
        use=known[:,h,0]&valid[:,h,0];truth=np.sign(y[use,h,0]);forecast=np.sign(p[use,h,0])
        sign={'count':int(use.sum()),'correct':int((truth==forecast).sum()),
            'truth_counts':{str(k):int((truth==k).sum())for k in(-1,0,1)},
            'forecast_counts':{str(k):int((forecast==k).sum())for k in(-1,0,1)}}
        direction=np.sign(p[:,h,0]);selected=valid[:,h,0]&(direction!=0)
        path=selected&known[:,h,1:].all(axis=1)&valid[:,h,1:].all(axis=1)
        ledger={}
        for name,sides in(('predicted_terminal_sign',direction),('alwaysLONG',np.ones(len(y))),('alwaysSHORT',-np.ones(len(y)))):
            up=sides[path]>0;v=y[path,h]
            ledger[name]={key:_metric(np.where(up,v[:,i],v[:,j]))for key,i,j in
                (('signed_MFE',1,4),('pre_MFE_MAE_lower',2,5),('pre_MFE_MAE_upper',3,6))}
        sign_refs={'model':sign}
        for name,side in(('frozen_TRAIN_constant',np.sign(constant[h,0])),('alwaysLONG',1),('alwaysSHORT',-1)):
            fixed_sign=np.full(len(truth),side)
            sign_refs[name]={'count':int(use.sum()),'correct':int((truth==fixed_sign).sum()),
                'truth_counts':{str(k):int((truth==k).sum())for k in(-1,0,1)},
                'forecast_counts':{str(k):int((fixed_sign==k).sum())for k in(-1,0,1)}}
        whole=known[:,h,1:].all(axis=1);v=y[whole,h]
        whole_refs={name:{key:_metric(v[:,j])for key,j in
             (('signed_MFE',1 if up else 4),('pre_MFE_MAE_lower',2 if up else 5),
              ('pre_MFE_MAE_upper',3 if up else 6))}for name,up in(('alwaysLONG',True),('alwaysSHORT',False))}
        per[str(minutes)]={'coordinates':coordinates,'terminal_three_sign':sign,
            'terminal_three_sign_references':sign_refs,
            'whole_axis_constant_references':{'known_rows':int(whole.sum()),'unknown_rows':int((~whole).sum()),'references':whole_refs},
            'path_forecast_side_ledger':{'selected_forecast_rows':int(selected.sum()),'same_path_known_rows':int(path.sum()),
                'selected_path_unknown_or_invalid_rows':int((selected&~path).sum()),'exact_zero_forecast_rows':int((valid[:,h,0]&(direction==0)).sum()),
                'references':ledger,'same_cohort_for_all_references':True}}
    return {'schema_version':SCHEMA+'_frozen_H48_scores','rows':len(y),'horizon_minutes':list(horizon_minutes),
        'per_horizon':per,'denominator':'own_evaluation_known_counts_frozen_TRAIN_RMS',
        'target_statistics_fits':0,'actual_future_side_or_horizon_selection':False,
        'exact_zero_forecast_is_market_FLAT':False,'trading_economics_or_generalization_proven':False}


def _readout(model,ctx,counts,root,name,*,initial):
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    before,outside=old.cuda_state(model),old._qualification_outside(model)
    n=ctx['rows'];target=ctx['target'];width=96 if initial else 256
    prediction={MEAN_KEY:np.empty((n,48,7),np.float32),VALID_KEY:np.empty((n,48,7),bool),
        'issue_ns':target['issue_ns'],'source_rows':target['source_rows']}
    try:
        model.eval()
        with torch.inference_mode():
            for left in range(0,n,width):
                take=np.arange(left,min(left+width,n),dtype=np.int64);out=_forward(model,ctx,take,counts)
                if initial:need(torch.equal(out[MEAN_KEY],model.m5_horizon_path_initial_mean_atr[None].expand_as(out[MEAN_KEY])),'OWN_WHOLE_TRAIN_F32_INITIAL')
                for key in(MEAN_KEY,VALID_KEY):prediction[key][take]=out[key].cpu().numpy()
    finally:
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(old.cuda_state(model)==before and old._qualification_outside(model)==outside,'READOUT_STATE_RNG_MODES')
    metrics=score_packet(prediction,target,ctx['statistics'],model.research_objective['horizon_minutes']);_count(counts,'score_calls')
    saved=old._publish_qualification_npz(root,name+'.npz',prediction)
    for key in('prediction_archive_writes','prediction_archive_readbacks','prediction_prepublication_validations'):_count(counts,key)
    need(old.cuda_state(model)==before and old._qualification_outside(model)==outside,'SCORING_STATE_BOOKENDS')
    return {'prediction':saved,'metrics':metrics,'state_RNG_modes_preserved':True}


def _gradient_probe(model,optimizer,ctx,counts):
    import torch
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    before,outside=old.cuda_state(model),old._qualification_outside(model);opt=core.state_sha(optimizer.state_dict())
    take=np.arange(96,dtype=np.int64)
    try:
        model.eval();optimizer.zero_grad(set_to_none=True)
        out=_forward(model,ctx,take,counts);loss=_loss(model,out,ctx['target'],take)
        need(loss['loss']is not None,'PROBE_HAS_TRUE_SUPPORT')
        direct=torch.autograd.grad(loss['loss'],out[MEAN_KEY],retain_graph=True)[0];_count(counts,'direct_loss_autograd_calls')
        known=torch.as_tensor(ctx['target']['target_mask'][take],device=direct.device)
        need(bool((direct[~known]==0).all()),'UNKNOWN_HEAD_ZERO_DIRECT_GRADIENT')
        loss['loss'].backward();_count(counts,'backward_calls')
        witness=old._qualification_gradient_witness(model)
        need(model.readout.weight.grad is not None and bool(torch.isfinite(model.readout.weight.grad).all()),'H48_READOUT_GRADIENT')
        report={'known_counts':[list(row)for row in loss['known_counts']],
            'nonzero_direct_gradient_counts':(direct!=0).sum(dim=0).cpu().tolist(),
            'readout_weight_gradient_norm2':model.readout.weight.grad.reshape(48,7,-1).square().sum(dim=2).cpu().tolist(),
            'parameter_gradient_witness':witness,'unknown_direct_gradient_zero':True,
            'old_one_bar_gradient_evidence_reused':False,'every_head_has_nonzero_gradient':bool(((direct!=0).sum(dim=0)>0).all())}
    finally:
        optimizer.zero_grad(set_to_none=True)
        for key,module in model.named_modules():module.training=before['modes'][key]
    need(old.cuda_state(model)==before and old._qualification_outside(model)==outside
         and core.state_sha(optimizer.state_dict())==opt,'GRADIENT_PROBE_NONMUTATION')
    _count(counts,'gradient_probe_calls');return report


def _trajectory(plan,binding,model,ctx):
    return {'schema_version':_plan_schema(plan)+'_trajectory','model_function':execution.MODEL_FUNCTION,
        'model_contract':model.research_objective,'recipe':plan['recipe'],'schedule':_schedule(plan),
        'optimizer_parameter_names':[n for n,_ in model.trainable_named_parameters()],
        'runtime_compatibility':{k:plan['metadata']['runtime'][k]for k in('library_versions','gpu')},
        'source_owners':plan['source_owners'],'data_refs':{k:plan['inputs'][k]for k in
            ('normalization','input_binding','target_arrays','target_certificate','task_contract','fit_statistics')},
        'TRAIN_issue_ns_sha256':base.digest(ctx['target']['issue_ns']),
        'TRAIN_source_rows_sha256':base.digest(ctx['target']['source_rows'])}

def _checkpoint(model,optimizer,trajectory,origin,cursor,steps,scores,runtime,root,name,counts):
    fixed_prefix=_fixed_first_side_checkpoint_prefix(trajectory,cursor,steps)
    import torch
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import native_m5_full_direction_study_v1 as old
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    before,outside=old.cuda_state(model),old._qualification_outside(model)
    value=train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=origin,
        lane='scientific'if trajectory['schedule']['scope'].startswith('one_')else'qualification',
        cursor=cursor,steps=copy.deepcopy(steps),scores=copy.deepcopy(scores),producer_runtime=runtime,
        optimizer_parameter_names=trajectory['optimizer_parameter_names'])
    proof=train.checkpoint_proof(value);saved=core.publish_checkpoint(root/(name+'.pt'),value)
    checked=torch.load(saved['path'],map_location='cpu',weights_only=True)
    need(train.checkpoint_proof(checked)==proof and core.state_sha(checked)==core.state_sha(value),'FULL10_DISK_PARITY')
    need(old.cuda_state(model)==before and old._qualification_outside(model)==outside,'CHECKPOINT_NONMUTATION')
    receipt={'plan':origin,'checkpoint':saved,'proof':proof,'cursor':cursor,'outside':outside,
             'cursor_semantics':'selected_qualification_batch_count_not_scientific_TRAIN_prefix'if trajectory['schedule']['qualification_batch_order']else'complete_consecutive_TRAIN_prefix',
             'selected_canonical_batches':trajectory['schedule']['qualification_batch_order'],
             'parent_process':core.checkpoint_process_identity()}
    if 'training_order_identity'in trajectory['schedule']:
        receipt['consumed_canonical_batches']=trajectory['schedule']['canonical_batch_order'][:cursor]
        if not trajectory['schedule']['qualification_batch_order']:receipt['cursor_semantics']='complete_declared_reverse_TRAIN_visit_prefix'
    if fixed_prefix is not None:receipt.update(cursor_semantics='complete_declared_fixed_permutation_TRAIN_visit_prefix',consumed_canonical_batches=fixed_prefix)
    if trajectory['model_function'] == 'native_m5_price_fact_full_day':
        from gx1.contracts import native_m5_price_fact_batch_order_v1 as order
        schedule = trajectory['schedule']
        if schedule['scope'] == order.ORDER_SCOPE:
            visits = order.require_calendar_batch_order(schedule['training_order_identity'])
            prefix = visits[:cursor]
            need(schedule['canonical_batch_order'] == visits and len(steps) == cursor
                 and [item['canonical_batch'] for item in steps] == prefix, 'PRICE_ORDER_EXACT_CHECKPOINT_PREFIX')
            receipt.update(cursor_semantics=order.ORDER_CURSOR_SEMANTICS, consumed_canonical_batches=prefix)
    if 'whole_five_tf_side_replay' in trajectory:
        need(value['position'].get('scoped_replay_terminal') == 1
             and value['position'].get('next_batch_in_pass') == -1, 'EXACT_SCOPED_REPLAY_ENDPOINT')
        receipt.update(cursor_semantics='complete_bounded_five_TF_TRAIN_replay_endpoint',
                       consumed_canonical_batches=[item['canonical_batch'] for item in steps])
    ref=base.publish_json(root,name+'_RECEIPT.json',receipt)
    for key in('checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips'):_count(counts,key)
    return {'checkpoint':saved,'receipt':ref,'receipt_document':receipt}


def execute(plan,binding,root,docs,counts):
    import torch
    from gx1.models import native_m5_horizon_path_mean_v1 as means
    from gx1.audit import qualify_native_m5_full_gc_direction_v1 as core
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import native_m5_full_direction_study_v1 as old
    ctx=_context(plan,docs,counts);runtime=core.future_cuda_seed_and_runtime(plan)
    model=means.build_model(input_normalization=ctx['normalization'],input_binding=ctx['input_binding'],
        architecture=plan['architecture'],task_contract=docs['task_contract'],
        target_certificate=docs['target_certificate'],fit_statistics=docs['fit_statistics'],device=torch.device('cuda:0'))
    _count(counts,'model_constructions')
    need(model.research_objective==plan['metadata']['model_contract'],'FRESH_H48_MODEL_IDENTITY')
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER',
        'model_contract':model.research_objective,'factory_state':old.cuda_state(model),
        'outside':old._qualification_outside(model),'optimizer_parameter_names':[n for n,_ in model.trainable_named_parameters()]}
    role=plan['role']
    if role=='initial':
        readout=_readout(model,ctx,counts,root,'INITIAL_PREDICTIONS',initial=True)
        capsule={'schema_version':SCHEMA+'_factory_checkpoint','plan':binding,
            'model_function':execution.MODEL_FUNCTION,'model_contract':model.research_objective,
            'model_state':model.state_dict(),'rng_state':core.training_rng(),'named_modes':factory['factory_state']['modes'],
            'optimizer_parameter_names':factory['optimizer_parameter_names'],'optimizer_state':None,
            'scheduler_state':None,'optimizer_updates':0,'authority':factory['authority']}
        saved=core.publish_checkpoint(root/'INITIAL.pt',capsule)
        checked=torch.load(saved['path'],map_location='cpu',weights_only=True)
        need(core.state_sha(checked)==core.state_sha(capsule),'OWN_INITIAL_CAPSULE_DISK_TREE')
        model.load_state_dict(checked['model_state'],strict=True)
        need(old.cuda_state(model)==factory['factory_state']and old._qualification_outside(model)==factory['outside'],'INITIAL_FRESH_STATE_BOOKENDS')
        for key in('checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_roundtrips','model_restores'):_count(counts,key)
        return {'factory':factory,'initial_checkpoint':saved,'readout':readout,'old_weights_loaded':False,
                'training_performed':False,'runtime':runtime}
    need(factory==docs['initial_result']['factory'],'FRESH_FACTORY_MATCHES_OWN_H48_INITIAL')
    optimizer=torch.optim.AdamW(model.trainable_parameters(),**plan['recipe']['optimizer']);_count(counts,'optimizer_constructions')
    if role=='scientific':_count(counts,'model_fits')
    model.train(True);outside=old._qualification_outside(model);trajectory=_trajectory(plan,binding,model,ctx)
    origin=binding;start=0;steps=[];scores={'INITIAL':plan['inputs']['initial_result']};checkpoints={};restored=None
    if role=='cold':
        warm=docs['restore_plan'];receipt=docs['restore_receipt'];reference=docs['reference_receipt']
        need(warm['role']=='warm'and receipt['plan']==reference['plan']==plan['inputs']['restore_plan']
             and receipt['checkpoint']==plan['inputs']['restore_checkpoint']
             and docs['restore_terminal']['status']=='COMPLETE','OWN_WARM_RESTORE_LINEAGE')
        core.require_checkpoint_parent_stopped(receipt['parent_process'])
        need(base.ref(plan['inputs']['restore_checkpoint']['path'])==plan['inputs']['restore_checkpoint'],'COLD_CHECKPOINT_BEFORE')
        checkpoint=torch.load(plan['inputs']['restore_checkpoint']['path'],map_location='cpu',weights_only=True);_count(counts,'checkpoint_loads')
        origin=plan['inputs']['restore_plan']
        train.strict_restore(model,optimizer,checkpoint,trajectory=trajectory,original_plan_ref=origin,
            expected_cursor=1,current_runtime=plan['metadata']['runtime'],expected_state_proof=receipt['proof'],
            optimizer_parameter_names=trajectory['optimizer_parameter_names'])
        need(base.ref(plan['inputs']['restore_checkpoint']['path'])==plan['inputs']['restore_checkpoint'],'COLD_CHECKPOINT_AFTER_COPY')
        _count(counts,'model_restores');steps=copy.deepcopy(checkpoint['steps']);start=1;restored=receipt['proof']
    batches=plan['metadata']['train_batch_support']['batches'];maximum=2 if role in('warm','cold')else batches
    for logical in range(start,maximum):
        canonical=(trajectory['schedule']['canonical_batch_order'][logical]if execution.is_reverse(plan)else
                   [0,batches-1][logical]if role in('warm','cold')else logical)
        take=np.arange(canonical*96,min((canonical+1)*96,ctx['rows']),dtype=np.int64)
        record=step(model,optimizer,ctx,take,counts,logical=logical,canonical=canonical)
        record.update(issue_ns_sha256=base.digest(ctx['target']['issue_ns'][take]),
                      source_rows_sha256=base.digest(ctx['target']['source_rows'][take]))
        steps.append(record);need(old._qualification_outside(model)==outside,'OUTSIDE_STATE_IMMUTABLE')
        cursor=logical+1
        if role!='scientific'or cursor%plan['recipe']['checkpoint_every_logical_batches']==0 or cursor==maximum:
            name=('CURSOR001'if cursor==1 else'REFERENCE_CURSOR002'if role=='warm'else'REPLAYED_CURSOR002')if role!='scientific'else('FINAL'if cursor==maximum else'CURSOR')+str(cursor).zfill(6)
            checkpoints[name]=_checkpoint(model,optimizer,trajectory,origin,cursor,steps,scores,runtime,root,name,counts)
    report={'factory':factory,'trajectory':trajectory,'steps':steps,'checkpoints':checkpoints,
        'restored_full10_proof':restored,'runtime':runtime,'old_weights_loaded':False,
        'training_performed':counts['optimizer_updates']>0}
    if role=='warm':report['gradient_contact']=_gradient_probe(model,optimizer,ctx,counts)
    elif role=='cold':
        actual=checkpoints['REPLAYED_CURSOR002']['receipt_document'];reference=docs['reference_receipt']
        need(actual['proof']==reference['proof']and actual['outside']==reference['outside']
             and core.checkpoint_process_identity()!=docs['restore_receipt']['parent_process'],'OWN_H48_COLD_NEXT_STEP_FULL10_BITEXACT')
        report['cold_parity']={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True}
    else:
        train.release_phase_allocator_cache(model,optimizer,label='TRAIN_to_final_readout')
        report['TRAIN_FINAL']=_readout(model,ctx,counts,root,'TRAIN_FINAL',initial=False)
        report['one_epoch_completed']=True
    return report


def run(path,sha256,*,preflight=False):
    from gx1.contracts import gx1_capped_execution_v1 as guards
    need(type(_FIREWALL)is dict and _FIREWALL.get('denied_attempts')==0,'NAMED_FIREWALL_REQUIRED')
    bound=inspect(path,sha256,admitted=not preflight);plan=bound['plan_value'];root=Path(bound['output_root'])
    proof=guards.require_native_m5_horizon_path_execution(path,sha256,plan['role'],bound_metadata=bound,
        environ=dict(os.environ),argv=sys.argv,executable=sys.executable,cwd=str(Path.cwd()))
    if preflight:return {'status':'PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_MODEL','plan':bound['plan'],'execution':proof}
    root.mkdir();claim=base.publish_json(root,'CLAIM.json',{'plan':bound['plan'],'policy':bound['policy'],
        'pid':os.getpid(),'observed_utc':datetime.now(timezone.utc).isoformat(),'execution':proof})
    counts=dict.fromkeys(plan['limits'],0);guard=bound['payload_guard'];guard['enabled']=True
    def timeout(_s,_f):raise TimeoutError('H48_NATIVE_DEADLINE_CONSUMED_NO_AUTO_RELAUNCH')
    old_alarm=signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['execution']['internal_seconds']);started=time.monotonic()
    try:
        report=execute(plan,bound['plan'],root,bound['documents'],counts)
        need(counts==plan['limits'],'EXACT_WORK_COUNTS')
        need(base.ref(base.POLICY)==bound['policy'],'POLICY_BOOKEND');_source(plan)
        for key,ref in plan['inputs'].items():
            if Path(ref['path']).suffix=='.json'or key in('feature_archive','target_arrays','restore_checkpoint'):
                need(base.ref(ref['path'])==ref,'INPUT_BOOKEND:'+key)
        need(guard['physical_payload_opens']==plan['physical_io']['per_path_open_counts']
             and guard['denied_attempts']==_FIREWALL['denied_attempts']==0,'EXACT_PHYSICAL_IO')
        need({p.name for p in root.iterdir()}==set(plan['output_names'])-{'RESULT.json','TERMINAL.json'},'EXACT_OUTPUT_INVENTORY')
        result=base.publish_json(root,'RESULT.json',{'schema_version':_plan_schema(plan)+'_result','complete':True,
            'role':plan['role'],'plan':bound['plan'],'claim':claim,**report,'counts':counts,
            'elapsed_seconds':time.monotonic()-started,'execution':proof,'payload_guard':guard,
            'direction_io_firewall':_FIREWALL,'source_unchanged':True,'policy_unchanged':True,
            'all_input_bookends':True,'test_data_used':False,'SCORE_rows':0,
            'generalization_proven':False,'economic_edge_proven':False})
        terminal={'status':'COMPLETE','exit_code':0,'plan':bound['plan'],'claim':claim,'result':result,
                  'source_unchanged':True,'test_data_used':False}
        base.publish_json(root,'TERMINAL.json',terminal);return terminal
    except BaseException as exc:
        base.publish_json(root,'TERMINAL.json',{'status':'FAILED_CONSUMED','exit_code':1,'plan':bound['plan'],
            'claim':claim,'counts':counts,'error_type':type(exc).__name__,'error':str(exc),
            'source_unchanged':None,'test_data_used':False})
        raise
    finally:
        guard['enabled']=False;signal.alarm(0);signal.signal(signal.SIGALRM,old_alarm)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan-json',required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args();print(json.dumps(run(args.plan_json,args.plan_sha256,preflight=args.preflight),sort_keys=True))




def _fixed_first_side_checkpoint_prefix(trajectory,cursor,steps):
    identity=trajectory['schedule'].get('training_order_identity')
    if not(type(identity)is dict and identity.get('schema_version')=='gx1_native_m5_first_side_fixed_interior_B96_permutation_v1'):return None
    from gx1.contracts import native_m5_first_hit_opportunity_execution_v1 as first_side
    order=first_side.validate_first_side_order_identity(identity);schedule=trajectory['schedule']
    need(trajectory['model_function']==first_side.FIRST_SIDE_MODEL_FUNCTION and trajectory['schema_version']==first_side.FIRST_SIDE_SCHEMAS['training']+'_trajectory'and schedule['scope']==first_side.BATCH_ORDER_VISIT_SCOPE and schedule['qualification_batch_order']==[]and schedule['canonical_batch_order']==order and schedule['logical_batches']==3694 and type(cursor)is int and 0<cursor<=3694 and len(steps)==cursor,'FIRST_SIDE_FIXED_PERMUTATION_CHECKPOINT_IDENTITY')
    need(all(type(step['logical_index'])is int and step['logical_index']==i and type(step['canonical_batch'])is int and step['canonical_batch']==order[i]and step['rows']==(22 if order[i]==3693 else 96)and step['optimizer_update_applied']is True for i,step in enumerate(steps)),'FIRST_SIDE_FIXED_PERMUTATION_CONSUMED_PREFIX')
    return order[:cursor]

if __name__=='__main__':main()
