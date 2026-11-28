"""Own fresh candidate reference two-step and observer-on cold replay; not a fit."""
from pathlib import Path
import argparse,copy,hashlib,io,json,os,signal,subprocess,sys,time
REPO=Path(__file__).resolve().parents[2]
if str(REPO)not in sys.path:sys.path.insert(0,str(REPO))
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
_FIREWALL=install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_side_mean_initial_v1 as initial_owner
q=initial_owner.q;o=q.o;core=q.core;train=q.train;guard=q.guard;recovery=initial_owner.recovery;need=q.need;read=o.read;ref=o.ref;E=o.E
NAME='NATIVE_V3_M5_SIDE_MEAN_COLD_QUALIFICATION_20261128_001';STAGE=NAME.lower();LANES=('reference','cold')
PLANS={lane:REPO/'configs/research'/(NAME+'_'+lane.upper()+'.json')for lane in LANES};ROOTS={lane:Path('/home/andre2/GX1_RUNS')/(NAME+'_'+lane)for lane in LANES};SNAPS={lane:E/('V3_M5_SIDE_MEAN_COLD_'+lane.upper()+'_ADMITTED_POLICY_20261128_001.json')for lane in LANES}
DESIGN={'path':str(E/'V3_M5_SIDE_MEAN_COLD_QUALIFICATION_DESIGN_20261128_001.json'),'sha256':'1b10885407e98ea07f639c50524997b894d4cc0bdb6cdb0b319dbbfeb8bee714'}
INITIAL_FINAL_BACKUP={'path':str(E/'V3_M5_SIDE_MEAN_INITIAL_FINAL_BACKUP_20261128_001.json'),'sha256':'96885938c4fa33825479b83777a2b69b012e8362b38f89472b7c55dfdec0e799'}
ANCHOR='ca47a5014e68eac8372fbd9c7ec9884c5e7902b5';SELF='gx1/audit/native_future_state_m5_side_mean_cold_v1.py';TEST='tests/test_native_m5_side_mean_cold_v1.py';GUARD_TEST='tests/test_native_m5_side_mean_cold_guard_v1.py'
PROFILE='gx1_v3_m5_side_mean_cold_trainer20g_v1';STATUS_PREFLIGHT='PREFLIGHT_V3_M5_SIDE_MEAN_COLD_METADATA_ONLY';STATUS_COMPLETE={'reference':'COMPLETE_V3_M5_SIDE_MEAN_REFERENCE','cold':'COMPLETE_V3_M5_SIDE_MEAN_COLD'};PREFIX='m5_side_mean_cold_';merge_inputs=initial_owner.merge_inputs


def gate(binding,lane,admitted=False):
    need(lane in LANES,'M5_SIDE_MEAN_COLD_LANE');return {'status':'ADMITTED_EXACT_V3_M5_SIDE_MEAN_COLD_'+lane.upper()if admitted else'PREPARED_CLOSED_NOT_ADMITTED','plan':binding,'lane':lane,'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted,'remaining_invocations':int(admitted),'relaunch_allowed':False,'test_authorized':False,'spending_authorized':False}


def require_gate(value,binding,lane,admitted=False):
    expected=gate(binding,lane,admitted);need(type(value)is dict and type(value.get('remaining_invocations'))is int and all(type(value.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed','test_authorized','spending_authorized'))and all(value.get(k)==v for k,v in expected.items()),'M5_SIDE_MEAN_COLD_TYPED_GATE');return value


def validate_flags(policy,admitted):
    train.validate_training_flags(policy,main=False,admitted=admitted);need(policy.get('exit_training_and_evaluation_this_wave')is False,'M5_SIDE_MEAN_COLD_EXIT_CLOSED')


def snapshot(binding,lane,pref):
    sr=ref(SNAPS[lane]);policy=read(sr);need(pref=={'path':str(o.POLICY),'sha256':sr['sha256']},'M5_SIDE_MEAN_COLD_EXACT_SNAPSHOT');validate_flags(policy,True);parent=policy[STAGE];need(parent['design']==DESIGN and parent['active_lane']==lane,'M5_SIDE_MEAN_COLD_SNAPSHOT_SCOPE');require_gate(parent['lane_gates'][lane],binding,lane,True);return sr


def operation_limits(lane):
    need(lane in LANES,'M5_SIDE_MEAN_COLD_LANE');return copy.deepcopy(read(DESIGN)['lanes'][lane]['limits'])


def require_backup(binding,required,owners=None):
    backup=read(binding);need(backup['separate_mac_disk']is backup['F_FULLFSYNC']is backup['independent_member_readback']is True,'M5_SIDE_MEAN_COLD_PHYSICAL_BACKUP');manifest=read(backup['manifest']);need(backup['manifest_sha256']==backup['manifest']['sha256']and backup['members_verified']==len(manifest['files']),'M5_SIDE_MEAN_COLD_BACKUP_MANIFEST');inventory={x['path']:x['sha256']for x in manifest['files']};need(len(inventory)==len(manifest['files'])and all(inventory.get(v['path'])==v['sha256']for v in required),'M5_SIDE_MEAN_COLD_BACKUP_COVERAGE')
    if owners is not None:need(all(inventory.get(str(REPO/name))==digest for name,digest in owners.items()),'M5_SIDE_MEAN_COLD_BACKUP_SOURCE_COVERAGE')
    return backup


def final_metadata():
    design=read(DESIGN);basis=design['basis'];parent=read(basis['accepted_INITIAL_plan']);result=read(basis['accepted_INITIAL_result']);terminal=read(basis['accepted_INITIAL_terminal']);acceptance=read(basis['INITIAL_acceptance']);review=read(basis['INITIAL_actual_review']);claim=read(result['claim']);receipt=read(basis['own_INITIAL_receipt']);cohort=read(basis['own_cohort_INITIAL_score']);full=read(basis['own_full_INITIAL_score']);value=initial_owner.candidate.candidate_metadata();policy=read(ref(o.POLICY));closed=policy[initial_owner.STAGE]
    need(design['experiment_id']==NAME and design['stage']==STAGE and result['status']=='COMPLETE_V3_M5_SIDE_MEAN_INITIAL'and result['error']is None and terminal['status']==acceptance['status']=='COMPLETE'and terminal['exit_code']==0 and terminal['result']==acceptance['result']==basis['accepted_INITIAL_result']and acceptance['terminal']==basis['accepted_INITIAL_terminal']and terminal['plan']==result['plan']==claim['plan']==acceptance['plan']==basis['accepted_INITIAL_plan']and terminal['claim']==acceptance['claim']==result['claim']and all(result['bookends'].values())and acceptance['all_bookends_pass']is acceptance['actual_process_gone']is True and review['status']=='PASS','M5_SIDE_MEAN_COLD_ACCEPTED_INITIAL')
    need(closed['status']=='CLOSED_CONSUMED_COMPLETE'and closed['remaining_invocations']==0 and all(closed.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed'))and closed['final_backup']==INITIAL_FINAL_BACKUP,'M5_SIDE_MEAN_COLD_INITIAL_CLOSED_BACKED_UP');report=result['report'];saved_state=read(report['state_invariants']);need(saved_state['status']=='PASS'and saved_state['before']==saved_state['after']and all(saved_state['checks'].values()),'M5_SIDE_MEAN_COLD_ACCEPTED_INITIAL_OUTSIDE_STATE');need(receipt==report['initial_reference']and report['initial_checkpoint']==basis['own_INITIAL_receipt']and receipt['checkpoint']==basis['own_INITIAL_checkpoint']and receipt['plan']==basis['accepted_INITIAL_plan']and receipt['initial_only']is True and receipt['optimizer_updates']==0 and receipt['training_objective']=='M5_side_mean'and receipt['model_contract_sha256']==parent['model_contract']['contract_sha256']and receipt['target_contract_sha256']==parent['physical_metadata']['target_contract']['contract_sha256'] and receipt['model_state_sha256']==design['candidate']['factory_model_state_sha256']and receipt['rng_sha256']==design['candidate']['factory_RNG_sha256']and cohort['phase']=='INITIAL'and cohort['rows']==20727 and report['cohort_initial']==basis['own_cohort_INITIAL_score']and report['initial']==basis['own_full_INITIAL_score']and full['rows']==354550,'M5_SIDE_MEAN_COLD_OWN_INITIAL_RECEIPT')
    need(value['model_contract']==parent['model_contract']==design['candidate']['model_contract']and value['physical_input_identity']==parent['physical_input_identity']==receipt['physical_input_identity']==design['candidate']['physical_input_identity']and value['recipe']==parent['training_recipe']==design['training_recipe']and value['schedule']==parent['schedule']and parent['training_objective']==value['training_objective']=='M5_side_mean'and parent['backbone_gradient_policy']is None,'M5_SIDE_MEAN_COLD_FRESH_CANDIDATE_IDENTITY')
    required=[basis[k]for k in('accepted_INITIAL_plan','accepted_INITIAL_result','accepted_INITIAL_terminal','own_INITIAL_checkpoint','own_INITIAL_receipt','own_cohort_INITIAL_score','own_full_INITIAL_score')]+[result['claim'],report['cohort_logits'],report['whole_TRAIN_logits']];backup=require_backup(INITIAL_FINAL_BACKUP,required,parent['source_owners']);need(backup['members_verified']==187 and len(parent['source_owners'])==107,'M5_SIDE_MEAN_COLD_INITIAL_BACKUP_187_SOURCE107');refs={PREFIX+'design':DESIGN,PREFIX+'initial_final_backup':INITIAL_FINAL_BACKUP,PREFIX+'initial_claim':result['claim'],PREFIX+'initial_policy_snapshot':claim['admitted_policy_snapshot'],PREFIX+'initial_state_invariants':report['state_invariants']};refs=merge_inputs(refs,{PREFIX+k:v for k,v in basis.items()});return {'candidate':value,'initial_plan':parent,'initial_result':result,'initial_terminal':terminal,'initial_receipt':receipt,'initial_score':cohort,'refs':refs,'backup':backup}


metadata=final_metadata


def technical_schedule(parent,design):
    old=parent['schedule'];prefix=design['technical_prefix'];need(old['contract_sha256']==prefix['original_first_pass_schedule_sha256']and old['logical_batches']==old['batches_per_pass']==216 and old['batch_rows']==96 and prefix['take_indices']==[0,1],'M5_SIDE_MEAN_COLD_PREFIX_OWNER');keys=('cohort_takes','logical_step_rows','cohort_take_state_sha256_by_logical_batch','update_flags')
    for key in keys:need(old[key][:2]==prefix[key],'M5_SIDE_MEAN_COLD_EXACT_PREFIX:'+key)
    schedule={k:copy.deepcopy(old[k])for k in('rows','batch_rows','batches_per_pass','drop_last','source_rows_sha256','issue_ns_sha256')};schedule.update({k:copy.deepcopy(old[k][:2])for k in keys});schedule.update(schema_version='gx1_v3_m5_side_mean_cold_prefix_schedule_v1',passes=1,logical_batches=2,optimizer_updates=2,skipped_batches=0,original_first_pass_schedule_sha256=old['contract_sha256'],original_take_indices=[0,1]);need(train.position(schedule,2)=={'logical_cursor':2,'completed_passes':0,'next_batch_in_pass':2,'optimizer_updates':2,'skipped_batches':0},'M5_SIDE_MEAN_COLD_NOT_FULL_PASS');return train.seal(schedule)


def technical_trajectory(parent,design,owners,runtime):
    return train.seal({'schema_version':'gx1_v3_m5_side_mean_cold_trajectory_v1','design':DESIGN,'initial_plan':design['basis']['accepted_INITIAL_plan'],'initial_receipt':design['basis']['own_INITIAL_receipt'],'initial_cohort_score':design['basis']['own_cohort_INITIAL_score'],'model_contract':parent['model_contract'],'physical_input_identity':parent['physical_input_identity'],'training_objective':'M5_side_mean','recipe':parent['training_recipe'],'schedule':technical_schedule(parent,design),'runtime_compatibility':{k:copy.deepcopy(runtime[k])for k in('gpu','library_versions')},'source_owners':owners,'technical_weights_never_initializer':True})


def closed_reference():
    binding=ref(PLANS['reference']);terminal_ref=ref(ROOTS['reference']/'TERMINAL.json');terminal=read(terminal_ref);result_ref=terminal['result'];result=read(result_ref);claim=read(result['claim']);plan=read(binding);gate_value=read(ref(o.POLICY))[STAGE]['lane_gates']['reference'];need(result['status']==STATUS_COMPLETE['reference']and result['error']is None and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and result['plan']==terminal['plan']==claim['plan']==binding and terminal['claim']==result['claim']and all(result['bookends'].values())and gate_value['status']=='CLOSED_CONSUMED_COMPLETE'and gate_value['remaining_invocations']==0 and all(gate_value.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','relaunch_allowed')),'M5_SIDE_MEAN_COLD_REFERENCE_CLOSED');core.future_cpu_parent_stopped(claim['process_identity']);receipts={k:read(result['report']['checkpoint_receipts'][k])for k in('1','2')}
    for k,item in receipts.items():need(item['original_plan']==item['execution_plan']==binding and item['producer_lane']=='reference'and item['logical_cursor']==item['optimizer_updates']==int(k)and item['trajectory_sha256']==plan['metadata']['trajectory']['contract_sha256']and len(item['proof'])==10,'M5_SIDE_MEAN_COLD_AUTHENTIC_REFERENCE_RECEIPT')
    final_backup=gate_value['final_backup'];required=[binding,result_ref,terminal_ref,result['claim'],*[result['report']['checkpoint_receipts'][k]for k in('1','2')],*[receipts[k]['checkpoint']for k in('1','2')]];require_backup(final_backup,required,plan['source_owners']);return {'plan':binding,'result':result_ref,'terminal':terminal_ref,'claim':result['claim'],'admitted_policy_snapshot':claim['admitted_policy_snapshot'],'value':result,'plan_value':plan,'receipts':receipts,'final_backup':final_backup}


def build_plan(lane,runtime,source_commit=None):
    need(lane in LANES,'M5_SIDE_MEAN_COLD_LANE');value=final_metadata();parent=value['initial_plan'];design=read(DESIGN);head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip();need(source_commit in(None,head)and runtime['source_commit']==head,'M5_SIDE_MEAN_COLD_FROZEN_HEAD_RUNTIME');core.future_cuda_require_runtime(runtime);train.runtime_compatible({k:parent['metadata']['runtime'][k]for k in('gpu','library_versions')},runtime);owners={}
    for name,digest in parent['source_owners'].items():
        current=ref(REPO/name)['sha256'];need(name in o.GUARDS or current==digest,'M5_SIDE_MEAN_COLD_UNCHANGED_SOURCE:'+name);owners[name]=current
    owners.update({n:ref(REPO/n)['sha256']for n in(SELF,TEST,GUARD_TEST)});old={n:hashlib.sha256(subprocess.check_output(['git','show',ANCHOR+':'+n],cwd=REPO)).hexdigest()for n in o.GUARDS};bridge=guard.native_v3_m5_side_mean_cold_guard_source_bridge(old,producer_commit=ANCHOR);trajectory=technical_trajectory(parent,design,owners,runtime);extra=value['refs'];parents={};reference=None
    if lane=='cold':
        reference=closed_reference();rplan=reference['plan_value'];need(rplan['source_commit']==head and rplan['source_owners']==owners and rplan['metadata']['trajectory']==trajectory and rplan['design']==DESIGN,'M5_SIDE_MEAN_COLD_FROZEN_REFERENCE_GENERATION');trajectory=copy.deepcopy(rplan['metadata']['trajectory']);parents={'reference':{k:reference[k]for k in('plan','result','terminal','claim','admitted_policy_snapshot')}};extra=merge_inputs(extra,{PREFIX+'reference_'+k:reference[k]for k in parents['reference']});extra=merge_inputs(extra,{PREFIX+'reference_cursor'+k+'_receipt':reference['value']['report']['checkpoint_receipts'][k]for k in('1','2')});extra=merge_inputs(extra,{PREFIX+'reference_checkpoint':reference['receipts']['1']['checkpoint'],PREFIX+'reference_final_backup':reference['final_backup']})
    inputs=merge_inputs(parent['inputs'],extra);roles=sorted(k for k,v in inputs.items()if Path(v['path']).suffix not in('.npz','.npy','.pt','.pth','.parquet','.safetensors','.pkl','.pickle','.joblib'));physical=copy.deepcopy(parent['physical_metadata']);physical['runtime']=copy.deepcopy(runtime)
    plan={'schema_version':'gx1_native_v3_m5_side_mean_cold_plan_v1','stage':STAGE,'lane':lane,'source_commit':head,'source_owners':owners,'source_reference_plan':design['basis']['accepted_INITIAL_plan'],'guard_source_bridge':bridge,'design':DESIGN,'output_root':str(ROOTS[lane]),'metadata':{'initial_plan':design['basis']['accepted_INITIAL_plan'],'initial_receipt':value['initial_receipt'],'trajectory':trajectory,'runtime':copy.deepcopy(runtime),'target_contract':physical['target_contract']},'physical_metadata':physical,'initial_plan':design['basis']['accepted_INITIAL_plan'],'initial_receipt':design['basis']['own_INITIAL_receipt'],'initial_checkpoint':design['basis']['own_INITIAL_checkpoint'],'initial_reference':value['initial_receipt'],'initial_score':design['basis']['own_cohort_INITIAL_score'],'initial_final_backup':INITIAL_FINAL_BACKUP,'training_objective':'M5_side_mean','training_objective_contract':parent['training_objective_contract'],'legacy_prior_and_score_objective_contract':parent['legacy_prior_and_score_objective_contract'],'model_contract':parent['model_contract'],'physical_input_identity':parent['physical_input_identity'],'backbone_gradient_policy':None,'recipe':copy.deepcopy(parent['training_recipe']),'schedule':trajectory['schedule'],'selection':parent['selection'],'inputs':inputs,'metadata_input_roles':roles,'payload_stat':{k:{'size':Path(v['path']).stat().st_size,'mtime_ns':Path(v['path']).stat().st_mtime_ns}for k,v in inputs.items()if k not in roles},'parents':parents,'starting_cursor':0 if lane=='reference'else 1,'ending_cursor':2,'checkpoint_cursors':[1,2]if lane=='reference'else[2],'observer_enabled':lane=='cold','technical_weights_never_initializer':True,'limits':operation_limits(lane),'execution':guard._native_v3_development_execution('warm'),'execution_profile':PROFILE}
    if reference is not None:plan.update(reference_plan=reference['plan'],reference_cursor1_receipt=reference['value']['report']['checkpoint_receipts']['1'],reference_cursor2_receipt=reference['value']['report']['checkpoint_receipts']['2'],reference_final_backup=reference['final_backup'])
    return plan


def outside_state(model):
    persistent=set(model.state_dict());return {'named_modes':{n:m.training for n,m in model.named_modules()},'buffers_sha256':core.state_sha({n:b for n,b in model.named_buffers()}),'nonpersistent_buffer_names':sorted(n for n,_ in model.named_buffers()if n not in persistent),'nonpersistent_buffers_sha256':core.state_sha({n:b for n,b in model.named_buffers()if n not in persistent}),'parameter_names_sha256':core.state_sha([n for n,_ in model.named_parameters()]),'grad_none':all(p.grad is None for p in model.parameters())}


def require_outside(before,after):
    checks={k:before[k]==after[k]for k in before};checks.update(grad_none=before['grad_none']and after['grad_none'],all_named_modes_TRAIN=all(type(v)is bool and v is True for v in after['named_modes'].values()));need(all(checks.values()),'M5_SIDE_MEAN_COLD_OUTSIDE_FULL10_MUTATION');return checks


def physical(plan,binding,root,live):
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    from gx1.audit.native_future_state_step_observer_v1 import NativeFutureStateStepObserver
    lane=plan['lane'];accepted=read(plan['initial_plan']);original=read(accepted['metadata']['original_plan'])['metadata']['original'];context=o.development_nn_context(original);need(context['truth_sha256']==read(plan['initial_score'])['truth_sha256']and context['input_binding']==plan['physical_metadata']['input_binding']and context['target_contract']==plan['metadata']['target_contract'],'M5_SIDE_MEAN_COLD_PHYSICAL_CONTEXT');proxy={'schedule':plan['schedule'],'metadata':{'original':original},'initial_reuse':{'truth_sha256':context['truth_sha256']}};stream=o.issue_mix_actual_stream(context,proxy);stream_ref=o.development_publish(root,'STREAM_BINDING.json',stream);counts=dict.fromkeys(plan['limits'],0);counts['feature_cache_payload_loads']=counts['target_archive_loads']=1;counts['truth_fields_decoded']=14;core.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}})
    model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean');counts['model_constructions']=1;initial=plan['initial_reference'];fresh=outside_state(model);need(model.research_objective==plan['model_contract']and core.state_sha(model.state_dict())==initial['model_state_sha256']and core.state_sha(core.training_rng())==initial['rng_sha256']and len(fresh['named_modes'])==625 and len(fresh['nonpersistent_buffer_names'])==60,'M5_SIDE_MEAN_COLD_OWN_FRESH_INITIAL');require_outside(fresh,fresh);saved_initial=read(plan['inputs'][PREFIX+'initial_state_invariants'])['before'];need(all(fresh[k]==saved_initial[k]for k in('named_modes','nonpersistent_buffer_names','nonpersistent_buffers_sha256','parameter_names_sha256','grad_none')),'M5_SIDE_MEAN_COLD_FRESH_OUTSIDE_EQUALS_OWN_INITIAL');optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']=1;need(not optimizer.state and core.state_sha(core.training_rng())==initial['rng_sha256'],'M5_SIDE_MEAN_COLD_FRESH_ADAMW');steps=[];scores={'INITIAL':plan['initial_score']};trajectory=plan['metadata']['trajectory'];producer=binding if lane=='reference'else plan['reference_plan'];receipts={};boundaries=[];restored=None
    def make(cursor):return train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=producer,lane=lane,cursor=cursor,steps=copy.deepcopy(steps),scores=copy.deepcopy(scores),producer_runtime=live)
    if lane=='cold':
        receipt=read(plan['reference_cursor1_receipt']);cp_ref=receipt['checkpoint'];need(cp_ref==plan['inputs'][PREFIX+'reference_checkpoint']and ref(cp_ref['path'])==cp_ref,'M5_SIDE_MEAN_COLD_ONLY_OWN_C1');cp=torch.load(cp_ref['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']=1;need(cp['producer']=={'original_plan':producer,'lane':'reference','runtime':receipt['producer_runtime']}and cp['scores']==scores and train.checkpoint_proof(cp)==receipt['proof']and cp['steps'][0]['issue_mix_binding']==o.issue_mix_step_binding(plan['schedule'],stream,0),'M5_SIDE_MEAN_COLD_AUTHENTIC_C1_BEFORE_COPY');train.strict_restore(model,optimizer,cp,trajectory=trajectory,original_plan_ref=producer,expected_cursor=1,current_runtime=live,expected_state_proof=receipt['proof']);counts['model_restores']=1;steps=copy.deepcopy(cp['steps']);scores=copy.deepcopy(cp['scores']);del cp;restored=train.checkpoint_proof(make(1));need(restored==receipt['proof'],'M5_SIDE_MEAN_COLD_C1_ALL10_AFTER_RESTORE');require_outside(fresh,outside_state(model))
    observer=NativeFutureStateStepObserver()if lane=='cold'else None
    def counter(key):
        def hook(*_):counts[key]+=1;need(counts[key]<=plan['limits'][key],'M5_SIDE_MEAN_COLD_FORWARD_BOUND')
        return hook
    hooks=[model.register_forward_pre_hook(counter('model_forwards')),model.backbone.register_forward_pre_hook(counter('backbone_forwards')),model.readout.register_forward_pre_hook(counter('readout_forwards'))];completed=False;full_proof=None;state_ref=None
    try:
        for index in range(plan['starting_cursor'],2):
            before=outside_state(model);require_outside(fresh,before);rng_before=core.state_sha(core.training_rng());record=core.future_cuda_step(model,optimizer,o.adapter.packet(context,o.np.asarray(plan['schedule']['cohort_takes'][index],o.np.int64)),plan,counts,index,observer=observer);record['skip_update']=False;record['issue_mix_binding']=o.issue_mix_step_binding(plan['schedule'],stream,index);steps.append(record);after=outside_state(model);checks=require_outside(fresh,after);need(core.state_sha(core.training_rng())!=rng_before,'M5_SIDE_MEAN_COLD_ACTUAL_TRAIN_RNG_ADVANCE')
            if index==1:need(record['backbone_data_gradient_l2']>0,'M5_SIDE_MEAN_COLD_SECOND_STEP_BODY_GRADIENT')
            checkpoint=make(index+1);proof=train.checkpoint_proof(checkpoint)
            if lane=='cold':require_replay_proof(proof,read(plan['reference_cursor2_receipt'])['proof'])
            filename=('CURSOR%03d.pt'%(index+1))if lane=='reference'else'REPLAYED_CURSOR002.pt';receipts[str(index+1)]=o.development_checkpoint(root,filename,checkpoint,counts,binding);need(train.checkpoint_proof(make(index+1))==proof,'M5_SIDE_MEAN_COLD_CHECKPOINT_PUBLICATION_NONMUTATION');boundaries.append({'logical_index':index,'before':before,'after':after,'outside_checks':checks,'RNG_before':rng_before,'RNG_after':proof['rng_state'],'full10_proof':proof,'checkpoint_receipt':receipts[str(index+1)]});del checkpoint
        observations=[]if observer is None else observer.reports;counts['observer_records']=len(observations);obs_ref=o.development_publish(root,'OBSERVATIONS.json',{'observer_enabled':observer is not None,'reports':observations,'technical_only':True,'training_objective':'M5_side_mean','new_candidate':False});full_proof=train.checkpoint_proof(make(2));need(counts==plan['limits']and torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'M5_SIDE_MEAN_COLD_EXACT_COUNTS_VRAM');completed=True
    finally:
        for hook in hooks:hook.remove()
        final=outside_state(model);checks={k:fresh[k]==final[k]for k in fresh};checks.update(completed=completed,grad_none=final['grad_none'],all_step_outside_checks=len(boundaries)==2-plan['starting_cursor']and all(all(x['outside_checks'].values())for x in boundaries));passed=all(checks.values());state_ref=o.development_publish(root,'STATE_INVARIANTS.json',{'status':'PASS'if passed else'FAILED_CONSUMED','fresh':fresh,'final':final,'checks':checks,'step_boundaries':boundaries,'restored_C1_full10_proof':restored,'final_full10_proof':full_proof,'counts':dict(counts),'model_optimizer_RNG_reloaded_as_cleanup':False});need(passed,'M5_SIDE_MEAN_COLD_FINAL_STATE')
    return {'counts':counts,'checkpoint_receipts':receipts,'full_cursor2_proof':full_proof,'observations':obs_ref,'state_invariants':state_ref,'stream_binding':stream_ref,'initial_reference':initial,'starting_cursor':plan['starting_cursor'],'ending_cursor':2,'all10_proofs_equal':lane=='cold','cold_replay_bit_exact':lane=='cold','observer_off_on_all10_equal':lane=='cold','technical_weights_never_initializer':True,'new_candidate':False,'candidate_learning':'NOT_MEASURED','later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}



def require_replay_proof(actual,expected):
    train.require_recovery_checkpoint_proof(actual);train.require_recovery_checkpoint_proof(expected);need(actual==expected,'M5_SIDE_MEAN_COLD_C2_ALL10_BEFORE_WRITE');return actual


def checked_checkpoint_load(loader,allowed,file,*args,**kwargs):
    need(kwargs.get('weights_only')is True and (isinstance(file,io.BytesIO)or isinstance(file,(str,os.PathLike))and str(Path(file).resolve())in allowed),'M5_SIDE_MEAN_COLD_CHECKPOINT_DECODE_FORBIDDEN');return loader(file,*args,**kwargs)


def checked_numpy_load(loader,allowed,file,*args,**kwargs):
    need(kwargs.get('allow_pickle')is False and isinstance(file,(str,os.PathLike))and str(Path(file).resolve())in allowed,'M5_SIDE_MEAN_COLD_NPZ_DECODE_FORBIDDEN');return loader(file,*args,**kwargs)


def payload_allowlist(plan,root):
    allowed={str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')};allowed.update(str((root/name).resolve())for name in(('CURSOR001.pt','CURSOR002.pt')if plan['lane']=='reference'else('REPLAYED_CURSOR002.pt',)))
    if plan['lane']=='cold':allowed.add(str(Path(plan['inputs'][PREFIX+'reference_checkpoint']['path']).resolve()))
    return allowed


def hash_allowlist(plan,root):
    return payload_allowlist(plan,root)|{str(Path(v['path']).resolve())for v in plan['inputs'].values()}


def inspect(sha,lane,admitted=False):
    bound=guard._native_v3_m5_side_mean_cold_bound_plan(sha,lane=lane);binding=bound['plan'];plan=read(binding);need(plan==build_plan(lane,plan['metadata']['runtime'],plan['source_commit']),'M5_SIDE_MEAN_COLD_EXACT_PLAN');o.recovery_check_inputs(plan);pref=ref(o.POLICY);policy=read(pref);validate_flags(policy,admitted);parent=policy[STAGE];need(parent['design']==DESIGN and parent.get('active_lane')==(lane if admitted else None),'M5_SIDE_MEAN_COLD_PARENT_SCOPE');require_gate(parent['lane_gates'][lane],binding,lane,admitted);need(not ROOTS[lane].exists()and not ROOTS[lane].is_symlink(),'M5_SIDE_MEAN_COLD_FRESH_ROOT');live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    if admitted:snapshot(binding,lane,pref)
    return plan,binding,pref,live


def bookends(plan,binding,pref,boots):
    lane=plan['lane'];observed=recovery.observe_boots();checks={'plan':lambda:ref(PLANS[lane])==binding,'sources':lambda:all(ref(REPO/n)['sha256']==v for n,v in plan['source_owners'].items()),'inputs':lambda:all(ref(v['path'])==v for v in plan['inputs'].values())and snapshot(binding,lane,pref)['sha256']==pref['sha256'],'policy':lambda:ref(o.POLICY)==pref,'boots':lambda:recovery.boot_matches(boots,observed),'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit']};book={};errors={}
    for name,check in checks.items():
        try:book[name]=bool(check())
        except BaseException as exc:book[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:2400]}
    return book,{'claimed_boots':boots,'boot_observation':observed,'check_errors':errors}


def run(sha,lane):
    execution=guard.require_native_v3_m5_side_mean_cold_execution(plan_sha256=sha,lane=lane);plan,binding,pref,live=inspect(sha,lane,True);live=json.loads(json.dumps(live,allow_nan=False));root=ROOTS[lane];root.mkdir(exist_ok=False);boots={k:live[k]for k in('physical_windows_boot_id','wsl_boot_id')};started=time.monotonic();claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':NAME,'lane':lane,'policy_at_claim':pref,'admitted_policy_snapshot':snapshot(binding,lane,pref),'execution':execution,'boots':boots,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False});report=None;error=None
    def stop(*_):raise TimeoutError('M5_SIDE_MEAN_COLD_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        import torch;allowed=payload_allowlist(plan,root);cp_allowed={p for p in allowed if Path(p).suffix=='.pt'};npz_allowed={str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')};old_load=torch.load;old_np_load=o.np.load;torch.load=lambda file,*a,**kw:checked_checkpoint_load(old_load,cp_allowed,file,*a,**kw);o.np.load=lambda file,*a,**kw:checked_numpy_load(old_np_load,npz_allowed,file,*a,**kw);hash_allowed=hash_allowlist(plan,root);sys.addaudithook(lambda e,a:o.development_io_audit(hash_allowed,e,a));o.recovery_check_inputs(plan,physical=True);report=physical(plan,binding,root,live);need(core.common.firewall_state()['denied_attempts']==0,'M5_SIDE_MEAN_COLD_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);book,evidence=bookends(plan,binding,pref,boots);error=error or(None if all(book.values())else'M5_SIDE_MEAN_COLD_BOOKEND_FAILED');extra={'state_invariants':ref(root/'STATE_INVARIANTS.json')}if(root/'STATE_INVARIANTS.json').is_file()else{};rr=o.development_publish(root,'RESULT.json',{'status':STATUS_COMPLETE[lane]if error is None else'FAILED_CONSUMED','plan':binding,'run_id':NAME,'lane':lane,'claim':claim,'report':report,'error':error,'bookends':book,'bookend_evidence':evidence,'elapsed_seconds':time.monotonic()-started,'technical_weights_never_initializer':True,'test_data_used':False,'candidate_learning':'NOT_MEASURED','later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN',**extra});tr=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':rr,'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error:raise RuntimeError(error)
    return {'result':rr,'terminal':tr}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--v3-m5-side-mean-cold-plan-sha256',required=True);parser.add_argument('--lane',choices=LANES,required=True);parser.add_argument('--preflight',action='store_true');args=parser.parse_args();sha=args.v3_m5_side_mean_cold_plan_sha256;lane=args.lane;need(sys.argv[1:]==['--v3-m5-side-mean-cold-plan-sha256',sha,'--lane',lane]+(['--preflight']if args.preflight else[]),'M5_SIDE_MEAN_COLD_EXACT_CLI')
    if args.preflight:
        guard.require_native_v3_m5_side_mean_cold_execution(plan_sha256=sha,lane=lane);plan,binding,pref,live=inspect(sha,lane,False);import torch;need(not torch.cuda.is_initialized(),'M5_SIDE_MEAN_COLD_PREFLIGHT_NO_CUDA');print(json.dumps({'status':STATUS_PREFLIGHT,'lane':lane,'plan':binding,'policy':pref,'physical_input_identity':plan['physical_input_identity'],'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':ROOTS[lane].exists()}))
    else:print(json.dumps(run(sha,lane),sort_keys=True))

if __name__=='__main__':main()
