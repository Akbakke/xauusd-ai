"""One source-fixed current-function efficiency diagnostic; never a learning warmstart."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

if __name__ == '__main__':
    from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
    install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import qualify_native_m5_full_gc_direction_v1 as c

REPO=c.REPO
POLICY=c.POLICY
STAGE='native_future_state_throughput_20261121_003'
PARENT='native_future_state_train_readiness_20261121_001'
GATE='throughput_003'
PLAN=REPO/'configs/research/NATIVE_FUTURE_STATE_THROUGHPUT_20261121_003.json'
ROOT=Path('/home/andre2/GX1_RUNS/NATIVE_FUTURE_STATE_THROUGHPUT_20261121_003')
INITIAL=Path('/home/andre2/GX1_RUNS/NATIVE_M5_FUTURE_STATE_CUDA_INITIAL_20261121_001')
DONOR=Path('/home/andre2/GX1_RUNS/NATIVE_M5_FUTURE_STATE_CUDA_MECHANICS_20261121_001/continuous')
PRODUCER_COMMIT='c1cd096cfde51719bb1ba5bbd9036864526081df'
GUARD_PATHS=('scripts/gx1_capped_run.sh','gx1/contracts/gx1_capped_execution_v1.py')
SOURCE_PATHS=tuple(dict.fromkeys((*c.FUTURE_CUDA_SOURCE_PATHS,
    'gx1/audit/measure_native_future_state_throughput_v1.py','tests/test_native_future_state_throughput_v1.py',
    'tests/test_gx1_capped_execution.py','tests/test_gx1_capped_run_native_year_contract.py',
    'gx1/audit/native_future_state_training_v1.py','tests/test_native_future_state_training_v1.py')))
FIXED_INPUTS={
    'initial_result':{'path':str(INITIAL/'RESULT.json'),'sha256':'a1b7716abc27047eaf3d940f83474159ce05abf61396e037690c62529720c1e1'},
    'initial_terminal':{'path':str(INITIAL/'TERMINAL.json'),'sha256':'1a6372bb1356a32eebdeb3d1b0956bd40633d66839de30eabe52afef2ec97419'},
    'mechanics_result':{'path':str(DONOR/'RESULT.json'),'sha256':'f5093b4ddc186747885ed155c63a2c44abbeaf4fdbd8cf58af2f96492825b2e8'},
    'mechanics_terminal':{'path':str(DONOR/'TERMINAL.json'),'sha256':'758e475bdfa83f9a9ef0b426c042916db5b2ae4f8139348702395cb36a7a6b52'}}
EXECUTION=c.future_cuda_execution('mechanics')
LIMITS={'model_constructions':1,'optimizer_constructions':1,'checkpoint_loads':1,'model_state_restores':1,
    'model_forwards':50,'backbone_forwards':50,'backward_calls':32,'autograd_calls':0,
    'gradient_clip_calls':22,'optimizer_steps':0,'normalization_fits':0,'prior_fits':0,
    'feature_cache_payload_loads':1,'target_archive_loads':1,'truth_fields_decoded':12,
    'measurement_writes':11,'allocator_boundary_calls':14,'CONTROL_rows_scored':0,'TEST_rows':0}
TRAIN_ORDER=(64,96,96,64)
EVAL_ORDER=(64,256,256,64)


def need(ok,reason):
    if not bool(ok):raise ValueError('FUTURE_THROUGHPUT_'+reason)


def read(binding):
    return c.future_cpu_read(binding)


def source_inventory(owners):
    need(type(owners)is dict and set(owners)==set(SOURCE_PATHS),'SOURCE_SET')
    for name,digest in owners.items():
        need(type(name)is str,'SOURCE_SCHEMA');path=Path(name)
        need(type(name)is str and not path.is_absolute()and '..'not in path.parts and str(path)==name
            and path.suffix in('.py','.sh')and type(digest)is str and len(digest)==64
            and all(x in '0123456789abcdef'for x in digest),'SOURCE_SCHEMA')
        actual=REPO/path
        need(actual.is_file()and not actual.is_symlink()and actual.resolve()==actual,'SOURCE_FILE')


def source_bridge(owners):
    from gx1.contracts.gx1_capped_execution_v1 import native_future_state_guard_source_bridge
    c.future_cuda_source_inventory(owners)
    need(len(owners)==58,'OLD58_INVENTORY')
    for name,digest in owners.items():
        if name not in GUARD_PATHS:need(c.sha(REPO/name)==digest,'UNCHANGED_OLD_OWNER:'+name)
    bridge=native_future_state_guard_source_bridge(owners,producer_commit=PRODUCER_COMMIT)
    return {'unchanged_owners':56,'guard_bridge':bridge,'producer_commit':PRODUCER_COMMIT}


def metadata(inputs):
    need(type(inputs)is dict and set(inputs)==set(FIXED_INPUTS)|{'runtime_proof'}
        and all(inputs[k]==v for k,v in FIXED_INPUTS.items()),'INPUT_ROLES')
    initial,_=c.future_cuda_complete(inputs['initial_result'],inputs['initial_terminal'],
        'COMPLETE_NATIVE_FUTURE_STATE_CUDA_INITIAL')
    donor,_=c.future_cuda_complete(inputs['mechanics_result'],inputs['mechanics_terminal'],
        'COMPLETE_NATIVE_FUTURE_STATE_CUDA_MECHANICS')
    ip=read(initial['plan']);dp=read(donor['plan'])
    # The authenticated old inventory is checked before hashing its named paths.
    c.future_cuda_source_inventory(ip['source_owners']);c.future_cuda_source_inventory(dp['source_owners'])
    need(ip['source_owners']==dp['source_owners']and ip['source_base_commit']==dp['source_base_commit']==PRODUCER_COMMIT,
        'DONOR_INITIAL_SOURCE')
    bridge=source_bridge(ip['source_owners'])
    a,b=initial['report'],donor['report']
    need(ip['backbone_gradient_policy']is dp['backbone_gradient_policy']is None
        and ip['metadata']==dp['metadata']and a['whole_TRAIN_initialbaseline_qualified']is True
        and a['initial']['rows']==354550 and a['initial']['initial_prior_exact']is True
        and a['counts']==c.FUTURE_CUDA_LIMITS['initial']and b['counts']==c.FUTURE_CUDA_LIMITS['continuous']
        and a['initial_state_sha256']==b['initial_state_sha256'],'QUALIFIED_CURRENT_FUNCTION')
    receipt=read(b['checkpoint3_receipt'])
    need(receipt['plan']==donor['plan']and receipt['cursor']==3
        and receipt['checkpoint']['path']==str(DONOR/'CURSOR003.pt')
        and set(receipt['checkpoint'])=={'path','sha256'},'DONOR_CURSOR3_METADATA')
    need(Path(receipt['checkpoint']['path']).suffix=='.pt'and len(receipt['checkpoint']['sha256'])==64
        and all(x in '0123456789abcdef'for x in receipt['checkpoint']['sha256']),'DONOR_CHECKPOINT_REFERENCE')
    for key in ('source_snapshot','normalization','input_binding_ref','prior','dataset','native_manifest'):
        read(ip['metadata'][key])
    runtime=c.future_cuda_require_runtime(read(inputs['runtime_proof']))
    old=ip['metadata']['runtime']
    need(all(runtime[k]==old[k]for k in old if k not in('source_commit','observed_utc')),'SAME_BACKEND_BOOT')
    return {'function':ip['metadata'],'runtime':runtime,'donor_plan':donor['plan'],
        'donor_receipt':b['checkpoint3_receipt'],'donor_checkpoint':receipt['checkpoint'],
        'donor_state_proof':receipt['state_proof'],'source_bridge':bridge,
        'whole_TRAIN_INITIAL':inputs['initial_result']}


def build_plan(*,inputs,source_base_commit=None):
    source_inventory(dict.fromkeys(SOURCE_PATHS,'0'*64))
    meta=metadata(inputs);head=source_base_commit or subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    need(head==meta['runtime']['source_commit'],'RUNTIME_CURRENT_COMMIT')
    recipe={**read(meta['donor_plan'])['recipe'],'logical_updates':0,'checkpoint_cursor':None}
    return {'schema_version':'gx1_native_future_state_throughput_plan_v1','stage':STAGE,
        'status':'PREPARED_NOT_ADMITTED','output_root':str(ROOT),'source_base_commit':head,
        'source_owners':{name:c.sha(REPO/name)for name in SOURCE_PATHS},'inputs':inputs,'metadata':meta,
        'execution':EXECUTION,'limits':LIMITS,'recipe':recipe,
        'TRAIN_rows':384,'TRAIN_batch_candidates':[64,96],'EVAL_batch_candidates':[64,256],
        'TRAIN_timing_order':list(TRAIN_ORDER),'EVAL_timing_order':list(EVAL_ORDER),
        'warmup_batches_per_configuration':1,'timed_passes_per_configuration':2,
        'allocator_policy':'allocator_cold_at_measurement_phase_boundary',
        'allocator_boundary_calls':14,'timing_excludes_allocator_cleanup':True,
        'parity_tolerance':c.THROUGHPUT_EVAL_TOLERANCE,
        'selection':'maximum_total_completed_rows_per_total_synchronized_seconds_under_limits_only',
        'analysis_weights':'authenticated_own_cursor3_not_fresh_INITIAL_or_learning_warmstart',
        'unqualified_training_batch_rows':[128],'B128_production_candidate':False,
        'training_authorized':False,'test_data_used':False,'production_recipe_selected':False}


def gate_expected(plan_ref,*,admitted):
    return {'status':'ADMITTED_ONE_USE'if admitted else'PREPARED_NOT_ADMITTED','plan':plan_ref,
        'output_root':str(ROOT),'execution':EXECUTION,'limits':LIMITS,'execution_authorized':admitted,
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,
        'remaining_invocations':1 if admitted else 0,'relaunch_allowed':False,
        'training_authorized':False,'test_authorized':False}


def inspect(plan_sha,*,admitted):
    need(Path.cwd().resolve()==REPO and not ROOT.exists()and not ROOT.is_symlink(),'CWD_FRESH_OUTPUT')
    pr={'path':str(PLAN),'sha256':plan_sha};plan=read(pr);source_inventory(plan['source_owners'])
    need(plan==build_plan(inputs=plan['inputs'],source_base_commit=plan['source_base_commit']),'EXACT_PLAN_SOURCE')
    need(subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_base_commit']
        and subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='work/gx1-current','HEAD_BRANCH')
    policy_ref=c.ref(POLICY);policy=read(policy_ref);parent=policy[PARENT]
    need(parent.get('goal_status')=='ACTIVE'and parent.get('large_training_qualified')is False,'ACTIVE_READINESS')
    need(json.dumps(parent[GATE],sort_keys=True)==json.dumps(gate_expected(pr,admitted=admitted),sort_keys=True),
        'EXACT_ONEUSE_GATE')
    need(all(policy.get(k)is False for k in ('training_enabled','native_training_enabled','native_launch_authorized',
        'full_epoch_training_allowed','full_val_allowed')),'ALL_TRAIN_FLAGS_CLOSED')
    live=c.collect_future_cuda_runtime_metadata();c.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return plan,pr,policy_ref,live


def selected_rows(context):
    rows=context['rows'][:384]
    need(len(rows)==384 and np.all(np.diff(rows)>0),'FIRST384')
    return rows


def packet(context,rows):
    import torch
    need(rows.ndim==1 and 0<len(rows)<=256,'PACKET_MAX256')
    at=np.searchsorted(context['rows'],rows)
    need(np.array_equal(context['rows'][at],rows),'SOURCE_TRUTH_JOIN')
    raw=context['provider'].gather(context['provider'].source_row[rows],max_rows=256)
    return {'features':{k:torch.from_numpy(v)for k,v in raw.items()},
        'truth':{k:v[at]for k,v in context['truth'].items()}}


def weighted_numerator(loss,global_known):
    need(type(global_known)is int and global_known>0,'GLOBAL_KNOWN_SUPPORT')
    return (loss['loss_sums']['activity'].sum()+loss['loss_sums']['side'].sum())/global_known


def select_fastest(records,mode):
    grouped={}
    for r in records:
        if r['mode']==mode and r['completed_under_limits']:
            need(r['batch_rows']in((64,96)if mode=='train'else(64,256)),'CANDIDATE_SCOPE')
            grouped.setdefault(r['batch_rows'],[]).append(r)
    candidates={b:sum(x['rows']for x in runs)/sum(x['wall_seconds']for x in runs)
        for b,runs in grouped.items()if len(runs)==2}
    need(candidates,'NO_COMPLETED_CANDIDATE')
    winner=min(candidates,key=lambda b:(-candidates[b],b))
    return {'batch_rows':winner,'observed_rows_per_second':candidates[winner],
        'all_completed_rows_per_second':candidates,'criterion':'throughput_only_no_loss_accuracy_or_ML_selection'}



def configuration_reports(records,artifacts,mode,parity_refs):
    batches=(64,96)if mode=='train'else(64,256)
    output={}
    for batch in batches:
        runs=[r for r in records if r['mode']==mode and r['batch_rows']==batch]
        need(len(runs)==2 and all(r['completed_under_limits']and r['rows']==384 for r in runs),'TWO_FIXED_PASSES')
        seconds=sum(r['wall_seconds']for r in runs)
        output[str(batch)]={'qualified':True,'measured_rows':768,'elapsed_seconds':seconds,
            'rows_per_second':768/seconds,'peak_reserved_bytes':max(r['cuda_peak_reserved_bytes_so_far']for r in runs),
            'peak_reserved_bytes_scope':'process_high_water_not_candidate_specific',
            'per_candidate_memory_peak_measured':False,
            'measurement_refs':[v for v in artifacts if Path(v['path']).name.startswith(mode.upper()+'_B'+str(batch)+'_PASS')],
            'parity_ref':parity_refs[batch]}
    return output


def require_throughput_result(result_ref,terminal_ref):
    result,terminal=c.future_cuda_complete(result_ref,terminal_ref,'COMPLETE_NATIVE_FUTURE_STATE_THROUGHPUT')
    plan=read(result['plan']);report=result['report']
    need(plan['stage']==result['stage']==terminal['stage']==STAGE and plan['limits']==LIMITS
        and report['counts']==LIMITS and report['optimizer_steps']==0
        and report['whole_TRAIN_INITIAL_replaced']is False and report['production_recipe_selected']is False
        and report['allocator_policy']=='allocator_cold_at_measurement_phase_boundary'
        and report['timing_excludes_allocator_cleanup']is True and len(report['allocator_boundaries'])==14
        and report['unqualified_training_batch_rows']==[128]and report['B128_production_candidate']is False,
        'COMPLETE_ZERO_UPDATE_THROUGHPUT')
    for mode,batches in (('train',(64,96)),('eval',(64,256))):
        configs=report[mode];need(type(configs)is dict and set(configs)==set(map(str,batches)),'COMPLETE_CANDIDATES')
        for key,value in configs.items():
            need(value['qualified']is True and value['measured_rows']==768 and value['elapsed_seconds']>0
                and np.isfinite(value['elapsed_seconds'])and np.isfinite(value['rows_per_second'])
                and value['rows_per_second']==768/value['elapsed_seconds']
                and value['peak_reserved_bytes']<=12*1024**3 and len(value['measurement_refs'])==2,'QUALIFIED_CANDIDATE')
            measured=[read(binding)for binding in value['measurement_refs']]
            need(all(v['mode']==mode and v['batch_rows']==int(key)and v['rows']==384
                and v['completed_under_limits']is True for v in measured)
                and sum(v['wall_seconds']for v in measured)==value['elapsed_seconds'],'MEASUREMENT_ROLES')
            proof=read(value['parity_ref'])
            if mode=='train':
                need(proof['batch_rows']==int(key)and proof['rows']==384
                    and proof['gradients']['all_qualified']is True
                    and proof['gradients']['nonzero_backbone_coordinates']>0
                    and all(v['qualified']is True for v in proof['arrays'].values()),'TRAIN_PARITY_PROOF')
            else:need(all(v['qualified']is True for v in proof['numerical_parity'].values()),'EVAL_PARITY_PROOF')
        winner=min(batches,key=lambda b:(-configs[str(b)]['rows_per_second'],b))
        need(report['selected_'+mode+'_batch_rows']==winner,'THROUGHPUT_ONLY_WINNER')
    need(report['selection_criterion']=='max_observed_rows_per_second_qualified_under_limits_only','SELECTION_CRITERION')
    return {'train_batch_rows':report['selected_train_batch_rows'],'eval_batch_rows':report['selected_eval_batch_rows'],
        'result':result_ref,'terminal':terminal_ref,'report':report,'plan':result['plan'],
        'function_metadata':plan['metadata']['function'],'source_bridge':plan['metadata']['source_bridge'],
        'runtime':plan['metadata']['runtime']}


def _cohort(model,context,rows,batch_rows,mode,counts,rng,*,phase_sample=False):
    import torch
    from gx1.contracts.market_state_ta_integrated_objective_v1 import native_future_state_loss
    need(mode in('eval','parity','train')and batch_rows in(64,96,256),'MEASUREMENT_GEOMETRY')
    need(mode=='eval'or batch_rows!=256,'NO_B256_TRAIN')
    c.restore_training_rng(rng);model.zero_grad(set_to_none=True);model.train(mode=='train')
    positions=np.searchsorted(context['rows'],rows);global_known=int(context['truth']['activity_known'][positions].sum())
    need(global_known>0,'OBSERVED_SUPPORT')
    outputs={};hidden=[];support=None;phases={};events=[];device=next(model.parameters()).device
    capture=mode!='train'
    def hook(module,args,out):
        if capture:hidden.append(out['entry_q_timeframe_hidden'].detach())
    h=model.backbone.register_forward_hook(hook)
    def phase(name,fn):
        if not phase_sample:return fn()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();began=time.perf_counter();value=fn();end.record()
        phases[name]={'cpu_submit_seconds':time.perf_counter()-began};events.append((name,start,end));return value
    torch.cuda.synchronize();began=time.perf_counter()
    try:
        with torch.set_grad_enabled(mode!='eval'):
            for chunk in c.all_score_batches(rows,batch_rows):
                if mode=='train':model.zero_grad(set_to_none=True)
                p=phase('gather',lambda:packet(context,chunk))
                features=phase('host_to_device',lambda:{k:v.to(device)for k,v in p['features'].items()})
                output,_,activation=phase('forward',lambda:c.future_cuda_forward(model,features,equal_tf=mode=='eval'))
                if capture:
                    for k,v in output.items():outputs.setdefault(k,[]).append(v.detach())
                if mode!='eval':
                    loss=phase('loss',lambda:native_future_state_loss(model_output=output,truth=p['truth'],
                        fold_upper_ns=c.FUTURE_CPU_TRAIN_UPPER,target_contract=context['target_contract']))
                    need(not loss['skip_update']and bool(torch.isfinite(loss['loss'])),'FINITE_SUPPORTED_LOSS')
                    values={k:v.detach().cpu().numpy()for k,v in loss['counts'].items()}
                    if support is None:support={k:np.zeros_like(v)for k,v in values.items()}
                    for k,v in values.items():support[k]+=v
                    term=weighted_numerator(loss,global_known)if mode=='parity'else loss['loss']
                    phase('backward',lambda:term.backward());counts['backward_calls']+=1
                    grads=[p.grad for p in model.parameters()if p.grad is not None]
                    phase('finite_gradients',lambda:need(grads and c.finite_all_per_device(grads),'FINITE_GRADIENTS'))
                    if mode=='train':
                        phase('clip_grad_norm',lambda:torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters()if p.grad is not None],1.,error_if_nonfinite=True))
                        counts['gradient_clip_calls']+=1
                phase('finite_parameters',lambda:need(c.finite_all_per_device(model.parameters()),'FINITE_PARAMETERS'))
        torch.cuda.synchronize();elapsed=time.perf_counter()-began
        need(elapsed>0,'POSITIVE_MEASUREMENT_TIME')
        for name,a,b in events:phases[name]['cuda_stream_elapsed_ms']=a.elapsed_time(b)
        arrays={k:torch.cat(v).cpu().numpy()for k,v in outputs.items()}
        if capture:arrays['timeframe_hidden']=torch.cat(hidden).cpu().numpy()
        gradients={n:None if p.grad is None else p.grad.detach().cpu().numpy().copy()
            for n,p in model.named_parameters()}if mode=='parity'else None
        peak=torch.cuda.max_memory_reserved();need(peak<=12*1024**3,'CUDA_RESERVED_LIMIT')
        return {'mode':mode,'batch_rows':batch_rows,'rows':len(rows),'wall_seconds':elapsed,
            'completed_under_limits':True,'cuda_peak_reserved_bytes_so_far':peak,
            'timing_scope':'gather_H2D_forward_finite_parameters; plus_loss_backward_clip_in_train; no_optimizer_step',
            'activation':activation,'support':None if support is None else{k:v.tolist()for k,v in support.items()},
            'global_known_activity_cells':global_known,'phases':phases},arrays,gradients
    finally:
        h.remove();model.zero_grad(set_to_none=True);model.train(True);c.restore_training_rng(rng)


def compare_arrays(reference,candidate):
    need(set(reference)==set(candidate),'PARITY_ARRAY_KEYS')
    values={k:c.future_cuda_array_parity(v,candidate[k])for k,v in reference.items()}
    need(all(v['qualified']for v in values.values()),'BATCH_ARRAY_PARITY')
    return values


def compare_gradients(reference,candidate):
    need(set(reference)==set(candidate),'PARITY_PARAMETER_NAMES')
    values={};nonzero=0
    for name,value in reference.items():
        other=candidate[name]
        if value is None or other is None:need(value is other,'PARITY_UNUSED_PARAMETER');continue
        values[name]=c.future_cuda_array_parity(value,other)
        if name.startswith('backbone.'):nonzero+=int(np.count_nonzero(value))
    need(nonzero>0 and values and all(v['qualified']for v in values.values()),'NONVACUOUS_GRADIENT_PARITY')
    return {'parameters_compared':len(values),'nonzero_backbone_coordinates':nonzero,
        'all_qualified':True,'all_bitexact':all(v['bitexact']for v in values.values()),
        'maximum_absolute_difference':max(v['max_absolute_difference']for v in values.values())}


def publish(name,value):
    import re
    need(name in('CLAIM.json','RESULT.json','TERMINAL.json','PHASE_SAMPLE_TRAIN_B64.json')
        or re.fullmatch(r'(?:EVAL_B(?:64|256)|TRAIN_B(?:64|96))_PASS00[12]\.json',name)
        or re.fullmatch(r'BATCH_PARITY_B(?:64|96)\.json',name),'OUTPUT_NAME')
    return c.publish(ROOT/name,value)


def physical(plan,plan_ref,counts,artifacts,progress):
    import torch
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    from gx1.audit.native_future_state_training_v1 import release_phase_allocator_cache
    meta=plan['metadata'];donor_plan=read(meta['donor_plan']);receipt=read(meta['donor_receipt'])
    context=c.future_cuda_load(donor_plan,counts);context['target_contract']=meta['function']['target_contract']
    rows=selected_rows(context);runtime=c.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':meta['runtime']}})
    fn=meta['function'];model=build_native_future_state_model(input_normalization=context['normalization'],
        input_binding=fn['input_binding'],architecture=fn['architecture'],device=torch.device('cuda'),
        train_prior=context['prior'],target_contract=fn['target_contract'],backbone_gradient_policy=None)
    counts['model_constructions']+=1
    options={**plan['recipe']['optimizer'],'betas':tuple(plan['recipe']['optimizer']['betas'])}
    optimizer=torch.optim.AdamW(model.parameters(),**options);counts['optimizer_constructions']+=1
    need(c.ref(meta['donor_checkpoint']['path'])==meta['donor_checkpoint'],'DONOR_PAYLOAD_HASH')
    checkpoint=torch.load(meta['donor_checkpoint']['path'],map_location='cpu',weights_only=True);counts['checkpoint_loads']+=1
    need(c.future_cpu_proof(checkpoint)==receipt['state_proof']==meta['donor_state_proof'],'DONOR_STATE_PROOF')
    c.future_cuda_restore(model,optimizer,checkpoint,donor_plan,meta['donor_plan'],context['order']);counts['model_state_restores']+=1
    del checkpoint
    need(any(bool(torch.count_nonzero(head.weight))for head in model.readout.activity_heads.values()),'DONOR_NONZERO_HEADS')
    frozen={'model':c.state_sha(model.state_dict()),'optimizer':c.state_sha(optimizer.state_dict()),
        'normalization':c.state_sha(context['normalization']),'prior':c.state_sha(context['prior'])}
    rng=c.training_rng();rng_sha=c.state_sha(rng);records=[];parity_refs={};eval_parity_refs={};phase_ref=None;allocator_boundaries=[]
    def count(name):
        def hook(*args):
            counts[name]+=1;need(counts[name]<=LIMITS[name],'FORWARD_BUDGET')
        return hook
    hooks=[model.register_forward_pre_hook(count('model_forwards')),model.backbone.register_forward_pre_hook(count('backbone_forwards'))]
    def measure(mode,batch,warm=False,phase=False):
        progress['stage']=mode+'_B'+str(batch)+('_warmup'if warm else '')
        # No _cohort GPU locals survive this boundary. Cleanup is outside all timers.
        label=str(len(allocator_boundaries)+1).zfill(3)+'_'+progress['stage']
        boundary=release_phase_allocator_cache(model,optimizer,label=label)
        need(type(boundary)is dict,'ALLOCATOR_BOUNDARY_RECORD')
        allocator_boundaries.append(boundary);counts['allocator_boundary_calls']+=1
        need(counts['allocator_boundary_calls']<=14,'ALLOCATOR_BOUNDARY_BUDGET')
        print(json.dumps({'event':'ALLOCATOR_PHASE_BOUNDARY','stage':STAGE,'phase':progress['stage'],
            'boundary':boundary},sort_keys=True,allow_nan=False),flush=True)
        record,arrays,gradients=_cohort(model,context,rows[:batch]if warm else rows,batch,mode,counts,rng,phase_sample=phase)
        record['allocator_boundary']=boundary;record['timing_excludes_allocator_cleanup']=True
        return record,arrays,gradients
    def save(name,value):
        binding=publish(name,value);artifacts.append(binding);counts['measurement_writes']+=1;return binding
    try:
        for b in (64,256):measure('eval',b,warm=True)
        eval_reference=None;visits={64:0,256:0}
        for b in EVAL_ORDER:
            record,arrays,_=measure('eval',b)
            if eval_reference is None:eval_reference=arrays
            record['numerical_parity']=compare_arrays(eval_reference,arrays)
            visits[b]+=1;binding=save('EVAL_B'+str(b)+'_PASS00'+str(visits[b])+'.json',record);eval_parity_refs[b]=binding;records.append(record)
        reference_arrays=None;reference_grads=None;reference_support=None
        for b in (64,96):
            record,arrays,grads=measure('parity',b)
            if reference_arrays is None:reference_arrays,reference_grads,reference_support=arrays,grads,record['support']
            need(record['support']==reference_support,'EXACT_SUPPORT_ACROSS_GEOMETRY')
            proof={'batch_rows':b,'rows':384,'global_known_activity_cells':record['global_known_activity_cells'],
                'support':record['support'],'arrays':compare_arrays(reference_arrays,arrays),
                'gradients':compare_gradients(reference_grads,grads),'dropout_disabled_by_eval_mode':True,
                'equalTF_disabled_with_gradients':True,'tolerance':plan['parity_tolerance'],
                'allocator_boundary':record['allocator_boundary'],'timing_excludes_allocator_cleanup':True}
            parity_refs[b]=save('BATCH_PARITY_B'+str(b)+'.json',proof)
        del eval_reference,reference_arrays,reference_grads,arrays,grads
        for b in (64,96):
            record,_,_=measure('train',b,warm=True,phase=b==64)
            if b==64:
                record['phase_interpretation']='CPU submit wall and CUDA stream interval; not pure GPU-busy or separate CPU-asinh time'
                phase_ref=save('PHASE_SAMPLE_TRAIN_B64.json',record)
        visits={64:0,96:0}
        for b in TRAIN_ORDER:
            record,_,_=measure('train',b);visits[b]+=1
            record['dropout_trajectory']='train dropout0.05; no cross-batch bitexact trajectory or ML quality claim'
            save('TRAIN_B'+str(b)+'_PASS00'+str(visits[b])+'.json',record);records.append(record)
        need(counts==LIMITS and len(allocator_boundaries)==14,'EXACT_COUNTS')
        need(c.state_sha(model.state_dict())==frozen['model']and c.state_sha(optimizer.state_dict())==frozen['optimizer']
            and c.state_sha(context['normalization'])==frozen['normalization']and c.state_sha(context['prior'])==frozen['prior']
            and c.state_sha(c.training_rng())==rng_sha and all(p.grad is None for p in model.parameters()),'FROZEN_STATE_RNG_INPUTS')
        selected={m:select_fastest(records,m)for m in('train','eval')}
        return {'counts':counts,'measurements':artifacts,'selection':selected,
            'train':configuration_reports(records,artifacts,'train',parity_refs),
            'eval':configuration_reports(records,artifacts,'eval',eval_parity_refs),
            'selected_train_batch_rows':selected['train']['batch_rows'],
            'selected_eval_batch_rows':selected['eval']['batch_rows'],
            'selection_criterion':'max_observed_rows_per_second_qualified_under_limits_only',
            'phase_sample_ref':phase_ref,'rows':384,
            'allocator_policy':'allocator_cold_at_measurement_phase_boundary',
            'allocator_boundaries':allocator_boundaries,'timing_excludes_allocator_cleanup':True,
            'unqualified_training_batch_rows':[128],'B128_production_candidate':False,'source_rows_sha256':c.digest(context['provider'].source_row[rows]),
            'issue_ns_sha256':c.digest(context['provider'].issue_ns[rows]),'state_proof':frozen,
            'rng_sha256':rng_sha,'runtime_flags':runtime,'cuda_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'peak_reserved_bytes_scope':'process_high_water_not_candidate_specific',
            'per_candidate_memory_peak_measured':False,
            'guard_log_path':os.environ['GX1_TRAINER_GUARD_LOG_PATH'],
            'guard_log_finalized_by_runner_after_child_exit':True,'optimizer_steps':0,
            'main_warmstart_authorized':False,'whole_TRAIN_INITIAL_replaced':False,'production_recipe_selected':False}
    finally:
        for h in hooks:h.remove()


def bookend(plan,pr,policy_ref):
    return all(c.sha(REPO/k)==v for k,v in plan['source_owners'].items())and c.ref(PLAN)==pr and c.ref(POLICY)==policy_ref


def run(plan_sha):
    from gx1.contracts.gx1_capped_execution_v1 import require_native_future_state_throughput_execution
    began=time.monotonic();guard=require_native_future_state_throughput_execution(plan_sha256=plan_sha)
    plan,pr,policy_ref,live=inspect(plan_sha,admitted=True)
    need(guard['plan']==pr and guard['output_root']==str(ROOT)and guard['outer_seconds']==1800
        and guard['internal_seconds']==1770,'EXACT_GUARD')
    need(signal.getitimer(signal.ITIMER_REAL)==(0.,0.),'TIMER_ALREADY_ACTIVE')
    ROOT.mkdir(exist_ok=False);claim=publish('CLAIM.json',{'stage':STAGE,'status':'CLAIMED_ONE_USE','plan':pr,
        'policy_at_claim':policy_ref,'guard':guard,'fresh_live_idle_runtime':live,'remaining_invocations':0,
        'relaunch_allowed':False,'training_authorized':False,'test_data_used':False})
    counts=dict.fromkeys(LIMITS,0);artifacts=[];progress={'stage':'before_payloads'};previous=signal.getsignal(signal.SIGALRM)
    def expired(*args):raise TimeoutError('FUTURE_THROUGHPUT_INTERNAL_1770S')
    try:
        remaining=1770-(time.monotonic()-began);need(remaining>0,'TIME_BEFORE_PAYLOADS')
        signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,remaining)
        report=physical(plan,pr,counts,artifacts,progress)
        for value in plan['inputs'].values():read(value)
        for key in ('source_snapshot','normalization','input_binding_ref','prior','dataset','native_manifest'):read(plan['metadata']['function'][key])
        snapshot=read(plan['metadata']['function']['source_snapshot']);data=read(plan['metadata']['function']['dataset'])
        need(c.ref(snapshot['archive']['path'])==snapshot['archive']and c.ref(data['arrays']['path'])==data['arrays']
            and c.ref(plan['metadata']['donor_checkpoint']['path'])==plan['metadata']['donor_checkpoint'],'PAYLOAD_BOOKENDS')
        need(bookend(plan,pr,policy_ref)and c.common.firewall_state()['denied_attempts']==0,'SOURCE_POLICY_FIREWALL_BOOKEND')
        need(Path('/proc/sys/kernel/random/boot_id').read_text().strip()==live['wsl_boot_id']
            and c.physical_windows_boot_id()==live['physical_windows_boot_id'],'BOOT_BOOKEND')
        result=publish('RESULT.json',{'stage':STAGE,'status':'COMPLETE_NATIVE_FUTURE_STATE_THROUGHPUT',
            'plan':pr,'claim':claim,'report':report,'source_unchanged':True,'training_authorized':False,
            'test_data_used':False,'elapsed_seconds':time.monotonic()-began})
        terminal=publish('TERMINAL.json',{'stage':STAGE,'status':'COMPLETE','exit_code':0,'plan':pr,
            'claim':claim,'result':result,'remaining_invocations':0,'relaunch_allowed':False,
            'source_unchanged':True,'training_authorized':False,'test_data_used':False})
        return {'result':result,'terminal':terminal}
    except BaseException as error:
        try:unchanged=bookend(plan,pr,policy_ref)
        except BaseException:unchanged=False
        publish('TERMINAL.json',{'stage':STAGE,'status':'FAILED_CONSUMED','exit_code':1,'plan':pr,'claim':claim,
            'counts':counts,'completed_measurements':artifacts,'failed_stage':progress['stage'],
            'error':type(error).__name__+':'+str(error)[:1500],'remaining_invocations':0,'relaunch_allowed':False,
            'source_unchanged':unchanged,'training_authorized':False,'test_data_used':False})
        raise
    finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)


def main():
    if current_ta_performance_dispatch():
        return
    import sys
    parser=argparse.ArgumentParser();parser.add_argument('--plan-sha256',required=True);parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args();need(sys.argv[1:]==['--plan-sha256',args.plan_sha256]+(['--preflight']if args.preflight else []),'EXACT_CLI')
    if args.preflight:
        _,pr,policy_ref,live=inspect(args.plan_sha256,admitted=False)
        print(json.dumps({'status':'PREFLIGHT_CURRENT_FUNCTION_THROUGHPUT_METADATA_ONLY','plan':pr,
            'policy':policy_ref,'claim_created':False,'model_constructions':0,'checkpoint_loads':0,
            'cached_values_decoded':0,'target_values_decoded':0,'cuda_initialized':False,
            'live_idle_observed_utc':live['observed_utc']}))
    else:print(json.dumps(run(args.plan_sha256),sort_keys=True))


# BEGIN GX1 CURRENT TA PERFORMANCE 20261129 001
# This exact, separately admitted diagnostic never relaunches the legacy003.
CTP_E = Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TA_PERFORMANCE_QUALIFICATION_20261129_004')
CTP_PROTOCOL = {'path':str(CTP_E/'PROTOCOL.json'),'sha256':'049146f8bb16ac0d765643b47145d11ae65ff3a610f08be4546e958af68e4f07'}
CTP_FLAG = '--v3-m5-technical-only-performance-plan-sha256'
CTP_SCHEMA = 'gx1_native_ta_performance_benchmark_v1'
CTP_PROFILE = 'gx1_native_ta_performance_trainer20g_v1'
CTP_CHANGED = frozenset(('gx1/audit/measure_native_future_state_throughput_v1.py',
    'tests/test_native_future_state_throughput_v1.py','gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'))
CTP_FLAGS = ('training_enabled','native_training_enabled','native_launch_authorized',
    'full_epoch_training_allowed','full_val_allowed','exit_training_and_evaluation_this_wave')


def current_ta_performance_protocol():
    value=read(CTP_PROTOCOL)
    need(value['schema_version']=='gx1_native_ta_performance_protocol_v1'
        and value['powers_w']==[200,250] and value['protocol']['total_optimizer_updates']==9
        and value['protocol']['model_forwards']==16 and value['protocol']['checkpoint_publication_readback_samples']==17,
        'CURRENT_TA_PROTOCOL')
    return value


def current_ta_performance_name(power_w):
    need(type(power_w)is int and power_w in(200,250),'CURRENT_TA_POWER')
    return current_ta_performance_protocol()['trial_run_ids'][str(power_w)]


def current_ta_performance_limits():
    names=('model_constructions','optimizer_constructions','feature_cache_payload_loads','target_archive_loads',
        'truth_fields_decoded','model_forwards','backbone_forwards','readout_forwards','backward_calls',
        'optimizer_steps','observer_records','checkpoint_writes','checkpoint_readbacks','checkpoint_prepublication_loads',
        'checkpoint_receipt_writes','checkpoint_loads','model_restores','normalization_fits','prior_fits',
        'CONTROL_VAL_TEST_rows','autograd_calls','skipped_batches','scoring_forwards')
    value=dict.fromkeys(names,0)
    value.update(model_constructions=1,optimizer_constructions=1,feature_cache_payload_loads=1,target_archive_loads=1,
        truth_fields_decoded=14,model_forwards=16,backbone_forwards=16,readout_forwards=16,backward_calls=9,
        optimizer_steps=9,observer_records=9,checkpoint_writes=17,checkpoint_readbacks=17,
        checkpoint_prepublication_loads=17,checkpoint_receipt_writes=17,scoring_forwards=7)
    return value


def current_ta_performance_source_bridge():
    # Removing only the new block and exact dispatcher restores the qualified owner bytes.
    own='gx1/audit/measure_native_future_state_throughput_v1.py'
    test='tests/test_native_future_state_throughput_v1.py'
    begin='# BEGIN GX1 CURRENT TA PERFORMANCE 20261129 001\n'
    end='# END GX1 CURRENT TA PERFORMANCE 20261129 001\n'
    current=(REPO/own).read_text()
    need(current.count(begin)==current.count(end)==1,'CURRENT_TA_ONE_OWNER_BLOCK')
    prefix,tail=current.split(begin);_,suffix=tail.split(end)
    stripped=prefix+suffix
    hook="    if current_ta_performance_dispatch():\n        return\n"
    need(stripped.count(hook)==1,'CURRENT_TA_ONE_DISPATCH_HOOK')
    stripped=stripped.replace(hook,'',1)
    # The inserted block includes one leading/trailing newline before the original __main__.
    before=(CTP_E/'SOURCE_BEFORE'/own).read_text()
    need(stripped==before,'CURRENT_TA_EXACT_OWNER_BEFORE_BYTES')
    test_current=(REPO/test).read_text()
    tb='\n# BEGIN GX1 CURRENT TA PERFORMANCE TESTS 20261129 001\n'
    te='# END GX1 CURRENT TA PERFORMANCE TESTS 20261129 001\n'
    need(test_current.count(tb)==test_current.count(te)==1,'CURRENT_TA_ONE_TEST_BLOCK')
    a,b=test_current.split(tb);_,d=b.split(te)
    need(a+d==(CTP_E/'SOURCE_BEFORE'/test).read_text(),'CURRENT_TA_EXACT_TEST_BEFORE_BYTES')
    return {n:{'before_sha256':c.ref(CTP_E/'SOURCE_BEFORE'/n)['sha256'],
        'after_sha256':c.ref(REPO/n)['sha256']}for n in(own,test)}


def current_ta_performance_input_identity(parent):
    from gx1.contracts.market_state_ta_integrated_model_v1 import native_future_state_model_contract
    physical=parent['physical_metadata'];binding=read(physical['input_binding_ref'])
    normalization=read(physical['normalization']);prior=read(physical['prior'])
    need(binding==physical['input_binding']
        and normalization['contract_sha256']==binding['input_normalization_sha256']
        and normalization.get('execution_profile')==binding.get('execution_profile'),'CURRENT_TA_ACTUAL_INPUT_NORMALIZATION_IDENTITY')
    model=native_future_state_model_contract(binding,architecture=physical['architecture'],train_prior=prior,
        target_contract=physical['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean')
    need(model==parent['model_contract']and parent['initial_reference']['model_contract_sha256']==model['contract_sha256'],
        'CURRENT_TA_RECOMPUTED_MODEL_IDENTITY')
    return model


def current_ta_performance_metadata(source_qualification):
    from gx1.contracts import gx1_capped_execution_v1 as guard
    protocol=current_ta_performance_protocol();parent=read(protocol['parent_MAIN_plan']);q=read(source_qualification)
    need(source_qualification['path']==str(CTP_E/'SOURCE_QUALIFICATION.json')
        and q.get('status')=='PASS_SOURCE_ONLY' and q.get('protocol')==CTP_PROTOCOL
        and q.get('parent_MAIN_plan')==protocol['parent_MAIN_plan']
        and set(q.get('permitted_parent_changes',()))==CTP_CHANGED
        and q.get('focused_tests',{}).get('exit_code')==0
        and type(q.get('focused_tests',{}).get('passed'))is int and q['focused_tests']['passed']>0
        and q['focused_tests'].get('failed')==0,'CURRENT_TA_QUALIFICATION')
    original=protocol['parent_source_owners'];owners=q.get('source_owners',{})
    need(parent['source_owners']==original and set(original)<=set(owners),'CURRENT_TA_PARENT_SOURCE_INVENTORY')
    changed={n for n,h in original.items()if owners.get(n)!=h}
    need(changed<=CTP_CHANGED,'CURRENT_TA_NUMERICAL_SOURCE_UNCHANGED')
    extras={'scripts/gx1_guarded_trainer_exec.sh','gx1/contracts/local_power_benchmark_v1.py','scripts/windows/GX1-PowerBenchmarkScope.ps1',
        'scripts/windows/GX1-GpuPowerAndIdleGuard.ps1','tests/test_local_power_benchmark_scope.py',
        'tests/test_native_ta_performance_execution_guard_v1.py'}
    need(extras<=set(owners),'CURRENT_TA_POWER_SOURCE_DEPENDENCIES')
    for n,h in owners.items():
        path=REPO/n
        need(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts
            and path.suffix in('.py','.sh','.ps1')and path.is_file()and not path.is_symlink()
            and path.resolve()==path and c.ref(path)['sha256']==h,'CURRENT_TA_CURRENT_SOURCE:'+str(n))
    own_bridge=current_ta_performance_source_bridge()
    guard.native_ta_performance_guard_source_bridge(
        {n:original[n]for n in('gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh')},
        producer_commit=protocol['source_commit'])
    need(all(q['source_bridge'][n]['before_sha256']==original[n]
        and q['source_bridge'][n]['after_sha256']==owners[n]for n in changed),'CURRENT_TA_QUALIFIED_SOURCE_BRIDGE')
    for n in own_bridge:
        need(q['source_bridge'][n]==own_bridge[n],'CURRENT_TA_OWNER_BRIDGE_IDENTITY')
    # Metadata and actual immutable INITIAL references are reused; no old source gate is rewritten.
    for role in parent['metadata_input_roles']:read(parent['inputs'][role])
    design=read(parent['design']);basis=design['basis']
    for b in basis.values():
        if Path(b['path']).suffix=='.json':read(b)
    result=read(basis['own_INITIAL_result']);terminal=read(basis['own_INITIAL_terminal'])
    saved=read(basis['own_INITIAL_STATE']);receipt=read(basis['own_INITIAL_receipt'])
    need(result['status']=='COMPLETE_V3_M5_TECHNICAL_ONLY_INITIAL'and result['error']is None
        and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and result['plan']==terminal['plan']==parent['initial_plan']
        and result['optimizer_updates']==0 and result['test_data_used']is False
        and set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values())
        and saved['status']=='PASS'and saved['before']==saved['after']and all(saved['checks'].values())
        and receipt==parent['initial_reference']and receipt['optimizer_updates']==0
        and receipt['physical_input_identity']==parent['physical_input_identity']
        and result['report']['whole_TRAIN_initialbaseline_qualified']is True
        and result['report']['initial_state_sha256']==receipt['model_state_sha256']
        and result['report']['initial_rng_sha256']==receipt['rng_sha256'],'CURRENT_TA_AUTHENTIC_INITIAL002')
    need(parent['training_objective']=='M5_side_mean'and parent['input_scope']=='native_XAU_technical_only'
        and parent['scope']['external_macro_fields_consumed']==0 and parent['scope']['GC_consumed']is False
        and parent['scope']['M1_consumed']is False and parent['schedule']['rows']==354550,
        'CURRENT_TA_PRESERVED_PROFILE')
    current_ta_performance_input_identity(parent)
    return protocol,parent,q,basis


def current_ta_performance_build_plan(power_w,runtime,source_qualification):
    import copy
    protocol,parent,q,basis=current_ta_performance_metadata(source_qualification)
    name=current_ta_performance_name(power_w)
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    need(runtime['source_commit']==head,'CURRENT_TA_HEAD_RUNTIME')
    c.future_cuda_require_runtime(runtime)
    from gx1.audit import native_future_state_training_v1 as train
    train.runtime_compatible({k:parent['physical_metadata']['runtime'][k]for k in('gpu','library_versions')},runtime)
    physical=copy.deepcopy(parent['physical_metadata']);physical['runtime']=copy.deepcopy(runtime)
    return {'schema_version':CTP_SCHEMA,'run_id':name,'stage':name.lower(),'lane':'performance',
        'power_w':power_w,'protocol':CTP_PROTOCOL,'parent_MAIN_plan':protocol['parent_MAIN_plan'],
        'source_commit':head,'source_qualification':source_qualification,'source_owners':q['source_owners'],
        'output_root':str(Path('/home/andre2/GX1_RUNS')/name),'execution_profile':CTP_PROFILE,
        'execution':copy.deepcopy(protocol['execution']),'physical_metadata':physical,
        'metadata':{'runtime':copy.deepcopy(runtime),'target_contract':physical['target_contract']},
        'model_contract':copy.deepcopy(parent['model_contract']),'physical_input_identity':copy.deepcopy(parent['physical_input_identity']),
        'recipe':copy.deepcopy(parent['recipe']),'initial_plan':parent['initial_plan'],
        'initial_reference':copy.deepcopy(parent['initial_reference']),'initial_score':parent['initial_score'],
        'initial_state':basis['own_INITIAL_STATE'],'canonical_schedule':copy.deepcopy(parent['schedule']),
        'training_objective':'M5_side_mean','schedule':copy.deepcopy(protocol['protocol']),
        'limits':current_ta_performance_limits(),'inputs':copy.deepcopy(parent['inputs']),
        'metadata_input_roles':list(parent['metadata_input_roles']),'payload_stat':copy.deepcopy(parent['payload_stat']),
        'technical_checkpoint_never_MAIN_initializer':True,'full_epoch_trained':False,
        'CONTROL_VAL_TEST_rows':0}


def current_ta_performance_gate(plan_ref,power_scope,admitted=False):
    need(type(admitted)is bool,'CURRENT_TA_TYPED_ADMISSION')
    plan=read(plan_ref)
    need(plan_ref['path']==str(REPO/'configs/research'/(plan['run_id']+'.json'))
        and plan['run_id']==current_ta_performance_name(plan['power_w']),'CURRENT_TA_GATE_PLAN')
    read(power_scope)
    return {'status':'ADMITTED_EXACT_CURRENT_TA_PERFORMANCE'if admitted else'PREPARED_CLOSED_NOT_ADMITTED',
        'plan':plan_ref,'power_scope':power_scope,'protocol':CTP_PROTOCOL,'lane':'performance',
        'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted,
        'main_fit_authorized':False,'remaining_invocations':int(admitted),'relaunch_allowed':False,
        'test_authorized':False,'spending_authorized':False}


def current_ta_performance_validate_flags(policy,admitted,stage):
    need(all(policy.get(k)is(admitted and j<3)for j,k in enumerate(CTP_FLAGS)),'CURRENT_TA_GLOBAL_FLAGS')
    for name,old in policy.items():
        if not(name.startswith('native_')and name!=stage and type(old)is dict):continue
        need(all(k not in old or old[k]is False for k in('execution_authorized','training_authorized',
            'optimizer_authorized','relaunch_allowed','main_fit_authorized'))and('remaining_invocations'not in old
            or type(old['remaining_invocations'])is int and old['remaining_invocations']==0),'CURRENT_TA_OLD_ROUTES_CLOSED')
        group=old.get('lane_gates',old.get('phase_gates',{}))
        need(type(group)is dict,'CURRENT_TA_OLD_LANES_TYPED')
        for lane in list(group.values())+([old['aggregation_completion']]if'aggregation_completion'in old else[]):
            need(type(lane)is dict and type(lane.get('remaining_invocations'))is int and lane['remaining_invocations']==0
                and all(lane.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed'))
                and('optimizer_authorized'not in lane or lane['optimizer_authorized']is False),'CURRENT_TA_OLD_LANES_CLOSED')


def current_ta_performance_inspect(plan_sha,admitted=False):
    from gx1.audit import native_future_state_m5_side_mean_cold_v1 as cold
    protocol=current_ta_performance_protocol();matches=[]
    for name in protocol['trial_run_ids'].values():
        path=REPO/'configs/research'/(name+'.json')
        if path.is_file()and not path.is_symlink()and c.ref(path)['sha256']==plan_sha:matches.append(c.ref(path))
    need(len(matches)==1,'CURRENT_TA_EXACT_PLAN_SHA')
    binding=matches[0];plan=read(binding);name=plan['run_id'];root=Path(plan['output_root'])
    need(Path.cwd()==REPO and subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='work/gx1-current'
        and plan==current_ta_performance_build_plan(plan['power_w'],plan['metadata']['runtime'],plan['source_qualification'])
        and not root.exists()and not root.is_symlink(),'CURRENT_TA_EXACT_CURRENT_PLAN_FRESH_ROOT')
    policy_ref=c.ref(POLICY);policy=read(policy_ref);stage=plan['stage'];gate=policy.get(stage,{})
    current_ta_performance_validate_flags(policy,admitted,stage)
    expected=current_ta_performance_gate(binding,gate.get('power_scope'),admitted)
    need(type(gate.get('remaining_invocations'))is int and all(gate.get(k)==v for k,v in expected.items())
        and all(type(gate.get(k))is bool for k in('execution_authorized','training_authorized','optimizer_authorized',
            'main_fit_authorized','relaunch_allowed','test_authorized','spending_authorized')),'CURRENT_TA_ONE_USE_GATE')
    old=read(protocol['parent_MAIN_plan']);old_gate=policy.get(old['stage'],{})
    need(old_gate.get('status')=='SUPERSEDED_CLOSED_UNCLAIMED_FOR_CURRENT_TA_PERFORMANCE_QUALIFICATION'and old_gate.get('remaining_invocations')==0
        and not Path(old['output_root']).exists(),'CURRENT_TA_PARENT_MAIN_CLOSED_UNCLAIMED')
    snap=CTP_E/(name+'_ADMITTED_POLICY.json')
    if admitted:
        need(c.ref(snap)['sha256']==policy_ref['sha256']and read(c.ref(snap))==policy,'CURRENT_TA_SNAPSHOT_FIRST')
        preflight=read(gate.get('preflight'));proof=preflight.get('preflight',{})
        need(preflight.get('status')=='PASS_METADATA_ONLY'and preflight.get('canonical_outer_exit0')is True
            and proof.get('status')=='PREFLIGHT_CURRENT_TA_PERFORMANCE_METADATA_ONLY'and proof.get('plan')==binding
            and proof.get('power_scope')==gate['power_scope']
            and all(type(proof.get(k))is int and proof[k]==0 for k in('models','optimizers','payloads_decoded'))
            and proof.get('CUDA_initialized')is False and proof.get('CLAIM_created')is False,'CURRENT_TA_AUTHENTIC_PREFLIGHT')
        for key in('hardware_guard_log','stdio_log','launch_log'):
            need(c.ref(preflight[key]['path'])==preflight[key],'CURRENT_TA_PREFLIGHT_LOG_SHA')
        hardware=preflight.get('hardware',{})
        need(hardware.get('accepted')is True and hardware.get('child_exit_code')==0
            and hardware.get('stop_or_fatal')is False,'CURRENT_TA_PREFLIGHT_HARDWARE')
        required=[binding,CTP_PROTOCOL,plan['source_qualification'],gate['power_scope'],gate['preflight']]+[plan['inputs'][k]for k in plan['metadata_input_roles']]
        backup=cold.require_backup(gate.get('source_backup'),required,plan['source_owners'])
        need(backup['run_id']==name and backup['label']=='SOURCE','CURRENT_TA_SOURCE_BACKUP')
    else:need(not snap.exists()and not snap.is_symlink(),'CURRENT_TA_PREFLIGHT_NO_SNAPSHOT')
    for role in plan['metadata_input_roles']:read(plan['inputs'][role])
    for role,stat in plan['payload_stat'].items():
        path=Path(plan['inputs'][role]['path']);observed=path.stat()
        need(path.is_file()and not path.is_symlink()and path.resolve()==path
            and {'size':observed.st_size,'mtime_ns':observed.st_mtime_ns}==stat,'CURRENT_TA_PAYLOAD_STAT')
    live=c.collect_future_cuda_runtime_metadata();c.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'output_root':str(root),'preflight':not admitted,
        'power_scope':gate['power_scope'],'policy':policy_ref,'live_runtime':live}


def current_ta_performance_selection(issues,source_rows,canonical_schedule):
    need(isinstance(issues,np.ndarray)and issues.dtype==np.int64 and issues.shape==(354550,)
        and np.all(np.diff(issues)>0)and isinstance(source_rows,np.ndarray)and source_rows.shape==issues.shape,
        'CURRENT_TA_SELECTION_AXIS')
    years=issues.astype('datetime64[ns]').astype('datetime64[Y]').astype(np.int64)+1970
    selections={}
    for batch_rows,tail in((96,22),(256,246)):
        batches=c.all_score_batches(np.arange(len(issues),dtype=np.int64),batch_rows)
        chosen=[]
        for year in range(2021,2026):
            candidates=[j for j,take in enumerate(batches)if len(take)==batch_rows and np.all(years[take]==year)]
            need(bool(candidates),'CURRENT_TA_YEAR_FULL_BATCH');chosen.append(candidates[0])
        need(len(batches[-1])==tail,'CURRENT_TA_TRUE_TAIL')
        selected=[*chosen,len(batches)-1]
        full_counts={str(year):sum(len(take)==batch_rows and int(years[take[0]])==year for take in batches)for year in range(2021,2026)}
        selections[str(batch_rows)]={'selected_indices':selected,'batches':batches,
            'canonical_full_batches_by_issue_year':full_counts,
            'bindings':[{'batch_index':j,'rows':len(batches[j]),'issue_ns_sha256':c.digest(issues[batches[j]]),
                'source_rows_sha256':c.digest(source_rows[batches[j]])}for j in selected]}
    need(len(selections['96']['batches'])==3694 and canonical_schedule['rows']==354550,'CURRENT_TA_FULL_CLOCK')
    for j,take in enumerate(selections['96']['batches']):
        need(c.digest(issues[take])==canonical_schedule['batch_issue_ns_sha256'][j]
            and c.digest(source_rows[take])==canonical_schedule['batch_source_rows_sha256'][j],'CURRENT_TA_ALL_CLOCK_HASHES')
    selections['training_order']=[0,1,*selections['96']['selected_indices'],0]
    return selections


def current_ta_performance_projection(training,evaluation,checkpoints,setup_seconds,full_batch_counts):
    full_train=[r for r in training if r['rows']==96];tail_train=[r['wall_seconds']for r in training if r['rows']==22]
    full_eval=[r for r in evaluation if r['rows']==256];tail_eval=[r['wall_seconds']for r in evaluation if r['rows']==246]
    need(len(full_train)==len(full_eval)==5 and len(tail_train)==len(tail_eval)==1
        and len(checkpoints)==17 and all(np.isfinite(r['wall_seconds'])and r['wall_seconds']>0 for r in training+evaluation)
        and setup_seconds>=0 and set(full_batch_counts)=={'96','256'},'CURRENT_TA_PROJECTION_MEASUREMENTS')
    def weighted(records,key,total):
        counts=full_batch_counts[key]
        need(set(counts)==set(map(str,range(2021,2026)))and sum(counts.values())==total
            and all(type(v)is int and v>0 for v in counts.values())
            and sorted(r['issue_year']for r in records)==list(range(2021,2026)),'CURRENT_TA_WEIGHTED_FULL_BATCH_COUNTS')
        return sum(r['wall_seconds']*counts[str(r['issue_year'])]for r in records)
    train_seconds=weighted(full_train,'96',3693)+tail_train[0]
    eval_seconds=weighted(full_eval,'256',1384)+tail_eval[0]
    io_seconds=sum(r['wall_seconds']for r in checkpoints);fixed=setup_seconds+io_seconds+tail_train[0]+tail_eval[0]
    lower=fixed+3693*min(r['wall_seconds']for r in full_train)+1384*min(r['wall_seconds']for r in full_eval)
    upper=fixed+3693*max(r['wall_seconds']for r in full_train)+1384*max(r['wall_seconds']for r in full_eval)
    return {'TRAIN_seconds_estimate':train_seconds,'FINAL_EVAL_seconds_estimate':eval_seconds,
        '17_checkpoint_IO_sample_seconds':io_seconds,'measured_local_setup_and_phase_fixed_seconds':setup_seconds,
        'total_seconds_estimate':setup_seconds+train_seconds+eval_seconds+io_seconds,
        'observed_full_batch_minmax_extrapolation_seconds':[lower,upper],
        'canonical_full_batches_by_issue_year':full_batch_counts,'two_hours_seconds':7200,
        'scope':'TRAIN/EVAL means weighted by actual canonical fullbatch counts classified by first issueyear; bounded samples, not measured whole epoch or guarantee. CPU whole-score review/publication and long-run thermal variation remain unmeasured.',
        'checkpoint_scope':'1 empty+16 trained-state fullIO samples with 9-step history, not actual 3694-step history'}


def current_ta_performance_physical(plan,binding,root,live):
    import copy,torch
    from gx1.audit import native_provider_hlc_learning_v1 as owner
    from gx1.audit import native_future_state_training_v1 as train
    from gx1.audit import native_future_state_m5_side_mean_cold_v1 as cold
    from gx1.audit.native_future_state_step_observer_v1 import NativeFutureStateStepObserver
    from gx1.contracts.market_state_ta_integrated_model_v1 import build_native_future_state_model
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    began=time.perf_counter();counts=dict.fromkeys(plan['limits'],0);hooks=[];model=optimizer=fresh=None
    steps=[];training=[];evaluation=[];checkpoints=[];observer=NativeFutureStateStepObserver();error=None;completed=False
    context=owner.adapter.load_context(plan['physical_metadata'])
    counts.update(feature_cache_payload_loads=1,target_archive_loads=1,truth_fields_decoded=14)
    selection=current_ta_performance_selection(context['truth']['issue_ns'],context['source_rows'],plan['canonical_schedule'])
    membership={key:selection[key]['bindings']for key in('96','256')}
    full_batch_counts={key:selection[key]['canonical_full_batches_by_issue_year']for key in('96','256')}
    owner.development_publish(root,'MEMBERSHIP.json',{'selection_rule':plan['schedule'],'membership':membership,
        'training_order':selection['training_order'],'no_labels_used_for_selection':True})
    c.future_cuda_seed_and_runtime({'recipe':plan['recipe'],'metadata':{'runtime':live}})
    model=build_native_future_state_model(input_normalization=context['normalization'],input_binding=context['input_binding'],
        architecture=plan['physical_metadata']['architecture'],device=torch.device('cuda'),train_prior=context['prior'],
        target_contract=context['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean')
    counts['model_constructions']=1;optimizer=torch.optim.AdamW(model.parameters(),**plan['recipe']['optimizer']);counts['optimizer_constructions']=1
    initial=plan['initial_reference'];fresh=cold.outside_state(model);saved=read(plan['initial_state'])['before']
    need(model.research_objective==plan['model_contract']and c.state_sha(model.state_dict())==initial['model_state_sha256']
        and c.state_sha(c.training_rng())==initial['rng_sha256']and not optimizer.state
        and all(fresh[k]==saved[k]for k in('named_modes','nonpersistent_buffer_names',
            'nonpersistent_buffers_sha256','parameter_names_sha256','grad_none')),'CURRENT_TA_FRESH_INITIAL002_FACTORY')
    cold.require_outside(fresh,fresh)
    schedule=train.seal({'logical_batches':9,'batches_per_pass':9,'update_flags':[True]*9,
        'rows':sum(len(selection['96']['batches'][j])for j in selection['training_order'])})
    trajectory=train.seal({'schema_version':'gx1_current_ta_timing_trajectory_v1','parent_MAIN_plan':plan['parent_MAIN_plan'],
        'schedule':schedule,'model_contract':plan['model_contract'],'physical_input_identity':plan['physical_input_identity'],
        'recipe':plan['recipe'],'membership':membership,'training_order':selection['training_order'],
        'runtime_compatibility':{k:live[k]for k in('gpu','library_versions')}})
    scores={'INITIAL':plan['initial_score']}
    def make():return train.make_checkpoint(model,optimizer,trajectory=trajectory,original_plan_ref=binding,
        lane='performance',cursor=len(steps),steps=copy.deepcopy(steps),scores=copy.deepcopy(scores),producer_runtime=live)
    def counter(key):
        def hook(*_):
            counts[key]+=1;need(counts[key]<=plan['limits'][key],'CURRENT_TA_FORWARD_LIMIT')
        return hook
    hooks=[model.register_forward_pre_hook(counter('model_forwards')),model.backbone.register_forward_pre_hook(counter('backbone_forwards')),
        model.readout.register_forward_pre_hook(counter('readout_forwards'))]
    setup_seconds=time.perf_counter()-began
    def cp(index):
        torch.cuda.synchronize();start=time.perf_counter();before=train.checkpoint_proof(make());outside=cold.outside_state(model)
        receipt=owner.development_checkpoint(root,'SAMPLE%03d.pt'%index,make(),counts,binding)
        after=train.checkpoint_proof(make());outside_after=cold.outside_state(model);torch.cuda.synchronize()
        need(before==after and outside==outside_after,'CURRENT_TA_CP_ALL10_OUTSIDE_IO')
        cold.require_outside(fresh,outside_after)
        record={'sample':index,'cursor':len(steps),'wall_seconds':time.perf_counter()-start,
            'checkpoint_bytes':Path(read(receipt)['checkpoint']['path']).stat().st_size,'receipt':receipt,
            'all10_unchanged':True,'outside_unchanged':True}
        checkpoints.append(record);return record
    def update(full_index,phase):
        torch.cuda.synchronize();start=time.perf_counter();take=selection['96']['batches'][full_index]
        gather=time.perf_counter();packet=owner.adapter.packet(context,take);gather_seconds=time.perf_counter()-gather
        record=c.future_cuda_step(model,optimizer,packet,plan,counts,len(steps),observer=observer)
        record['skip_update']=False;record['membership']={'full_batch_index':full_index,'issue_ns_sha256':c.digest(context['truth']['issue_ns'][take])}
        steps.append(record);counts['observer_records']=len(observer.reports);del packet
        torch.cuda.synchronize();cold.require_outside(fresh,cold.outside_state(model))
        timing={'phase':phase,'batch_index':full_index,'rows':len(take),'issue_year':int(context['truth']['issue_ns'][take[0]].astype('datetime64[ns]').astype('datetime64[Y]').astype(np.int64))+1970,'gather_wall_seconds':gather_seconds,
            'wall_seconds':time.perf_counter()-start,'timing_includes_exact_forward_loss_backward_finite_clip_AdamW_observer':True}
        if phase=='unprofiled':training.append(timing)
        return timing
    eval_expected=None;persistent_keys=None
    def evaluate(full_index,warmup):
        take=selection['256']['batches'][full_index]
        torch.cuda.synchronize();start=time.perf_counter();packet=owner.adapter.packet(context,take)
        model.eval()
        try:
            with torch.no_grad():
                output,_,activation=c.future_cuda_forward(model,packet['features'],grouped=True,equal_tf=True,capture=False)
                objective._native_future_state_output(output)
                cpu={k:v.detach().cpu()for k,v in output.items()}
                loss=objective.native_future_state_loss(model_output=output,truth=packet['truth'],
                    fold_upper_ns=train.UPPER,target_contract=context['target_contract'])
                outputs={k:c.digest(v.numpy())for k,v in cpu.items()};support=loss['count']
                checks=cold.initial_owner.forward_state_checks(model,eval_expected,persistent_keys,check_model=False)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
        finally:model.train(True)
        counts['scoring_forwards']+=1
        record={'warmup':warmup,'batch_index':full_index,'rows':len(take),'wall_seconds':elapsed,
            'issue_year':int(context['truth']['issue_ns'][take[0]].astype('datetime64[ns]').astype('datetime64[Y]').astype(np.int64))+1970,
            'output_sha256':outputs,'known_activity_cells':support,'activation':activation,'perforward_state_checks':checks,
            'timing_includes_MAIN_perforward_checks':True}
        if not warmup:evaluation.append(record)
        return record
    try:
        cp(0)
        warmup=[update(j,'warmup')for j in(0,1)]
        for j in selection['96']['selected_indices']:update(j,'unprofiled')
        fixed_start=time.perf_counter()
        allocator=train.release_phase_allocator_cache(model,optimizer,label='CURRENT_TA_TIMING_TRAIN_TO_EVAL')
        eval_before=train.checkpoint_proof(make());eval_outside=cold.outside_state(model);persistent_keys=set(model.state_dict())
        eval_expected={'named_modes':eval_outside['named_modes'],'nonpersistent_buffers_sha256':eval_outside['nonpersistent_buffers_sha256'],
            'RNG_sha256':eval_before['rng_state'],'model_state_sha256':eval_before['model_state']}
        setup_seconds+=time.perf_counter()-fixed_start
        eval_warmup=evaluate(0,True)
        for j in selection['256']['selected_indices']:evaluate(j,False)
        fixed_start=time.perf_counter()
        need(eval_before==train.checkpoint_proof(make())and eval_outside==cold.outside_state(model),'CURRENT_TA_EVAL_ALL10_OUTSIDE')
        train.release_phase_allocator_cache(model,optimizer,label='CURRENT_TA_TIMING_EVAL_TO_PROFILE')
        setup_seconds+=time.perf_counter()-fixed_start
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,profile_memory=False,with_stack=False)as profiler:
            with torch.profiler.record_function('current_TA_exact_optimizer_step'):
                profiled=update(0,'profiled')
        profiler.export_chrome_trace(str(root/'PROFILE_TRACE.json'))
        phases=[{'key':event.key,'calls':event.count,'cpu_time_total_us':event.cpu_time_total,
            'self_cpu_time_total_us':event.self_cpu_time_total,
            'device_time_total_us':event.device_time_total}for event in profiler.key_averages()]
        need(bool(phases),'CURRENT_TA_NONVACUOUS_PROFILE')
        owner.development_publish(root,'PROFILE_SUMMARY.json',{'scope':'One separately profiled B96 update; excluded from unprofiled extrapolation',
            'phases':phases,'profiled_step':profiled})
        for j in range(1,17):cp(j)
        full_proof=train.checkpoint_proof(make())
        need(counts==plan['limits']and len(steps)==len(observer.reports)==9
            and torch.cuda.max_memory_reserved()<=plan['execution']['cuda_peak_reserved_bytes_max'],'CURRENT_TA_EXACT_COMPLETED_COUNTS_VRAM')
        completed=True
        return {'counts':counts,'power_w':plan['power_w'],'membership':membership,'training_order':selection['training_order'],
            'initial_state_sha256':initial['model_state_sha256'],'initial_rng_sha256':initial['rng_sha256'],
            'final_full10_proof':full_proof,'trajectory':trajectory,'setup_seconds':setup_seconds,
            'warmup_updates':warmup,'unprofiled_training':training,'eval_warmup':eval_warmup,'unprofiled_evaluation':evaluation,
            'profiled_update':profiled,'checkpoint_IO_samples':checkpoints,
            'projection':current_ta_performance_projection(training,evaluation,checkpoints,setup_seconds,full_batch_counts),
            'allocator_boundary':allocator,'cuda_peak_reserved_bytes':int(torch.cuda.max_memory_reserved()),
            'technical_checkpoint_never_MAIN_initializer':True,'full_epoch_trained':False,'learning_qualified':False,
            'later_generalization':'NOT_MEASURED','economic_edge':'UNKNOWN'}
    except BaseException as exc:error=exc;raise
    finally:
        for hook in hooks:hook.remove()
        try:
            owner.development_publish(root,'STATE_INVARIANTS.json',{'completed':completed,'counts':counts,
                'error':None if error is None else type(error).__name__+':'+str(error),'checkpoints_completed':len(checkpoints),
                'optimizer_steps_completed':len(steps),'observer_pending':observer._pending is not None,
                'final_outside':cold.outside_state(model),'fresh_outside':fresh,'no_model_reload_as_cleanup':True})
            owner.development_publish(root,'OBSERVATIONS.json',{'reports':observer.reports,'technical_only':True})
        except BaseException as publication_error:
            if error is None:raise
            if hasattr(error,'add_note'):error.add_note('Performance STATE publication also failed: '+str(publication_error))


def current_ta_performance_bookends(plan,binding,pref,live):
    checks={
        'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit'],
        'plan':lambda:c.ref(Path(binding['path']))==binding,'policy':lambda:c.ref(POLICY)==pref,
        'sources':lambda:all(c.ref(REPO/n)['sha256']==h for n,h in plan['source_owners'].items()),
        'inputs':lambda:all(c.ref(b['path'])==b for b in plan['inputs'].values()),
        'boots':lambda:c.physical_windows_boot_id()==live['physical_windows_boot_id']
            and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==live['wsl_boot_id']}
    observed={};errors={}
    for name,check in checks.items():
        try:observed[name]=bool(check())
        except BaseException as exc:
            observed[name]=False;errors[name]={'type':type(exc).__name__,'message':str(exc)[:1000]}
    return observed,errors


def current_ta_performance_run(plan_sha):
    import sys
    from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_performance_benchmark_execution
    from gx1.audit import native_provider_hlc_learning_v1 as owner
    execution=require_native_ta_performance_benchmark_execution(plan_sha256=plan_sha)
    observed=current_ta_performance_inspect(plan_sha,True);plan=observed['plan_value'];binding=observed['plan'];pref=observed['policy']
    root=Path(observed['output_root']);live=observed['live_runtime'];root.mkdir(exist_ok=False)
    claim=owner.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':plan['run_id'],'policy_at_claim':pref,
        'execution':execution,'power_scope':observed['power_scope'],'process_identity':c.future_cpu_process_identity(),
        'remaining_invocations':0,'relaunch_allowed':False,'technical_only':True})
    began=time.monotonic();report=error=None
    def stop(*_):raise TimeoutError('CURRENT_TA_PERFORMANCE_INTERNAL_WALL_OR_SIGNAL')
    handlers={sig:signal.getsignal(sig)for sig in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for sig in handlers:signal.signal(sig,stop)
    signal.setitimer(signal.ITIMER_REAL,plan['execution']['internal_seconds'])
    try:
        allowed={str(Path(plan['inputs'][k]['path']).resolve())for k in('feature_archive','target_arrays')}
        allowed|={str(root/('SAMPLE%03d.pt'%j))for j in range(17)}
        sys.addaudithook(lambda event,args:owner.development_io_audit(allowed,event,args))
        for role,b in plan['inputs'].items():need(c.ref(b['path'])==b,'CURRENT_TA_INPUT_SHA_BEFORE:'+role)
        report=current_ta_performance_physical(plan,binding,root,live)
        need(c.common.firewall_state()['denied_attempts']==0,'CURRENT_TA_FIREWALL')
    except BaseException as exc:error=type(exc).__name__+':'+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        checks,bookend_errors=current_ta_performance_bookends(plan,binding,pref,live)
        error=error or(None if all(checks.values())else'CURRENT_TA_PERFORMANCE_BOOKEND')
        result=owner.development_publish(root,'RESULT.json',{'status':'COMPLETE_NATIVE_TA_PERFORMANCE_BENCHMARK'if error is None else'FAILED_CONSUMED',
            'plan':binding,'claim':claim,'report':report,'error':error,'bookends':checks,
            'bookend_errors':bookend_errors,'elapsed_seconds':time.monotonic()-began,'test_data_used':False,'technical_checkpoint_never_MAIN_initializer':True})
        terminal=owner.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED',
            'exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':result,
            'remaining_invocations':0,'relaunch_allowed':False})
        for sig,handler in handlers.items():signal.signal(sig,handler)
    if error is not None:raise RuntimeError(error)
    return {'result':result,'terminal':terminal}


def current_ta_performance_dispatch():
    import sys
    if not any(arg.startswith(CTP_FLAG)for arg in sys.argv[1:]):return False
    parser=argparse.ArgumentParser();parser.add_argument(CTP_FLAG,required=True);parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args();plan_sha=args.v3_m5_technical_only_performance_plan_sha256
    need(sys.argv[1:]==[CTP_FLAG,plan_sha]+(['--preflight']if args.preflight else[]),'CURRENT_TA_EXACT_CLI')
    from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_performance_benchmark_execution
    if args.preflight:
        require_native_ta_performance_benchmark_execution(plan_sha256=plan_sha)
        observed=current_ta_performance_inspect(plan_sha,False)
        print(json.dumps({'status':'PREFLIGHT_CURRENT_TA_PERFORMANCE_METADATA_ONLY','plan':observed['plan'],
            'policy':observed['policy'],'power_scope':observed['power_scope'],'models':0,'optimizers':0,
            'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':False}))
    else:print(json.dumps(current_ta_performance_run(plan_sha),sort_keys=True))
    return True
# END GX1 CURRENT TA PERFORMANCE 20261129 001
if __name__=='__main__':main()
