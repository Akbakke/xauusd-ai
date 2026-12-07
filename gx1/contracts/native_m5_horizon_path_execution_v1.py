"""Exact opt-in H48 native execution; no data/model work or implicit authority."""
from __future__ import annotations
import hashlib,json,os,re,sys
from pathlib import Path
from gx1.contracts import gx1_capped_execution_v1 as guards

SCHEMA='gx1_native_m5_horizon_path_v1_plan'
REVERSE_SCHEMA='gx1_native_m5_horizon_path_reverse_order_v1_plan'
REVERSE_ORDER_IDENTITY='reverse_whole_TRAIN_batches_v1'
REVERSE_NAMES={role:'M5_HORIZON_PATH_'+label+'_20261207_002'for role,label in
               (('warm','WARM'),('cold','COLD'),('scientific','SCI'))}
MODEL_FUNCTION='native_m5_horizon_path_mean'
PROFILE='native_m5_horizon_path_cuda_v1'
PREFIX='GX1_NATIVE_M5_HORIZON_PATH'
WORKER='gx1/audit/native_m5_horizon_path_study_v1.py'
REPO=Path('/home/andre2/src/GX1_CURRENT')
EVIDENCE=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
ROLES=('initial','warm','cold','scientific')
ROLE_CEILINGS={'initial':1800,'warm':900,'cold':900,'scientific':12000}
TRAIN_ROWS=354550
TRAIN_BATCH_ROWS=96
EVAL_BATCH_ROWS=256
HORIZON_MINUTES=list(range(5,241,5))


def need(ok,reason):
    if not bool(ok):raise ValueError('NATIVE_M5_HORIZON_EXECUTION_'+reason)


def _pairs(items):
    out={}
    for k,v in items:
        need(k not in out,'DUPLICATE_JSON_KEY');out[k]=v
    return out


def read_plan(path,sha256):
    p=Path(path)
    need(type(sha256)is str and re.fullmatch('[0-9a-f]{64}',sha256)
         and p.is_file()and not p.is_symlink()and p.resolve()==p,'CANONICAL_PLAN')
    raw=p.read_bytes();need(hashlib.sha256(raw).hexdigest()==sha256,'PLAN_SHA')
    return json.loads(raw,object_pairs_hook=_pairs,
        parse_constant=lambda _:(_ for _ in()).throw(ValueError('NONFINITE_JSON')))


def execution_profile(role,outer_seconds):
    need(type(role)is str and role in ROLES and type(outer_seconds)is int
         and 30<outer_seconds<=ROLE_CEILINGS[role],'BOUNDED_ROLE_DEADLINE')
    return {**guards.full_direction_cuda_probe_execution(),
            'outer_seconds':outer_seconds,'internal_seconds':outer_seconds-30}


def launch_facts(path,sha256):
    p=read_plan(path,sha256);role=p.get('role');label='SCI'if role=='scientific'else str(role).upper()
    name=p.get('name','')
    need(role in ROLES and re.fullmatch('M5_HORIZON_PATH_'+label+r'_[0-9]{8}_(?!000)[0-9]{3}',name)
         and Path(path)==EVIDENCE/(name+'_PLAN.json')
         and p.get('schema_version')in(SCHEMA,REVERSE_SCHEMA)and p.get('kind')==p.get('model_function')==MODEL_FUNCTION
         and p.get('profile')==PROFILE and p.get('stage')==name.lower()
         and p.get('output_root')==str(EVIDENCE/name)
         and type(p.get('max_invocations'))is int and p['max_invocations']==1,'PLAN_IDENTITY')
    if is_reverse(p):
        need(role in REVERSE_NAMES and name==REVERSE_NAMES[role]
             and p.get('training_order_identity')==REVERSE_ORDER_IDENTITY,'EXACT_REVERSE_ORDER_IDENTITY')
    else:need('training_order_identity'not in p,'NO_REVERSE_IDENTITY_ON_OLD_SCHEMA')
    execution=execution_profile(role,p['execution']['outer_seconds'])
    need(p['execution']==execution and p.get('training_authorized')is(role!='initial')
         and p.get('scientific_fit_authorized')is(role=='scientific')
         and all(p.get(k)is False for k in('M1_used','GC_used','TEST_read_allowed',
              'Entry_Exit_broker_orders_spending_promotion_authority')),'EXACT_PLAN')
    root=Path(p['output_root'])
    need(root.resolve()==root and not root.exists()and not root.is_symlink(),'FRESH_ROOT')
    return {'role':role,'execution':execution,'name':name,'output_root':str(root)}


def recipe_geometry(recipe):
    need(type(recipe)is dict and recipe['train_batch_rows']==96 and recipe['eval_batch_rows']==256
         and recipe['passes']==1 and recipe['scheduler']is None
         and recipe['checkpoint_every_logical_batches']==256 and 'checkpoint_every_optimizer_updates'not in recipe,'ONE_FULL_TRAIN_PASS_RECIPE')
    n=TRAIN_ROWS;b=(n+95)//96
    return b,n-(b-1)*96


def is_reverse(plan):return plan.get('schema_version')==REVERSE_SCHEMA


def batch_order(recipe,*,reverse=False):
    need(type(reverse)is bool,'ORDER_FLAG')
    batches,_=recipe_geometry(recipe)
    return list(range(batches-1,-1,-1))if reverse else list(range(batches))


def role_limits(role,recipe,update_flags,*,reverse=False):
    need(role in ROLES and type(reverse)is bool and(not reverse or role!='initial'),'ROLE')
    batches,tail=recipe_geometry(recipe)
    need(type(update_flags)is list and len(update_flags)==batches
         and all(type(v)is bool for v in update_flags),'BATCH_UPDATE_FLAGS')
    ev=(TRAIN_ROWS+EVAL_BATCH_ROWS-1)//EVAL_BATCH_ROWS
    selected=[update_flags[-1],update_flags[0]]if reverse else[update_flags[0],update_flags[-1]]
    updates=0 if role=='initial'else int(selected[-1])if role=='cold'else sum(selected)if role=='warm'else sum(update_flags)
    need(role not in('warm','cold')or selected[0],'WARM_FIRST_BATCH_SUPPORTED')
    forward,rows={'initial':(batches,TRAIN_ROWS),'warm':(3,96+tail+96),
        'cold':(1,96 if reverse else tail),'scientific':(batches+ev,2*TRAIN_ROWS)}[role]
    checkpoints={'initial':1,'warm':2,'cold':1,
        'scientific':batches//256+int(batches%256!=0)}[role]
    out=dict.fromkeys(('normalization_fits','target_statistics_fits','prior_fits','calibration_fits',
        'HPO_trials','SCORE_rows','TEST_rows','M1_rows','GC_rows','raw_feature_materializations',
        'scheduler_updates','EMA_updates'),0)
    out.update(model_constructions=1,context_loads=1,feature_archive_decodes=1,feature_arrays_decoded=27,
        target_archive_decodes=1,target_arrays_decoded=5,NN_forwards=forward,provider_packet_gathers=forward,
        forward_rows=rows,optimizer_constructions=int(role!='initial'),optimizer_updates=updates,
        backward_calls=updates+int(role=='warm'),gradient_probe_calls=int(role=='warm'),
        direct_loss_autograd_calls=int(role=='warm'),model_fits=int(role=='scientific'),
        checkpoint_loads=int(role=='cold'),model_restores=1 if role in('initial','cold')else 0,
        checkpoint_writes=checkpoints,checkpoint_readbacks=checkpoints,
        checkpoint_prepublication_roundtrips=checkpoints,
        prediction_archive_writes=int(role in('initial','scientific')),
        prediction_archive_readbacks=int(role in('initial','scientific')),
        prediction_prepublication_validations=int(role in('initial','scientific')),
        score_calls=int(role in('initial','scientific')),
        logical_batches_consumed=0 if role=='initial'else 1 if role=='cold'else 2 if role=='warm'else batches,
        all_null_batches=0 if role=='initial'else int(not selected[-1])if role=='cold'
            else 2-sum(selected)if role=='warm'else batches-sum(update_flags))
    return out


def checkpoint_names(role,recipe):
    batches,_=recipe_geometry(recipe)
    if role=='initial':return ['INITIAL']
    if role=='warm':return ['CURSOR001','REFERENCE_CURSOR002']
    if role=='cold':return ['REPLAYED_CURSOR002']
    return ['CURSOR'+str(i).zfill(6)for i in range(256,batches,256)]+['FINAL'+str(batches).zfill(6)]


def output_names(role,recipe):
    values=['CLAIM.json','RESULT.json','TERMINAL.json']
    for name in checkpoint_names(role,recipe):
        values.append(name+'.pt')
        if role!='initial':values.append(name+'_RECEIPT.json')
    if role in('initial','scientific'):values.append('INITIAL_PREDICTIONS.npz'if role=='initial'else'TRAIN_FINAL.npz')
    return sorted(values)


def physical_io(plan):
    counts={plan['inputs']['feature_archive']['path']:4,plan['inputs']['target_arrays']['path']:3}
    if plan['role']=='cold':counts[plan['inputs']['restore_checkpoint']['path']]=4
    for name in checkpoint_names(plan['role'],plan['recipe']):counts[str(Path(plan['output_root'])/(name+'.pt'))]=2
    if plan['role']in('initial','scientific'):
        name='INITIAL_PREDICTIONS.npz'if plan['role']=='initial'else'TRAIN_FINAL.npz'
        counts[str(Path(plan['output_root'])/name)]=3
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def environment_binding(path,sha256,role,execution):
    expected={PREFIX:'true',PREFIX+'_ROLE':role,PREFIX+'_PLAN_JSON':str(path),PREFIX+'_PLAN_SHA256':sha256,
        'GX1_CAPPED_CLASS':'trainer','GX1_CUDA_PRODUCER_GUARD':'false','GX1_TRAINER_DEVICE':'cuda',
        'GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_CAPPED_MEMORY_BYTES':str(20*1024**3),
        'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'128',
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    fields={'MAX_WALL_SECONDS':execution['outer_seconds'],'MODEL_MAX_WALL_SECONDS':execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,
        'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+k:str(v)for k,v in fields.items()})
    return expected


def require_execution(path,sha256,role,*,bound_metadata,environ=None,argv=None,executable=None,cwd=None,
                      trainer_check=None,power_check=None):
    facts=launch_facts(path,sha256);plan=read_plan(path,sha256)
    args=sys.argv if argv is None else argv
    preflight=args[-1:]==['--preflight']
    expected_args=['--plan-json',str(path),'--plan-sha256',sha256]+(['--preflight']if preflight else[])
    need(facts['role']==role and Path(Path.cwd()if cwd is None else cwd)==REPO
         and Path(sys.executable if executable is None else executable).absolute()==REPO/'.venv/bin/python'
         and len(args)==len(expected_args)+1 and Path(args[0]).resolve()==REPO/WORKER
         and args[1:]==expected_args,'EXACT_CLI')
    need(type(bound_metadata)is dict and bound_metadata.get('plan')=={'path':str(path),'sha256':sha256}
         and bound_metadata.get('plan_value')==plan and bound_metadata.get('preflight')is preflight
         and bound_metadata.get('output_root')==facts['output_root']
         and type(bound_metadata.get('policy'))is dict and type(bound_metadata.get('payload_guard'))is dict,
         'INSPECTED_METADATA')
    env=os.environ if environ is None else environ
    expected=environment_binding(path,sha256,role,facts['execution'])
    need(all(not k.startswith(PREFIX)or k in expected for k in env)
         and all(v in('false','')for k,v in env.items()if k.startswith('GX1_NATIVE_')and not k.startswith(PREFIX))
         and all(env.get(k)==v for k,v in expected.items()),'EXACT_PROTECTED_ENV')
    need(type(plan['metadata']['runtime'])is dict and type(bound_metadata['live_runtime'])is dict
         and set(plan['metadata']['runtime'])==set(bound_metadata['live_runtime'])
         and all(plan['metadata']['runtime'][k]==bound_metadata['live_runtime'][k]
             for k in plan['metadata']['runtime']if k!='observed_utc'),'LIVE_RUNTIME_BINDING')
    execution=(trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power=(power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(bound_metadata)
    need(type(power)is dict and power.get('exact_power_verified_before_NN')is True
         and type(power.get('target_power_limit_w'))is int and power['target_power_limit_w']==200,
         'SIGNED_AND_NVML_ACTUAL_200W')
    return {**execution,'plan':bound_metadata['plan'],'role':role,'preflight':preflight,
        'execution':facts['execution'],'power_proof':power,'actual_start_verified_before_NN':True,
        'training_authority_granted':not preflight and role!='initial',
        'bounded_update_authority_granted':not preflight and role in('warm','cold'),
        'scientific_fit_authority_granted':not preflight and role=='scientific'}
