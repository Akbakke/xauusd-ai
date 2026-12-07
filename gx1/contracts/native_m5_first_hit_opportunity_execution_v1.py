"""Exact INITIAL-only first-hit native execution; no data/model work at import."""
from __future__ import annotations
import copy
import hashlib,json,os,re,sys
from pathlib import Path
from gx1.contracts import gx1_capped_execution_v1 as guards

SCHEMA='gx1_native_m5_first_hit_opportunity_initial_v1_plan'
MODEL_FUNCTION='native_m5_first_hit_opportunity'
PROFILE='native_m5_first_hit_opportunity_cuda_v1'
PREFIX='GX1_NATIVE_M5_FIRST_HIT_OPPORTUNITY'
WORKER='gx1/audit/native_m5_first_hit_opportunity_study_v1.py'
REPO=Path('/home/andre2/src/GX1_CURRENT')
EVIDENCE=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
NAME='M5_FIRST_HIT_TASK_INITIAL_20261207_001'
ROLES=('initial',)
TRAIN_ROWS=354550
TRAIN_BATCH_ROWS=96
EVAL_BATCH_ROWS=256
HORIZON_MINUTES=list(range(5,241,5))
SCOPE={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_NATIVE_INITIAL_SOURCE_SCOPE_20261207_001.json', 'sha256': 'cc4cf5c711c8bb1e163dd841d059648495d5afba8ee223f6ce28d8460d046b68'}
INITIAL_EXECUTION={'CPU_package_stop_W': 125, 'CPU_stop_C': 80, 'GPU_core_stop_C': 75, 'GPU_draw_stop_W': 250, 'GPU_memory_stop_C': 80, 'GPU_power_limit_W': 250, 'class': 'trainer', 'cpu_affinity': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18], 'cuda_peak_reserved_bytes_max': 12884901888, 'device': 'cuda:0', 'host_min_available_bytes': 8589934592, 'host_min_commit_headroom_bytes': 8589934592, 'internal_seconds': 1770, 'kill_after_seconds': 10, 'memory': '20G', 'numerical_threads': 8, 'outer_seconds': 1800, 'swap': '512M', 'tasks_max': 128, 'watchdog_interval_seconds': 1}
INITIAL_LIMITS={'EMA_updates': 0, 'GC_rows': 0, 'HPO_trials': 0, 'M1_rows': 0, 'NN_forwards': 3694, 'SCORE_rows': 0, 'TEST_rows': 0, 'all_null_batches': 0, 'backward_calls': 0, 'calibration_fits': 0, 'checkpoint_loads': 0, 'checkpoint_prepublication_roundtrips': 1, 'checkpoint_readbacks': 1, 'checkpoint_writes': 1, 'context_loads': 1, 'direct_loss_autograd_calls': 0, 'feature_archive_decodes': 1, 'feature_arrays_decoded': 27, 'forward_rows': 354550, 'gradient_probe_calls': 0, 'logical_batches_consumed': 0, 'model_constructions': 1, 'model_fits': 0, 'model_restores': 1, 'normalization_fits': 0, 'optimizer_constructions': 0, 'optimizer_updates': 0, 'prediction_archive_readbacks': 1, 'prediction_archive_writes': 1, 'prediction_prepublication_validations': 1, 'prior_fits': 0, 'provider_packet_gathers': 3694, 'raw_feature_materializations': 0, 'scheduler_updates': 0, 'score_calls': 1, 'target_archive_decodes': 1, 'target_arrays_decoded': 9, 'target_statistics_fits': 0}
INITIAL_OUTPUTS=['CLAIM.json', 'INITIAL.pt', 'INITIAL_PREDICTIONS.npz', 'RESULT.json', 'TERMINAL.json']
RECIPE={'allocator_phase_policy': {'boundaries': 'score_to_train_train_to_score_score_to_final_diagnostics_and_changed_diagnostic_shape', 'function': 'release_phase_allocator_cache', 'peak_reset': False, 'per_step': False, 'unused_cache_only': True}, 'checkpoint_every_logical_batches': 256, 'eval_batch_rows': 256, 'gradient_clip_norm': 1.0, 'optimizer': {'amsgrad': False, 'betas': [0.9, 0.999], 'capturable': False, 'differentiable': False, 'eps': 1e-08, 'foreach': None, 'fused': None, 'lr': 0.0001, 'maximize': False, 'weight_decay': 0.0001}, 'passes': 1, 'scheduler': None, 'seed': 20260911, 'train_batch_rows': 96}


def need(ok,reason):
    if not bool(ok):raise ValueError('NATIVE_M5_FIRST_HIT_EXECUTION_'+reason)


def _pairs(items):
    out={}
    for key,value in items:
        need(key not in out,'DUPLICATE_JSON_KEY');out[key]=value
    return out


def _typed_ref(value):
    need(type(value)is dict and set(value)=={'path','sha256'}and type(value['path'])is str
         and Path(value['path']).is_absolute()and type(value['sha256'])is str
         and re.fullmatch('[0-9a-f]{64}',value['sha256']),'TYPED_REF')
    return value


def read_plan(path,sha256):
    p=Path(path)
    need(type(sha256)is str and re.fullmatch('[0-9a-f]{64}',sha256)
         and p.is_absolute()and p.is_file()and not p.is_symlink()and p.resolve()==p,'CANONICAL_PLAN')
    raw=p.read_bytes();need(hashlib.sha256(raw).hexdigest()==sha256,'PLAN_SHA')
    return json.loads(raw,object_pairs_hook=_pairs,
        parse_constant=lambda _:(_ for _ in()).throw(ValueError('NONFINITE_JSON')))


def execution_profile(role='initial',outer_seconds=1800):
    need(role=='initial'and type(role)is str and type(outer_seconds)is int and outer_seconds==1800,'INITIAL_ONLY_DEADLINE')
    value={**guards.full_direction_cuda_probe_execution(),'outer_seconds':outer_seconds,'internal_seconds':outer_seconds-30}
    need(value==INITIAL_EXECUTION,'UNCHANGED_GUARD_PROFILE')
    return value


def recipe_geometry(recipe=None):
    need(recipe is None or recipe==RECIPE,'EXACT_INITIAL_RECIPE')
    batches=(TRAIN_ROWS+TRAIN_BATCH_ROWS-1)//TRAIN_BATCH_ROWS
    return batches,TRAIN_ROWS-(batches-1)*TRAIN_BATCH_ROWS


def batch_order(recipe=None):return list(range(recipe_geometry(recipe)[0]))


def role_limits(role='initial',recipe=None,update_flags=None):
    need(type(role)is str and role=='initial','INITIAL_ONLY_ROLE')
    batches,_=recipe_geometry(recipe)
    need(update_flags is None or type(update_flags)is list and len(update_flags)==batches
         and all(type(v)is bool for v in update_flags),'BATCH_SUPPORT_FLAGS')
    return copy.deepcopy(INITIAL_LIMITS)


def checkpoint_names(role='initial',recipe=None):
    need(role=='initial','INITIAL_ONLY_ROLE');recipe_geometry(recipe);return ['INITIAL']


def output_names():return sorted(INITIAL_OUTPUTS)


def physical_io(plan):
    need(plan.get('role')=='initial'and plan.get('name')==NAME
         and plan.get('output_root')==str(EVIDENCE/NAME),'INITIAL_ONLY_IO')
    counts={plan['inputs']['feature_archive']['path']:4,plan['inputs']['target_arrays']['path']:3,
        str(EVIDENCE/NAME/'INITIAL.pt'):2,str(EVIDENCE/NAME/'INITIAL_PREDICTIONS.npz'):3}
    need(len(counts)==4,'DISTINCT_PAYLOAD_PATHS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def launch_facts(path,sha256):
    p=read_plan(path,sha256)
    need(p.get('role')=='initial'and p.get('name')==NAME and Path(path)==EVIDENCE/(NAME+'_PLAN.json')
         and p.get('schema_version')==SCHEMA and p.get('kind')==p.get('model_function')==MODEL_FUNCTION
         and p.get('profile')==PROFILE and p.get('stage')==NAME.lower()
         and p.get('output_root')==str(EVIDENCE/NAME)
         and type(p.get('max_invocations'))is int and p['max_invocations']==1,'PLAN_IDENTITY')
    need(type(p.get('inputs'))is dict and p['inputs'].get('scope_authorization')==SCOPE
         and type(p.get('source_owners'))is dict and WORKER in p['source_owners'],'SCOPE_AND_SOURCE')
    operator=_typed_ref(p.get('operator'));q=_typed_ref(p.get('source_qualification'))
    need(operator['path']==str(REPO/WORKER)and operator['sha256']==p['source_owners'][WORKER]
         and Path(q['path']).parent==EVIDENCE and Path(q['path']).suffix=='.json','CANONICAL_WORKER_AND_SOURCE_Q')
    execution=execution_profile('initial',p['execution']['outer_seconds'])
    need(p['execution']==execution and p.get('recipe')==RECIPE and p.get('limits')==role_limits('initial',p['recipe'])
         and all(type(v)is int for v in p['limits'].values())and p.get('output_names')==output_names()
         and all(p.get(key)is False for key in('training_authorized','scientific_fit_authorized',
             'bounded_optimizer_updates_authorized','TEST_authorized','run_authority','M1_used','GC_used',
             'TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority'))
         and 'training_order_identity'not in p,'INITIAL_ONLY_NO_TRAINING_PLAN')
    need(p.get('physical_io')==physical_io(p),'EXACT_PHYSICAL_IO')
    root=Path(p['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'FRESH_ROOT')
    return {'role':'initial','execution':execution,'name':NAME,'output_root':str(root)}


def environment_binding(path,sha256,role,execution):
    need(role=='initial'and execution==execution_profile(),'INITIAL_ONLY_ENVIRONMENT')
    expected={PREFIX:'true',PREFIX+'_ROLE':'initial',PREFIX+'_PLAN_JSON':str(path),PREFIX+'_PLAN_SHA256':sha256,
        'GX1_CAPPED_CLASS':'trainer','GX1_CUDA_PRODUCER_GUARD':'false','GX1_TRAINER_DEVICE':'cuda',
        'GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_CAPPED_MEMORY_BYTES':str(20*1024**3),
        'GX1_CAPPED_SWAP_BYTES':str(512*1024**2),'GX1_CAPPED_TASKS_MAX':'128',
        'GX1_POWER_BENCHMARK_SCOPE_JSON':'','GX1_POWER_BENCHMARK_SCOPE_SHA256':''}
    fields={'MAX_WALL_SECONDS':execution['outer_seconds'],'MODEL_MAX_WALL_SECONDS':execution['internal_seconds'],
        'ATTENDED_STAGE_REQUIRED':'false','GPU_INDEX':0,'GPU_MAX_POWER_LIMIT_W':250,'GPU_MAX_POWER_DRAW_W':250,
        'GPU_MAX_CORE_TEMP_C':75,'GPU_MAX_MEMORY_TEMP_C':80,'GPU_MAX_MEMORY_USED_MIB':12288,
        'GPU_MONITOR_INTERVAL_SECONDS':1,'CPU_MAX_TEMP_C':80,'CPU_MAX_PACKAGE_POWER_W':125,
        'HOST_MIN_AVAILABLE_MEMORY_BYTES':8589934592,'HOST_MIN_COMMIT_HEADROOM_BYTES':8589934592}
    expected.update({'GX1_TRAINER_'+key:str(value)for key,value in fields.items()})
    return expected


def require_execution(path,sha256,role,*,bound_metadata,environ=None,argv=None,executable=None,cwd=None,
                      trainer_check=None,power_check=None):
    facts=launch_facts(path,sha256);plan=read_plan(path,sha256)
    args=sys.argv if argv is None else argv;preflight=args[-1:]==['--preflight']
    expected_args=['--plan-json',str(path),'--plan-sha256',sha256]+(['--preflight']if preflight else[])
    need(type(role)is str and role=='initial'and facts['role']==role
         and Path(Path.cwd()if cwd is None else cwd)==REPO
         and Path(sys.executable if executable is None else executable).absolute()==REPO/'.venv/bin/python'
         and len(args)==len(expected_args)+1 and Path(args[0])==REPO/WORKER
         and Path(args[0]).resolve()==REPO/WORKER and args[1:]==expected_args,'EXACT_CLI')
    need(type(bound_metadata)is dict and bound_metadata.get('plan')=={'path':str(path),'sha256':sha256}
         and bound_metadata.get('plan_value')==plan and bound_metadata.get('preflight')is preflight
         and bound_metadata.get('output_root')==facts['output_root']
         and type(bound_metadata.get('policy'))is dict and type(bound_metadata.get('payload_guard'))is dict
         and type(bound_metadata['payload_guard'].get('physical_payload_opens'))is dict
         and type(bound_metadata.get('documents'))is dict,'INSPECTED_METADATA')
    env=os.environ if environ is None else environ;expected=environment_binding(path,sha256,role,facts['execution'])
    need(all(not key.startswith(PREFIX)or key in expected for key in env)
         and all(value in('false','')for key,value in env.items()if key.startswith('GX1_NATIVE_')and not key.startswith(PREFIX))
         and all(env.get(key)==value for key,value in expected.items()),'EXACT_PROTECTED_ENV')
    need(type(plan['metadata']['runtime'])is dict and type(bound_metadata.get('live_runtime'))is dict
         and set(plan['metadata']['runtime'])==set(bound_metadata['live_runtime'])
         and all(plan['metadata']['runtime'][key]==bound_metadata['live_runtime'][key]
             for key in plan['metadata']['runtime']if key!='observed_utc'),'LIVE_RUNTIME_BINDING')
    execution=(trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power=(power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(bound_metadata)
    need(type(power)is dict and power.get('exact_power_verified_before_NN')is True
         and type(power.get('target_power_limit_w'))is int and power['target_power_limit_w']==200,'SIGNED_AND_NVML_ACTUAL_200W')
    return {**execution,'plan':bound_metadata['plan'],'role':'initial','preflight':preflight,
        'execution':facts['execution'],'power_proof':power,'actual_start_verified_before_NN':True,
        'initial_baseline_authority_granted':not preflight,'training_authority_granted':False,
        'bounded_update_authority_granted':False,'scientific_fit_authority_granted':False}
