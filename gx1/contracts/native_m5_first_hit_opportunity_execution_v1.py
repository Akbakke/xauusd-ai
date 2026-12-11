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


# Separate training campaign. The consumed INITIAL owner above is unchanged.
TRAINING_SCHEMA='gx1_native_m5_first_hit_opportunity_training_v1_plan'
TRAINING_PROFILE='native_m5_first_hit_opportunity_training_cuda_v1'
TRAINING_SCOPE={'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_NATIVE_TRAINING_SOURCE_SCOPE_20261207_001.json', 'sha256': 'b8c3a0633af3d23e61532bbea15f4d4a0077334e6490f5945eeb4f4de3b44220'}
TRAINING_NAMES={'cold': 'M5_FIRST_HIT_TASK_COLD_20261207_001', 'scientific': 'M5_FIRST_HIT_TASK_SCI_20261207_001', 'warm': 'M5_FIRST_HIT_TASK_WARM_20261207_001'}
TRAINING_ENVELOPES={'cold': {'CPU_package_stop_W': 125, 'CPU_stop_C': 80, 'GPU_core_stop_C': 75, 'GPU_draw_stop_W': 250, 'GPU_memory_stop_C': 80, 'GPU_power_limit_W': 250, 'class': 'trainer', 'cpu_affinity': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18], 'cuda_peak_reserved_bytes_max': 12884901888, 'device': 'cuda:0', 'host_min_available_bytes': 8589934592, 'host_min_commit_headroom_bytes': 8589934592, 'internal_seconds': 870, 'kill_after_seconds': 10, 'memory': '20G', 'numerical_threads': 8, 'outer_seconds': 900, 'swap': '512M', 'tasks_max': 128, 'watchdog_interval_seconds': 1}, 'scientific': {'CPU_package_stop_W': 125, 'CPU_stop_C': 80, 'GPU_core_stop_C': 75, 'GPU_draw_stop_W': 250, 'GPU_memory_stop_C': 80, 'GPU_power_limit_W': 250, 'class': 'trainer', 'cpu_affinity': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18], 'cuda_peak_reserved_bytes_max': 12884901888, 'device': 'cuda:0', 'host_min_available_bytes': 8589934592, 'host_min_commit_headroom_bytes': 8589934592, 'internal_seconds': 8970, 'kill_after_seconds': 10, 'memory': '20G', 'numerical_threads': 8, 'outer_seconds': 9000, 'swap': '512M', 'tasks_max': 128, 'watchdog_interval_seconds': 1}, 'warm': {'CPU_package_stop_W': 125, 'CPU_stop_C': 80, 'GPU_core_stop_C': 75, 'GPU_draw_stop_W': 250, 'GPU_memory_stop_C': 80, 'GPU_power_limit_W': 250, 'class': 'trainer', 'cpu_affinity': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18], 'cuda_peak_reserved_bytes_max': 12884901888, 'device': 'cuda:0', 'host_min_available_bytes': 8589934592, 'host_min_commit_headroom_bytes': 8589934592, 'internal_seconds': 870, 'kill_after_seconds': 10, 'memory': '20G', 'numerical_threads': 8, 'outer_seconds': 900, 'swap': '512M', 'tasks_max': 128, 'watchdog_interval_seconds': 1}}
TRAINING_CURRENT_LIMITS={'cold': {'EMA_updates': 0, 'GC_rows': 0, 'HPO_trials': 0, 'M1_rows': 0, 'NN_forwards': 1, 'SCORE_rows': 0, 'TEST_rows': 0, 'all_null_batches': 0, 'backward_calls': 1, 'calibration_fits': 0, 'checkpoint_loads': 1, 'checkpoint_prepublication_roundtrips': 1, 'checkpoint_readbacks': 1, 'checkpoint_writes': 1, 'context_loads': 1, 'direct_loss_autograd_calls': 0, 'feature_archive_decodes': 1, 'feature_arrays_decoded': 27, 'forward_rows': 22, 'gradient_probe_calls': 0, 'logical_batches_consumed': 1, 'model_constructions': 1, 'model_fits': 0, 'model_restores': 1, 'normalization_fits': 0, 'optimizer_constructions': 1, 'optimizer_updates': 1, 'prediction_archive_readbacks': 0, 'prediction_archive_writes': 0, 'prediction_prepublication_validations': 0, 'prior_fits': 0, 'provider_packet_gathers': 1, 'raw_feature_materializations': 0, 'scheduler_updates': 0, 'score_calls': 0, 'target_archive_decodes': 1, 'target_arrays_decoded': 9, 'target_statistics_fits': 0}, 'scientific': {'EMA_updates': 0, 'GC_rows': 0, 'HPO_trials': 0, 'M1_rows': 0, 'NN_forwards': 7388, 'SCORE_rows': 0, 'TEST_rows': 0, 'all_null_batches': 0, 'backward_calls': 3694, 'calibration_fits': 0, 'checkpoint_loads': 0, 'checkpoint_prepublication_roundtrips': 15, 'checkpoint_readbacks': 15, 'checkpoint_writes': 15, 'context_loads': 1, 'direct_loss_autograd_calls': 0, 'feature_archive_decodes': 1, 'feature_arrays_decoded': 27, 'forward_rows': 709100, 'gradient_probe_calls': 0, 'logical_batches_consumed': 3694, 'model_constructions': 1, 'model_fits': 1, 'model_restores': 0, 'normalization_fits': 0, 'optimizer_constructions': 1, 'optimizer_updates': 3694, 'prediction_archive_readbacks': 1, 'prediction_archive_writes': 1, 'prediction_prepublication_validations': 1, 'prior_fits': 0, 'provider_packet_gathers': 7388, 'raw_feature_materializations': 0, 'scheduler_updates': 0, 'score_calls': 1, 'target_archive_decodes': 1, 'target_arrays_decoded': 9, 'target_statistics_fits': 0}, 'warm': {'EMA_updates': 0, 'GC_rows': 0, 'HPO_trials': 0, 'M1_rows': 0, 'NN_forwards': 3, 'SCORE_rows': 0, 'TEST_rows': 0, 'all_null_batches': 0, 'backward_calls': 3, 'calibration_fits': 0, 'checkpoint_loads': 0, 'checkpoint_prepublication_roundtrips': 2, 'checkpoint_readbacks': 2, 'checkpoint_writes': 2, 'context_loads': 1, 'direct_loss_autograd_calls': 1, 'feature_archive_decodes': 1, 'feature_arrays_decoded': 27, 'forward_rows': 214, 'gradient_probe_calls': 1, 'logical_batches_consumed': 2, 'model_constructions': 1, 'model_fits': 0, 'model_restores': 0, 'normalization_fits': 0, 'optimizer_constructions': 1, 'optimizer_updates': 2, 'prediction_archive_readbacks': 0, 'prediction_archive_writes': 0, 'prediction_prepublication_validations': 0, 'prior_fits': 0, 'provider_packet_gathers': 3, 'raw_feature_materializations': 0, 'scheduler_updates': 0, 'score_calls': 0, 'target_archive_decodes': 1, 'target_arrays_decoded': 9, 'target_statistics_fits': 0}}
TRAINING_RECIPE={'allocator_phase_policy': {'boundaries': 'score_to_train_train_to_score_score_to_final_diagnostics_and_changed_diagnostic_shape', 'function': 'release_phase_allocator_cache', 'peak_reset': False, 'per_step': False, 'unused_cache_only': True}, 'checkpoint_every_logical_batches': 256, 'eval_batch_rows': 256, 'gradient_clip_norm': 1.0, 'optimizer': {'amsgrad': False, 'betas': [0.9, 0.999], 'capturable': False, 'differentiable': False, 'eps': 1e-08, 'foreach': None, 'fused': None, 'lr': 0.0001, 'maximize': False, 'weight_decay': 0.0001}, 'passes': 1, 'scheduler': None, 'seed': 20260911, 'train_batch_rows': 96}
TRAINING_INITIAL_REFS={'recipe_reference': {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_TASK_INITIAL_20261207_001_PLAN.json', 'sha256': 'c7f6593a717306a338b98efb10b176bcc1f2fdefe1687261e9f7ace37367ad17'}, 'initial_result': {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_TASK_INITIAL_20261207_001/RESULT.json', 'sha256': '46f957bea2aee2f753dbbba901f134337a790eeab431eebef4b9ea418df0aee2'}, 'initial_terminal': {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_TASK_INITIAL_20261207_001/TERMINAL.json', 'sha256': '6ddce5abb54652621ec54758b3436d228a9fdabb5cd9294358d066937e1a746b'}}
TRAINING_DATA_REFS={'data_result': {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_TASK_DATA_20261207_001/RESULT.json', 'sha256': 'be325aa01ce66b7f4272ef69df73d621da2d2787fdb5ff15e433f011e3da93ea'}, 'target_arrays': {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_TASK_DATA_20261207_001/FIRST_HIT_TARGETS.npz', 'sha256': 'b60c74cda094351e98f4f03c1e4456baaa9e29f545e969801257559d7c38c236'}, 'target_certificate': {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_TASK_DATA_20261207_001/TARGET_CERTIFICATE.json', 'sha256': 'f1e4bcf266fcda5812d5ac403ff5a4126173416d9c2dce4df82704e9d79d03c2'}, 'task_contract': {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_TASK_DATA_20261207_001/TASK_CONTRACT.json', 'sha256': 'cf44e3446d1ddcde9b10d98ccdf9301d2f0ee3fce60b43a43e547b3bf187fd9e'}, 'fit_statistics': {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_TASK_DATA_20261207_001/FIT_STATISTICS.json', 'sha256': 'cda36248aeee7e06716c6273456bdb684639e1293e13da429651bbd4d8e56dd9'}, 'data_qualification': {'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/M5_FIRST_HIT_TASK_DATA_20261207_001/DATA_QUALIFICATION.json', 'sha256': '7103d8d8afbc3431e787ad3930966fa75bea5279738fc23fc99c94c8379f31e5'}}
TRAINING_ROLES=('warm','cold','scientific')
TRAINING_FINAL_BATCH_ROWS=96
TRAINING_CORE_INPUTS={'scope_authorization','data_result','data_terminal','data_qualification','target_arrays','target_certificate','task_contract','fit_statistics','feature_snapshot','feature_archive','normalization','input_binding','recipe_reference'}
TRAINING_COLD_INPUTS={'restore_plan','restore_result','restore_terminal','restore_receipt','reference_receipt','restore_checkpoint'}
TRAINING_SCI_INPUTS={'warm_plan','warm_result','warm_terminal','cold_plan','cold_result','cold_terminal','warm_restore_receipt','warm_reference_receipt','cold_replay_receipt'}


def is_training(plan):
    if is_dynamic_training(plan):return True
    if is_joint_training(plan):return True
    return type(plan)is dict and (plan.get('schema_version')==TRAINING_SCHEMA or
        (plan.get('schema_version')==FIRST_SIDE_SCHEMAS['training']and is_first_side(plan)))


def training_execution_profile(role,outer_seconds=None):
    need(type(role)is str and role in TRAINING_ROLES,'TRAINING_ROLE')
    expected=TRAINING_ENVELOPES[role]
    need(outer_seconds is None or type(outer_seconds)is int and outer_seconds==expected['outer_seconds'],'TRAINING_DEADLINE')
    value={**guards.full_direction_cuda_probe_execution(),'outer_seconds':expected['outer_seconds'],'internal_seconds':expected['internal_seconds']}
    need(value==expected,'UNCHANGED_TRAINING_HARDWARE_PROFILE');return value


def training_role_limits(role,recipe=None,update_flags=None):
    need(type(role)is str and role in TRAINING_ROLES and (recipe is None or recipe==TRAINING_RECIPE),'TRAINING_ROLE_RECIPE')
    batches,_=recipe_geometry(recipe);need(type(update_flags)is list and len(update_flags)==batches and all(type(v)is bool for v in update_flags),'TRAINING_BATCH_SUPPORT')
    selected=[update_flags[0],update_flags[-1]]if role=='warm'else[update_flags[-1]]if role=='cold'else update_flags
    out=copy.deepcopy(TRAINING_CURRENT_LIMITS[role]);updates=sum(selected);probe=int(update_flags[0])if role=='warm'else 0
    out.update(optimizer_updates=updates,backward_calls=updates+probe,direct_loss_autograd_calls=probe,
        all_null_batches=len(selected)-updates)
    return out


def training_checkpoint_names(role,recipe=None):
    need(type(role)is str and role in TRAINING_ROLES and (recipe is None or recipe==TRAINING_RECIPE),'TRAINING_ROLE_RECIPE')
    batches,_=recipe_geometry(recipe)
    if role=='warm':return ['CURSOR001','REFERENCE_CURSOR002']
    if role=='cold':return ['REPLAYED_CURSOR002']
    return ['CURSOR'+str(i).zfill(6)for i in range(256,batches,256)]+['FINAL'+str(batches).zfill(6)]


def training_output_names(role,recipe=None):
    names=['CLAIM.json','RESULT.json','TERMINAL.json']
    for label in training_checkpoint_names(role,recipe):names.extend((label+'.pt',label+'_RECEIPT.json'))
    if role=='scientific':names.append('TRAIN_FINAL.npz')
    return sorted(names)


def training_physical_io(plan):
    if is_dynamic_training(plan):return dynamic_training_physical_io(plan)
    if is_joint_training(plan):return joint_training_physical_io(plan)
    if is_first_side(plan):return first_side_physical_io(plan)
    role=plan.get('role');need(role in TRAINING_NAMES and plan.get('name')==TRAINING_NAMES[role]
        and plan.get('output_root')==str(EVIDENCE/TRAINING_NAMES[role]),'TRAINING_IO_IDENTITY')
    counts={plan['inputs']['feature_archive']['path']:4,plan['inputs']['target_arrays']['path']:3}
    if role=='cold':counts[plan['inputs']['restore_checkpoint']['path']]=4
    for label in training_checkpoint_names(role,plan['recipe']):counts[str(Path(plan['output_root'])/(label+'.pt'))]=2
    if role=='scientific':counts[str(Path(plan['output_root'])/'TRAIN_FINAL.npz')]=3
    need(len(counts)==2+int(role=='cold')+len(training_checkpoint_names(role,plan['recipe']))+int(role=='scientific'),'TRAINING_DISTINCT_PAYLOADS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def training_launch_facts(path,sha256):
    if is_dynamic_training(read_plan(path,sha256)):return dynamic_training_launch_facts(path,sha256)
    if is_joint_training(read_plan(path,sha256)):return joint_training_launch_facts(path,sha256)
    if is_first_side(read_plan(path,sha256)):return first_side_launch_facts(path,sha256)
    p=read_plan(path,sha256);role=p.get('role');name=TRAINING_NAMES.get(role)
    need(is_training(p)and role in TRAINING_ROLES and p.get('name')==name and Path(path)==EVIDENCE/(str(name)+'_PLAN.json')
         and p.get('kind')==p.get('model_function')==MODEL_FUNCTION and p.get('profile')==TRAINING_PROFILE
         and p.get('stage')==name.lower()and p.get('output_root')==str(EVIDENCE/name)
         and type(p.get('max_invocations'))is int and p['max_invocations']==1,'TRAINING_PLAN_IDENTITY')
    expected=TRAINING_CORE_INPUTS|{'initial_result','initial_terminal'}
    if role=='cold':expected|=TRAINING_COLD_INPUTS
    if role=='scientific':expected|=TRAINING_SCI_INPUTS
    need(type(p.get('inputs'))is dict and set(p['inputs'])==expected and p['inputs']['scope_authorization']==TRAINING_SCOPE
         and all(p['inputs'].get(k)==v for k,v in TRAINING_INITIAL_REFS.items())
         and all(p['inputs'].get(k)==v for k,v in TRAINING_DATA_REFS.items()),'TRAINING_EXACT_INPUTS_OWN_INITIAL_DATA')
    for value in p['inputs'].values():_typed_ref(value)
    binary={k for k,v in p['inputs'].items()if Path(v['path']).suffix in('.npz','.pt','.npy','.parquet','.safetensors')}
    need(binary==({'feature_archive','target_arrays','restore_checkpoint'}if role=='cold'else{'feature_archive','target_arrays'})
         and all(Path(p['inputs'][k]['path']).suffix==('.pt'if k=='restore_checkpoint'else'.npz')for k in binary)
         and all(Path(v['path']).suffix=='.json'for k,v in p['inputs'].items()if k not in binary),'TRAINING_NO_INITIAL_OR_SCI_WEIGHTS')
    warm=EVIDENCE/TRAINING_NAMES['warm'];cold=EVIDENCE/TRAINING_NAMES['cold']
    refs={'restore_plan':EVIDENCE/(warm.name+'_PLAN.json'),'restore_result':warm/'RESULT.json','restore_terminal':warm/'TERMINAL.json',
          'restore_receipt':warm/'CURSOR001_RECEIPT.json','reference_receipt':warm/'REFERENCE_CURSOR002_RECEIPT.json','restore_checkpoint':warm/'CURSOR001.pt'}if role=='cold'else{
          'warm_plan':EVIDENCE/(warm.name+'_PLAN.json'),'warm_result':warm/'RESULT.json','warm_terminal':warm/'TERMINAL.json',
          'cold_plan':EVIDENCE/(cold.name+'_PLAN.json'),'cold_result':cold/'RESULT.json','cold_terminal':cold/'TERMINAL.json',
          'warm_restore_receipt':warm/'CURSOR001_RECEIPT.json','warm_reference_receipt':warm/'REFERENCE_CURSOR002_RECEIPT.json','cold_replay_receipt':cold/'REPLAYED_CURSOR002_RECEIPT.json'}if role=='scientific'else{}
    need(all(p['inputs'][k]['path']==str(v)for k,v in refs.items()),'TRAINING_OWN_WARM_COLD_CHAIN')
    owners=p.get('source_owners');need(type(owners)is dict and WORKER in owners,'TRAINING_SOURCE_OWNERS')
    operator=_typed_ref(p.get('operator'));q=_typed_ref(p.get('source_qualification'))
    need(operator['path']==str(REPO/WORKER)and operator['sha256']==owners[WORKER]
         and Path(q['path']).parent==EVIDENCE and Path(q['path']).suffix=='.json','TRAINING_OPERATOR_SOURCE_Q')
    support=p['metadata']['batch_support'];batches,tail=recipe_geometry(p['recipe'])
    need(support['nominal_batch_rows']==TRAIN_BATCH_ROWS and support['batches']==batches and support['tail_rows']==tail,'TRAINING_FULL_BATCH_AXIS')
    execution=training_execution_profile(role,p['execution']['outer_seconds'])
    need(p['execution']==execution and p['recipe']==TRAINING_RECIPE
         and p.get('limits')==training_role_limits(role,p['recipe'],support['any_risk_by_batch'])and all(type(v)is int for v in p['limits'].values())
         and p.get('output_names')==training_output_names(role,p['recipe'])and p.get('physical_io')==training_physical_io(p),'TRAINING_EXACT_COUNTS_OUTPUTS_IO')
    need(p.get('training_authorized')is True and p.get('scientific_fit_authorized')is(role=='scientific')
         and p.get('bounded_optimizer_updates_authorized')is(role in('warm','cold'))and all(p.get(k)is False for k in
             ('TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority'))
         and 'training_order_identity'not in p,'TRAINING_ONLY_EXACT_ROLE_AUTHORITY')
    root=Path(p['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'TRAINING_FRESH_ROOT')
    return {'role':role,'execution':execution,'name':name,'output_root':str(root)}


def training_environment_binding(path,sha256,role,execution):
    need(execution==training_execution_profile(role),'TRAINING_ENVIRONMENT_PROFILE')
    expected=environment_binding(path,sha256,'initial',execution_profile())
    expected.update({PREFIX+'_ROLE':role,'GX1_TRAINER_MAX_WALL_SECONDS':str(execution['outer_seconds']),
        'GX1_TRAINER_MODEL_MAX_WALL_SECONDS':str(execution['internal_seconds'])})
    return expected


def require_training_execution(path,sha256,role,*,bound_metadata,environ=None,argv=None,executable=None,cwd=None,
                               trainer_check=None,power_check=None):
    facts=training_launch_facts(path,sha256);plan=read_plan(path,sha256);args=sys.argv if argv is None else argv
    preflight=args[-1:]==['--preflight']
    reboot={}
    if is_dynamic_training(plan)and not preflight:
        reboot={'physical_reboot':require_dynamic_physical_reboot(plan,{'path':str(path),'sha256':sha256},bound_metadata)}
    elif (is_first_side(plan)or is_joint_training(plan))and not preflight:
        reboot={'physical_reboot':require_first_side_physical_reboot(plan,{'path':str(path),'sha256':sha256},bound_metadata)}
    expected_args=['--plan-json',str(path),'--plan-sha256',sha256]+(['--preflight']if preflight else[])
    need(type(role)is str and role in TRAINING_ROLES and facts['role']==role and Path(Path.cwd()if cwd is None else cwd)==REPO
         and Path(sys.executable if executable is None else executable).absolute()==REPO/'.venv/bin/python'
         and len(args)==len(expected_args)+1 and Path(args[0])==REPO/WORKER and Path(args[0]).resolve()==REPO/WORKER
         and args[1:]==expected_args,'TRAINING_EXACT_CLI')
    need(type(bound_metadata)is dict and bound_metadata.get('plan')=={'path':str(path),'sha256':sha256}
         and bound_metadata.get('plan_value')==plan and bound_metadata.get('preflight')is preflight
         and bound_metadata.get('output_root')==facts['output_root']and type(bound_metadata.get('policy'))is dict
         and type(bound_metadata.get('payload_guard'))is dict and type(bound_metadata['payload_guard'].get('physical_payload_opens'))is dict
         and type(bound_metadata.get('documents'))is dict,'TRAINING_INSPECTED_METADATA')
    if is_dynamic_training(plan):
        need(bound_metadata['payload_guard']['physical_payload_opens']=={}
            and bound_metadata['payload_guard'].get('denied_attempts',0)==0,'DYNAMIC_TRAINING_ZERO_PRECLAIM_PAYLOAD')
    env=os.environ if environ is None else environ;expected=training_environment_binding(path,sha256,role,facts['execution'])
    need(all(not k.startswith(PREFIX)or k in expected for k in env)
         and all(v in('false','')for k,v in env.items()if k.startswith('GX1_NATIVE_')and not k.startswith(PREFIX))
         and all(env.get(k)==v for k,v in expected.items()),'TRAINING_EXACT_PROTECTED_ENV')
    need(type(plan['metadata']['runtime'])is dict and type(bound_metadata.get('live_runtime'))is dict
         and set(plan['metadata']['runtime'])==set(bound_metadata['live_runtime'])and all(plan['metadata']['runtime'][k]==bound_metadata['live_runtime'][k]
             for k in plan['metadata']['runtime']if k!='observed_utc'),'TRAINING_LIVE_RUNTIME_BINDING')
    execution=(trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power=(power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(bound_metadata)
    need(type(power)is dict and power.get('exact_power_verified_before_NN')is True and type(power.get('target_power_limit_w'))is int
         and power['target_power_limit_w']==200,'TRAINING_SIGNED_AND_NVML_ACTUAL_200W')
    return {**execution,'plan':bound_metadata['plan'],'role':role,'preflight':preflight,'execution':facts['execution'],
        'power_proof':power,'actual_start_verified_before_NN':True,'initial_baseline_authority_granted':False,
        'training_authority_granted':not preflight,'bounded_update_authority_granted':not preflight and role in('warm','cold'),
        'scientific_fit_authority_granted':not preflight and role=='scientific',**reboot}


# Explicit additional task identities. Consumed first-hit identities remain unchanged.
FIRST_SIDE_MODEL_FUNCTION='native_m5_first_side_conditional'
FIRST_SIDE_SCOPE={'path':str(EVIDENCE/'M5_FIRST_SIDE_CONDITIONAL_INTEGRATION_SOURCE_SCOPE_20261207_001.json'),
    'sha256':'616aed55432fff2e9b292d520257bb1d37d6aaa634791537e8a55f1a4dee3604'}
FIRST_SIDE_NAMES={r:'M5_FIRST_SIDE_CONDITIONAL_'+label+'_20261207_001'for r,label in
    (('data','DATA'),('initial','INITIAL'),('warm','WARM'),('cold','COLD'),('scientific','SCI'))}
FIRST_SIDE_SCHEMAS={r:'gx1_native_m5_first_side_conditional_'+r+'_v1_plan'for r in('data','initial','training')}
FIRST_SIDE_PARENT_SCOPE={'path':str(EVIDENCE/'M5_FIRST_SIDE_CONDITIONAL_SOURCE_SCOPE_20261207_001.json'),
    'sha256':'9c15388763c62ca4ea79a67aaeac712df897089a85ee3dcb134522518c66f4ba'}
FIRST_SIDE_SCOPE_DEPENDENCIES={'parent_scope_authorization':FIRST_SIDE_PARENT_SCOPE,'reuse_scope_authorization':copy.deepcopy(SCOPE)}
FIRST_SIDE_CORE_INPUTS=TRAINING_CORE_INPUTS|set(FIRST_SIDE_SCOPE_DEPENDENCIES)
FIRST_SIDE_DATA_INPUTS={'scope_authorization','ledger_result','ledger_terminal','ledger_task','ledger_certificate',
    'target_arrays','normalization','input_binding'}|set(FIRST_SIDE_SCOPE_DEPENDENCIES)
FIRST_SIDE_DATA_EXECUTION={'class':'audit','cpu_affinity':list(range(8)),'internal_seconds':570,'memory':'4G',
    'numerical_threads':1,'outer_seconds':600,'swap':'512M','tasks_max':64}
FIRST_SIDE_DATA_LIMITS={'target_archive_decodes':1,'target_arrays_decoded':9,'target_statistics_fits':1,
    'model_constructions':0,'NN_forwards':0,'optimizer_updates':0,'normalization_fits':0,'target_archive_writes':0,'TEST_rows':0}
FIRST_SIDE_DATA_OUTPUTS=sorted(['CLAIM.json','TASK_CONTRACT.json','TARGET_CERTIFICATE.json','FIT_STATISTICS.json',
    'DATA_QUALIFICATION.json','RESULT.json','TERMINAL.json'])


def is_first_side(plan):
    return type(plan)is dict and plan.get('model_function')==FIRST_SIDE_MODEL_FUNCTION


def first_side_schema(role):return FIRST_SIDE_SCHEMAS[role if role in('data','initial')else'training']


def first_side_profile(role):
    return 'gx1_capped_cpu_audit_v1'if role=='data'else FIRST_SIDE_MODEL_FUNCTION+('_cuda_v1'if role=='initial'else'_training_cuda_v1')


def first_side_support_flags(support):
    flags=support['any_first_side_by_batch']
    need(type(flags)is list and len(flags)==recipe_geometry()[0]and all(type(v)is bool for v in flags),'FIRST_SIDE_BATCH_FLAGS')
    return flags


def first_side_limits(role,support=None):
    if role=='data':return copy.deepcopy(FIRST_SIDE_DATA_LIMITS)
    if role=='initial':return role_limits()
    return training_role_limits(role,TRAINING_RECIPE,first_side_support_flags(support))


def first_side_output_names(role):
    return list(FIRST_SIDE_DATA_OUTPUTS)if role=='data'else output_names()if role=='initial'else training_output_names(role)


def first_side_physical_io(plan):
    if is_batch_order_candidate(plan):return batch_order_physical_io(plan)
    role=plan['role'];name=FIRST_SIDE_NAMES.get(role)
    need(name is not None and plan.get('name')==name and plan.get('output_root')==str(EVIDENCE/name),'FIRST_SIDE_IO_IDENTITY')
    counts={plan['inputs']['target_arrays']['path']:3}
    if role!='data':
        counts[plan['inputs']['feature_archive']['path']]=4
        if role=='cold':counts[plan['inputs']['restore_checkpoint']['path']]=4
        labels=['INITIAL']if role=='initial'else training_checkpoint_names(role)
        for label in labels:counts[str(Path(plan['output_root'])/(label+'.pt'))]=2
        if role in('initial','scientific'):
            counts[str(Path(plan['output_root'])/('INITIAL_PREDICTIONS.npz'if role=='initial'else'TRAIN_FINAL.npz'))]=3
        need(len(counts)==2+len(labels)+int(role=='cold')+int(role in('initial','scientific')),'FIRST_SIDE_DISTINCT_PAYLOADS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def first_side_launch_facts(path,sha256):
    p=read_plan(path,sha256);role=p.get('role');name=FIRST_SIDE_NAMES.get(role)
    if p.get('name')==BATCH_ORDER_NAME:return batch_order_launch_facts(path,sha256)
    need(name is not None and is_first_side(p)and p.get('kind')==FIRST_SIDE_MODEL_FUNCTION
        and p.get('schema_version')==first_side_schema(role)and p.get('name')==name
        and Path(path)==EVIDENCE/(name+'_PLAN.json')and p.get('stage')==name.lower()
        and p.get('profile')==first_side_profile(role)and p.get('output_root')==str(EVIDENCE/name)
        and type(p.get('max_invocations'))is int and p['max_invocations']==1,'FIRST_SIDE_PLAN_IDENTITY')
    expected=FIRST_SIDE_DATA_INPUTS if role=='data'else FIRST_SIDE_CORE_INPUTS
    if role in TRAINING_ROLES:expected=expected|{'initial_result','initial_terminal'}
    if role=='cold':expected=expected|TRAINING_COLD_INPUTS
    if role=='scientific':expected=expected|TRAINING_SCI_INPUTS
    need(type(p.get('inputs'))is dict and set(p['inputs'])==expected
        and p['inputs']['scope_authorization']==FIRST_SIDE_SCOPE,'FIRST_SIDE_EXACT_INPUTS')
    need(all(p['inputs'][k]==v for k,v in FIRST_SIDE_SCOPE_DEPENDENCIES.items()),'FIRST_SIDE_SCOPE_DEPENDENCIES')
    for ref in p['inputs'].values():_typed_ref(ref)
    if role=='data':
        reused={'ledger_result':'data_result','ledger_task':'task_contract','ledger_certificate':'target_certificate','target_arrays':'target_arrays'}
        need(all(p['inputs'][k]==TRAINING_DATA_REFS[v]for k,v in reused.items()),'FIRST_SIDE_ORIGINAL_COMPACT_REFS')
    if role in TRAINING_ROLES:
        need(p['inputs']['recipe_reference']['path']==str(EVIDENCE/(FIRST_SIDE_NAMES['initial']+'_PLAN.json'))
            and p['inputs']['initial_result']['path']==str(EVIDENCE/FIRST_SIDE_NAMES['initial']/'RESULT.json')
            and p['inputs']['initial_terminal']['path']==str(EVIDENCE/FIRST_SIDE_NAMES['initial']/'TERMINAL.json'),'FIRST_SIDE_OWN_INITIAL_PATHS')
    binary={k for k,v in p['inputs'].items()if Path(v['path']).suffix!='.json'}
    need(binary==({'target_arrays'}if role=='data'else{'feature_archive','target_arrays','restore_checkpoint'}if role=='cold'else{'feature_archive','target_arrays'})
        and all(Path(p['inputs'][k]['path']).suffix==('.pt'if k=='restore_checkpoint'else'.npz')for k in binary),'FIRST_SIDE_BINARY_INPUTS')
    owners=p.get('source_owners');need(type(owners)is dict and WORKER in owners,'FIRST_SIDE_SOURCE_OWNERS')
    operator=_typed_ref(p.get('operator'));q=_typed_ref(p.get('source_qualification'))
    need(operator=={'path':str(REPO/WORKER),'sha256':owners[WORKER]}and Path(q['path']).parent==EVIDENCE
        and Path(q['path']).suffix=='.json','FIRST_SIDE_SOURCE_Q_OPERATOR')
    profile=FIRST_SIDE_DATA_EXECUTION if role=='data'else execution_profile()if role=='initial'else training_execution_profile(role)
    need(p.get('execution')==profile and p.get('limits')==first_side_limits(role,p.get('metadata',{}).get('batch_support'))
        and all(type(v)is int for v in p['limits'].values())and p.get('output_names')==first_side_output_names(role)
        and p.get('physical_io')==first_side_physical_io(p),'FIRST_SIDE_RESOURCES_COUNTS_IO')
    if role!='data':need(p.get('recipe')==RECIPE and 'training_order_identity'not in p,'FIRST_SIDE_UNCHANGED_RECIPE')
    training=role in TRAINING_ROLES
    need(p.get('training_authorized')is training and p.get('scientific_fit_authorized')is(role=='scientific')
        and p.get('bounded_optimizer_updates_authorized')is(role in('warm','cold'))
        and all(p.get(k)is False for k in('TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed',
            'Entry_Exit_broker_orders_spending_promotion_authority')),'FIRST_SIDE_ROLE_AUTHORITY')
    root=Path(p['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'FIRST_SIDE_FRESH_ROOT')
    return {'role':role,'execution':profile,'name':name,'output_root':str(root)}


def require_first_side_data_execution(path,sha256,*,bound_metadata,environ=None,argv=None,executable=None,cwd=None):
    p=read_plan(path,sha256);facts=first_side_launch_facts(path,sha256);args=sys.argv if argv is None else argv
    preflight=args[-1:]==['--preflight'];expected=['--plan-json',str(path),'--plan-sha256',sha256]+(['--preflight']if preflight else[])
    need(p['role']=='data'and Path(Path.cwd()if cwd is None else cwd)==REPO
        and Path(sys.executable if executable is None else executable).absolute()==REPO/'.venv/bin/python'
        and len(args)==len(expected)+1 and Path(args[0])==REPO/WORKER and args[1:]==expected,'FIRST_SIDE_DATA_CLI')
    need(bound_metadata.get('plan')=={'path':str(path),'sha256':sha256}and bound_metadata.get('plan_value')==p
        and bound_metadata.get('preflight')is preflight and bound_metadata.get('output_root')==facts['output_root']
        and bound_metadata['payload_guard']['physical_payload_opens']=={},'FIRST_SIDE_DATA_METADATA')
    env=os.environ if environ is None else environ
    expected={PREFIX:'true',PREFIX+'_ROLE':'data',PREFIX+'_PLAN_JSON':str(path),PREFIX+'_PLAN_SHA256':sha256,
        'GX1_CAPPED_CLASS':'audit','GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_TRAINER_MAX_WALL_SECONDS':'600',
        'GX1_TRAINER_MODEL_MAX_WALL_SECONDS':'570'}
    need(all(env.get(k)==v for k,v in expected.items())and all(not k.startswith(PREFIX)or k in expected for k in env),'FIRST_SIDE_DATA_PROTECTED_ENV')
    proof=guards.require_capped_cpu_audit_execution();require_first_side_data_kernel(proof);guards.require_capped_lock_ancestry()
    return {'role':'data','preflight':preflight,'execution':proof,'training_authority_granted':False,
        'bounded_update_authority_granted':False,'scientific_fit_authority_granted':False}


_first_hit_initial_launch_facts=launch_facts
_first_hit_initial_physical_io=physical_io
_first_hit_initial_require_execution=require_execution


def launch_facts(path,sha256):
    if is_joint_training(read_plan(path,sha256)):return joint_training_launch_facts(path,sha256)
    if is_joint(read_plan(path,sha256)):return joint_launch_facts(path,sha256)
    if is_first_side(read_plan(path,sha256)):return first_side_launch_facts(path,sha256)
    return _first_hit_initial_launch_facts(path,sha256)


def physical_io(plan):
    if is_joint_training(plan):return joint_training_physical_io(plan)
    if is_joint(plan):return joint_physical_io(plan)
    return first_side_physical_io(plan)if is_first_side(plan)else _first_hit_initial_physical_io(plan)


def require_execution(path,sha256,role,*,bound_metadata,**kwargs):
    plan=read_plan(path,sha256)
    if is_joint_training(plan):
        need(type(bound_metadata)is dict and type(bound_metadata.get('payload_guard'))is dict
            and bound_metadata['payload_guard'].get('physical_payload_opens')=={},'JOINT_TRAINING_PRECLAIM_NO_PAYLOAD')
        return require_training_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    if is_joint(plan):
        need(type(role)is str and role==plan.get('role')and role in JOINT_NAMES,'JOINT_EXECUTION_ROLE')
        need(type(bound_metadata)is dict and type(bound_metadata.get('payload_guard'))is dict
            and bound_metadata['payload_guard'].get('physical_payload_opens')=={},'JOINT_PRECLAIM_NO_PAYLOAD')
        if role=='data':return require_joint_data_execution(path,sha256,bound_metadata=bound_metadata,
            **{k:v for k,v in kwargs.items()if k in('environ','argv','executable','cwd')})
    if is_first_side(plan)and plan['role']=='data':
        return require_first_side_data_execution(path,sha256,bound_metadata=bound_metadata,
            **{k:v for k,v in kwargs.items()if k in('environ','argv','executable','cwd')})
    return _first_hit_initial_require_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)



def require_first_side_data_kernel(proof):
    expected={'memory_max':4*1024**3,'memory_high':4*1024**3,'swap':512*1024**2,'pids':64,'numerical_threads':1}
    need(type(proof)is dict and all(type(proof.get(k))is int and proof[k]==v for k,v in expected.items())
        and type(proof.get('cpu_affinity'))is list and proof['cpu_affinity']==list(range(8))
        and all(type(v)is int for v in proof['cpu_affinity']),'FIRST_SIDE_DATA_EXACT_KERNEL_CAPS')
    return proof


FIRST_SIDE_PHYSICAL_REBOOT_SCOPE={'path':str(EVIDENCE/'M5_FIRST_SIDE_CONDITIONAL_PHYSICAL_REBOOT_SOURCE_SCOPE_20261208_001.json'),
    'sha256':'de564a3bdfcd2ac1e805104b9a4d763899d4be2f2bdf96e7b55fe3bd93b94198'}
FIRST_SIDE_REBOOT_SCHEMA='gx1_first_side_physical_reboot_receipt_v1'


def _first_side_reboot_read(binding,*,sealed=False):
    _typed_ref(binding);need(Path(binding['path']).suffix=='.json','PHYSICAL_REBOOT_JSON_ONLY')
    value=read_plan(binding['path'],binding['sha256']);need(type(value)is dict,'PHYSICAL_REBOOT_DOCUMENT')
    if sealed or'contract_sha256'in value:
        digest=hashlib.sha256(json.dumps({k:v for k,v in value.items()if k!='contract_sha256'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        need(value.get('contract_sha256')==digest,'PHYSICAL_REBOOT_DOCUMENT_SEAL')
    return value


def _first_side_reboot_boot(value):
    from datetime import datetime,timezone
    need(type(value)is dict and set(value)=={'physical_windows_boot_id','windows_boot_utc','wsl_boot_id'}
        and type(value['physical_windows_boot_id'])is int and value['physical_windows_boot_id']>0
        and type(value['windows_boot_utc'])is str and value['windows_boot_utc'].endswith('Z')
        and type(value['wsl_boot_id'])is str and re.fullmatch('[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',value['wsl_boot_id']),
        'PHYSICAL_REBOOT_BOOT_IDENTITY')
    stamp=datetime.fromisoformat(re.sub(r'(\.\d{6})\d(?=Z$)',r'\1',value['windows_boot_utc'])[:-1]+'+00:00')
    need(stamp.tzinfo is not None and stamp.utcoffset()==timezone.utc.utcoffset(stamp),'PHYSICAL_REBOOT_WINDOWS_UTC')
    return stamp


def _first_side_reboot_direct_refs(document):
    refs=[_typed_ref(v)for v in document.values()if type(v)is dict and set(v)=={'path','sha256'}]
    for key in('sources','evidence'):
        if key in document:
            need(type(document[key])is list,'PHYSICAL_REBOOT_DIRECT_REF_LIST');refs.extend(_typed_ref(v)for v in document[key])
    return refs


def require_first_side_physical_reboot(plan,binding,bound_metadata):
    """Read existing policy/immutable proof only; no reboot or telemetry side effects."""
    need(type(bound_metadata)is dict and type(bound_metadata.get('policy'))is dict
        and set(bound_metadata['policy'])=={'path','sha256'},'FIRST_SIDE_PHYSICAL_REBOOT_QUALIFICATION_UNAVAILABLE')
    policyref=bound_metadata['policy'];need(policyref['path']==str(REPO/'NEXT_RUN_POLICY.json'),'PHYSICAL_REBOOT_CURRENT_POLICY')
    policy=_first_side_reboot_read(policyref);gate=policy[plan['stage']];joint=is_joint_training(plan)
    work=policy['current_work']['direction_low_adverse_work']
    candidate=work['joint_state_path_candidate']['training_campaign']if joint else work['next_first_side_candidate']
    jobs=candidate['batch_order_candidate']['jobs']if is_batch_order_candidate(plan)else candidate['jobs']
    scope_ref=JOINT_PHYSICAL_REBOOT_SCOPE if joint else FIRST_SIDE_PHYSICAL_REBOOT_SCOPE
    receipt_schema=JOINT_REBOOT_SCHEMA if joint else FIRST_SIDE_REBOOT_SCHEMA
    need((is_joint_training(plan)if joint else is_first_side(plan))and plan['role']in TRAINING_ROLES and gate['plan']==binding
        and jobs[plan['role']]['plan']==binding and jobs[plan['role']]['stage']==plan['stage']
        and gate.get('physical_reboot_scope')==scope_ref and type(gate.get('physical_reboot'))is dict,
        'FIRST_SIDE_PHYSICAL_REBOOT_QUALIFICATION_UNAVAILABLE')
    need(gate['status']=='ADMITTED_ONE_USE'and gate['execution_authorized']is True
        and all(type(gate[k])is int and gate[k]==v for k,v in{'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}.items()),
        'PHYSICAL_REBOOT_EXACT_ONE_USE_GATE')
    scope=_first_side_reboot_read(scope_ref)
    need(scope['schema_version']==('gx1_joint_state_path_physical_reboot_source_scope_v1'if joint else'gx1_first_side_physical_reboot_source_scope_v1')and scope['source_preparation_authorized']is True
        and scope['physical_reboot_already_user_authorized']is True and scope['actual_reboot_or_training_authority_granted_by_this_scope']is False
        and (batch_order_physical_sources(plan,scope)if is_batch_order_candidate(plan)else all(plan['source_owners'].get(k)==v['sha256']for k,v in scope['immutable_owners'].items())),'PHYSICAL_REBOOT_OPERATIONAL_SCOPE_UNCHANGED_NUMERICS')
    receiptref=_typed_ref(gate['physical_reboot']);receipt=_first_side_reboot_read(receiptref,sealed=True)
    need(receipt['schema_version']==receipt_schema and receipt['status']=='PASS_NEW_PHYSICAL_BOOT_QUALIFIED'
        and receipt['role']==plan['role']and receipt['plan']==binding and receipt['source_commit']==plan['source_commit']
        and receipt['source_qualification']==plan['source_qualification']and receipt['scope_authorization']==scope_ref
        and receipt['training_authority']is False,'PHYSICAL_REBOOT_EXACT_PLAN_SOURCE_ROLE')
    before,after=receipt['before'],receipt['after'];before_time=_first_side_reboot_boot(before);after_time=_first_side_reboot_boot(after)
    need(after['physical_windows_boot_id']>before['physical_windows_boot_id']and after_time>before_time
        and after['wsl_boot_id']!=before['wsl_boot_id'],'PHYSICAL_REBOOT_NEW_WINDOWS_AND_WSL_BOOT')
    pre,dispatch,post,proof=(_first_side_reboot_read(receipt[k],sealed=k!='postboot_proof')for k in('pre_inspection','dispatch','post_inspection','postboot_proof'))
    need(all(v['readiness_clearance']is True and type(v['unknowns'])is list and not v['unknowns']for v in(pre,post)),
        'PHYSICAL_REBOOT_WHOLE_HOST_CLEARANCE')
    need(dispatch['command']==['shutdown.exe','/r','/t','0']and type(dispatch['physical_reboots_dispatched'])is int
        and dispatch['physical_reboots_dispatched']==1 and dispatch['force']is False and dispatch['retry_authorized']is False
        and type(dispatch['returncode'])is int and dispatch['returncode']==0 and dispatch['pre_inspection']==receipt['pre_inspection'],
        'PHYSICAL_REBOOT_ONE_NONFORCE_DISPATCH')
    intent=_first_side_reboot_read(dispatch['intent'],sealed=True)
    need(pre['boot']==before and post['boot']==after and dispatch['before']==before,'PHYSICAL_REBOOT_CHILD_BOOT_LINEAGE')
    need(all(v['role']==plan['role']and v['target_name']==plan['name']and v['source_commit']==plan['source_commit']
        and v['scope_authorization']==scope_ref and v['source_qualification']==plan['source_qualification']
        and v['helper_source']==pre['helper_source']and v['configuration']==pre['configuration']for v in(pre,post,intent,dispatch))
        and pre['helper_source']['path']==scope['private_helper_authorized']and pre['collector_source']==post['collector_source']
        and all(v['pre_inspection']==receipt['pre_inspection']and v['command']==dispatch['command']for v in(intent,dispatch)),
        'PHYSICAL_REBOOT_INTENT_AND_INSPECTION_LINEAGE')
    if joint:
        q=_first_side_reboot_read(plan['source_qualification'])
        helper=_typed_ref(q['private_operators']['physical_reboot_operator'])
        need(scope['parent_scope']==JOINT_TRAINING_SCOPE and scope['model_function']==JOINT_MODEL_FUNCTION
            and scope['roles']==['warm','cold']and scope['names']==JOINT_TRAINING_NAMES
            and scope['receipt_schema']==JOINT_REBOOT_SCHEMA and scope['training_authorized']is False
            and q['scope_authorization']==JOINT_TRAINING_SCOPE and q['source_commit']==plan['source_commit']
            and q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
            and q['source_owner_scopes'][JOINT_TRAINING_SCHEMA]==plan['source_owners']
            and pre['helper_source']==helper and helper['path']==scope['private_helper_authorized'],
            'JOINT_PHYSICAL_REBOOT_QUALIFIED_HELPER_SCOPE')

    live=bound_metadata['live_runtime'];runtime=proof['runtime'];power=proof['power_proof']
    need(proof['windows_boot_utc']==after['windows_boot_utc']and set(runtime)==set(live)
        and all(runtime[k]==live[k]for k in runtime if k!='observed_utc')
        and type(live['physical_windows_boot_id'])is int and live['physical_windows_boot_id']==after['physical_windows_boot_id']
        and live['wsl_boot_id']==after['wsl_boot_id']and live['source_commit']==plan['source_commit']
        and runtime['cuda_initialized']is False and runtime['no_model_or_checkpoint_opened']is True
        and power['exact_power_verified_before_NN']is True and type(power['target_power_limit_w'])is int
        and power['target_power_limit_w']==200 and power['gpu_uuid']==live['gpu']['uuid'],'PHYSICAL_REBOOT_CURRENT_RUNTIME_AND_POSTBOOT_POWER')
    prior_refs=[]
    for other in TRAINING_ROLES:
        if other==plan['role']or other not in jobs:continue
        previous_gate=policy[jobs[other]['stage']]
        need(all(type(previous_gate[k])is int and 0<=previous_gate[k]<=1 for k in('claimed_invocations','completed_invocations')),
            'PHYSICAL_REBOOT_PRIOR_CLAIM_COUNTS')
        if previous_gate['claimed_invocations']or previous_gate['completed_invocations']:
            prior_refs.append(_typed_ref(previous_gate['physical_reboot']))
            previous=_first_side_reboot_read(prior_refs[-1],sealed=True);_first_side_reboot_boot(previous['after'])
            need(previous['schema_version']==receipt_schema and previous['status']=='PASS_NEW_PHYSICAL_BOOT_QUALIFIED'
                and previous['role']==other and previous['plan']==previous_gate['plan']==jobs[other]['plan']
                and after['physical_windows_boot_id']>previous['after']['physical_windows_boot_id'],'PHYSICAL_REBOOT_BOOT_NOT_REUSED')
    if is_batch_order_candidate(plan):
        prior_refs+=batch_order_prior_reboots(policy,plan,after)
    refs=[receiptref,scope_ref,*prior_refs]+_first_side_reboot_direct_refs(receipt)
    for value in(pre,dispatch,post,proof,intent):refs.extend(_first_side_reboot_direct_refs(value))
    pair=gate['SOURCE_backup'];manifest=_first_side_reboot_read(pair['manifest']);physical=_first_side_reboot_read(pair['receipt'])
    source_plan=binding;extra=[]
    if joint:
        source_plan=_typed_ref(physical['plan']);authority=_first_side_reboot_read(source_plan)
        backup_operator=_typed_ref(authority['backup_operator'])
        need(authority['schema_version']==scope['backup_authority_schema']
            and authority['execution_plan']==binding and authority['role']==plan['role']
            and authority['name']==authority['run_id']==plan['name']and authority['model_function']==JOINT_MODEL_FUNCTION
            and authority['source_commit']==plan['source_commit']and authority['source_qualification']==plan['source_qualification']
            and authority['scope_authorization']==JOINT_TRAINING_SCOPE and authority['physical_reboot_scope']==scope_ref
            and backup_operator==q['private_operators']['backup_operator']
            and backup_operator['path']==scope['private_backup_operator_authorized'],'JOINT_PHYSICAL_REBOOT_BACKUP_AUTHORITY')
        extra=[source_plan,binding,backup_operator]
    need(physical['plan']==manifest['plan']==source_plan and physical['manifest_sha256']==pair['manifest']['sha256']
        and physical['label']==manifest['label']=='SOURCE'and physical['run_id']==manifest['run_id']==plan['name']
        and type(physical['members_verified'])is int and physical['members_verified']==len(manifest['files'])
        and all(physical[k]is True for k in('separate_mac_disk','F_FULLFSYNC','independent_member_readback')),
        'PHYSICAL_REBOOT_SOURCE_BACKUP')
    members={(v['path'],v['sha256'])for v in manifest['files']}
    need(all((v['path'],v['sha256'])in members for v in refs+extra),'PHYSICAL_REBOOT_ALL_DIRECT_SOURCE_DEPENDENCIES')
    return {'receipt':receiptref,'scope_authorization':scope_ref,'plan':binding,'physical_windows_boot_id':after['physical_windows_boot_id'],
        'windows_boot_utc':after['windows_boot_utc'],'wsl_boot_id':after['wsl_boot_id'],'one_job_only':True}


# One scope-bound order intervention; original recipe and INITIAL order stay intact.
BATCH_ORDER_NAME='M5_FIRST_SIDE_CONDITIONAL_SCI_20261208_001'
BATCH_ORDER_SCOPE={'path':str(EVIDENCE/'M5_FIRST_SIDE_CONDITIONAL_BATCH_ORDER_SOURCE_SCOPE_20261208_001.json'),'sha256':'37f43f08ddf34a96a090a26df4c74cb95dd67aebce3a077b3755f10ded0e6151'}
BATCH_ORDER_SCHEMA='gx1_native_m5_first_side_fixed_interior_B96_permutation_v1'
BATCH_ORDER_SEAL='03b51ebeb83111e71b029c7477fc42e5c018d566d1d32baad699b325ea216bc5'
BATCH_ORDER_VECTOR_SHA='d67a387133ee89263b0a638dec0d099578bd60bc0c2e1a263e062a833ba13589'
BATCH_ORDER_VISIT_SCOPE='one_complete_fixed_interior_permutation_full_TRAIN_pass'
BATCH_ORDER_CURSOR='complete_declared_fixed_permutation_TRAIN_visit_prefix'

def is_batch_order_candidate(plan):
    return type(plan)is dict and plan.get('name')==BATCH_ORDER_NAME and plan.get('schema_version')==FIRST_SIDE_SCHEMAS['training']and is_first_side(plan)

def validate_first_side_order_identity(identity):
    import random
    fields={'schema_version','name','algorithm','seed','rows','batch_rows','batches','tail_rows','fixed_first_batch','fixed_last_batch','canonical_batch_order','canonical_batch_order_sha256','contract_sha256'}
    need(type(identity)is dict and set(identity)==fields,'BATCH_ORDER_IDENTITY_FIELDS')
    fixed={'seed':20260911,'rows':354550,'batch_rows':96,'batches':3694,'tail_rows':22,'fixed_first_batch':0,'fixed_last_batch':3693}
    need(all(type(identity[k])is int and identity[k]==v for k,v in fixed.items())and identity['schema_version']==BATCH_ORDER_SCHEMA and identity['name']==BATCH_ORDER_NAME and identity['algorithm']=='python_random_Random_shuffle_interior_v1','BATCH_ORDER_EXACT_FIXED_IDENTITY')
    order=identity['canonical_batch_order'];need(type(order)is list and len(order)==3694 and all(type(v)is int for v in order)and set(order)==set(range(3694))and order[0]==0 and order[-1]==3693,'BATCH_ORDER_WHOLE_FIXED_ENDPOINTS')
    interior=list(range(1,3693));random.Random(20260911).shuffle(interior)
    need(order==[0]+interior+[3693],'BATCH_ORDER_PRIVATE_FIXED_PERMUTATION')
    raw=json.dumps(order,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
    value={k:v for k,v in identity.items()if k!='contract_sha256'}
    need(identity['canonical_batch_order_sha256']==hashlib.sha256(raw).hexdigest()==BATCH_ORDER_VECTOR_SHA and identity['contract_sha256']==hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')).hexdigest()==BATCH_ORDER_SEAL,'BATCH_ORDER_SEALED_VECTOR')
    return list(order)

def first_side_training_order(plan):
    if is_batch_order_candidate(plan):
        need(plan['role']=='scientific'and plan['inputs']['scope_authorization']==BATCH_ORDER_SCOPE and plan['recipe']==RECIPE,'BATCH_ORDER_SCI_ONLY_UNCHANGED_RECIPE')
        return validate_first_side_order_identity(plan.get('training_order_identity'))
    return list(range(plan['metadata']['batch_support']['batches']))

def batch_order_source_qualification(plan,scope=None):
    scope=_first_side_reboot_read(BATCH_ORDER_SCOPE)if scope is None else scope
    need(is_batch_order_candidate(plan)and plan['role']=='scientific'and plan['inputs']['scope_authorization']==BATCH_ORDER_SCOPE and scope['schema_version']=='gx1_first_side_conditional_batch_order_source_scope_v1'and scope['fresh_scientific_name']==BATCH_ORDER_NAME and scope['source_preparation_authorized']is scope['synthetic_CPU_tests_authorized']is True and all(scope[k]is False for k in('actual_payload_reads_authorized','NN_genuine_forwards_authorized','training_authorized','TEST_authorized')),'BATCH_ORDER_EXACT_SOURCE_ONLY_SCOPE')
    need(scope['model_function']==FIRST_SIDE_MODEL_FUNCTION and scope['model_contract_sha256']==plan['metadata']['model_contract']['contract_sha256']=='44ad4cc2231bcd36ffbba3789b9b69123c5ddcfd3c8da584ca96521464851897'and scope['training_order_identity']==plan['training_order_identity']and scope['training_order_identity_sha256']==BATCH_ORDER_SEAL,'BATCH_ORDER_SCOPE_MODEL_AND_VECTOR')
    need(plan['inputs']['recipe_reference']==scope['baseline_plans']['initial']and plan['inputs']['initial_result']==scope['baseline_results']['initial']and all(plan['inputs'][r+'_plan']==scope['baseline_plans'][r]and plan['inputs'][r+'_result']==scope['baseline_results'][r]for r in('warm','cold')),'BATCH_ORDER_PINNED_BASELINE_INPUTS')
    first_side_training_order(plan);owners=plan['source_owners'];baseline=scope['baseline_source_owners'];before=scope['owners_before'];immutable=scope['immutable_owners'];prior=scope['already_qualified_preexisting_owner_differences']
    need(len(owners)==len(baseline)==296 and len(before)==6 and len(immutable)==290 and set(before).isdisjoint(immutable)and set(owners)==set(baseline)==set(before)|set(immutable)and all(owners[k]==v['sha256']for k,v in immutable.items())and all(baseline[k]==v['sha256']for k,v in before.items()),'BATCH_ORDER_CURRENT_AND_BASELINE_OWNER_MAPS')
    need(len(prior)==4 and set(prior)<=set(immutable)and all(baseline[k]==v['baseline']and owners[k]==v['current']for k,v in prior.items()),'BATCH_ORDER_QUALIFIED_FOUR_JUNE_DIFFERENCES')
    differences={k for k in owners if owners[k]!=baseline[k]};need(differences==set(before)|set(prior),'BATCH_ORDER_EXACT_SIX_PLUS_FOUR_DELTAS')
    _first_side_reboot_read(scope['preexisting_difference_qualification'])
    return {'scope_authorization':BATCH_ORDER_SCOPE,'scope':scope,'baseline_source_owners':baseline,'qualified_source_owner_differences':{k:{'baseline':baseline[k],'current':owners[k]}for k in sorted(differences)},'historical_technical_selected_batches':[0,3693],'technical_evidence_is_scientific_prefix':False,'new_order_is_only_scientific':True}

def batch_order_physical_io(plan):
    need(is_batch_order_candidate(plan)and plan['role']=='scientific'and plan['output_root']==str(EVIDENCE/BATCH_ORDER_NAME),'BATCH_ORDER_IO_IDENTITY')
    counts={plan['inputs']['target_arrays']['path']:3,plan['inputs']['feature_archive']['path']:4}
    for label in training_checkpoint_names('scientific'):counts[str(Path(plan['output_root'])/(label+'.pt'))]=2
    counts[str(Path(plan['output_root'])/'TRAIN_FINAL.npz')]=3
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}

def batch_order_launch_facts(path,sha256):
    p=read_plan(path,sha256);need(is_batch_order_candidate(p)and p.get('role')=='scientific'and p.get('kind')==FIRST_SIDE_MODEL_FUNCTION and Path(path)==EVIDENCE/(BATCH_ORDER_NAME+'_PLAN.json')and p.get('stage')==BATCH_ORDER_NAME.lower()and p.get('profile')==first_side_profile('scientific')and p.get('output_root')==str(EVIDENCE/BATCH_ORDER_NAME)and type(p.get('max_invocations'))is int and p['max_invocations']==1,'BATCH_ORDER_SCI_EXACT_IDENTITY')
    expected=FIRST_SIDE_CORE_INPUTS|{'initial_result','initial_terminal'}|TRAINING_SCI_INPUTS
    need(type(p.get('inputs'))is dict and set(p['inputs'])==expected and all(p['inputs'][k]==v for k,v in FIRST_SIDE_SCOPE_DEPENDENCIES.items()),'BATCH_ORDER_EXACT_INPUTS')
    for binding in p['inputs'].values():_typed_ref(binding)
    need({k for k,v in p['inputs'].items()if Path(v['path']).suffix!='.json'}=={'feature_archive','target_arrays'}and all(Path(p['inputs'][k]['path']).suffix=='.npz'for k in('feature_archive','target_arrays')),'BATCH_ORDER_NO_CHECKPOINT_INPUT')
    q=_typed_ref(p.get('source_qualification'));need(Path(q['path']).parent==EVIDENCE and Path(q['path']).suffix=='.json'and p.get('operator')=={'path':str(REPO/WORKER),'sha256':p['source_owners'][WORKER]},'BATCH_ORDER_Q_OPERATOR')
    need(p['recipe']==RECIPE and all(first_side_support_flags(p['metadata']['batch_support']))and p['execution']==training_execution_profile('scientific')and p['limits']==first_side_limits('scientific',p['metadata']['batch_support'])and all(type(v)is int for v in p['limits'].values())and p['output_names']==first_side_output_names('scientific')and p['physical_io']==batch_order_physical_io(p),'BATCH_ORDER_UNCHANGED_RECIPE_COUNTS_RESOURCES')
    need(p['training_authorized']is p['scientific_fit_authorized']is True and p['bounded_optimizer_updates_authorized']is False and all(p[k]is False for k in('TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')),'BATCH_ORDER_ROLE_AUTHORITY')
    batch_order_source_qualification(p);root=Path(p['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'BATCH_ORDER_FRESH_ROOT')
    return {'role':'scientific','execution':p['execution'],'name':BATCH_ORDER_NAME,'output_root':str(root)}

def batch_order_physical_sources(plan,physical_scope):
    qualified=batch_order_source_qualification(plan);allowed=qualified['qualified_source_owner_differences'];owners=plan['source_owners']
    return all(owners.get(k)==(allowed[k]['current']if k in allowed else v['sha256'])and(k not in allowed or v['sha256']==allowed[k]['baseline'])for k,v in physical_scope['immutable_owners'].items())

def batch_order_prior_reboots(policy,plan,after):
    scope=batch_order_source_qualification(plan)['scope'];jobs=policy['current_work']['direction_low_adverse_work']['next_first_side_candidate']['jobs'];refs=[]
    for role in TRAINING_ROLES:
        previous_gate=policy[jobs[role]['stage']]
        need(all(type(previous_gate[k])is int and previous_gate[k]==1 for k in('claimed_invocations','completed_invocations'))and previous_gate['plan']==scope['baseline_plans'][role]and previous_gate['status']=='COMPLETE_CONSUMED_QUALIFIED','BATCH_ORDER_BASELINE_JOBS_CONSUMED')
        binding=_typed_ref(previous_gate['physical_reboot']);previous=_first_side_reboot_read(binding,sealed=True);_first_side_reboot_boot(previous['after'])
        need(previous['schema_version']==FIRST_SIDE_REBOOT_SCHEMA and previous['status']=='PASS_NEW_PHYSICAL_BOOT_QUALIFIED'and previous['role']==role and previous['plan']==previous_gate['plan']==jobs[role]['plan']and after['physical_windows_boot_id']>previous['after']['physical_windows_boot_id'],'BATCH_ORDER_BOOT_AFTER_ALL_PRIOR_OPTIMIZER_JOBS')
        refs.append(binding)
    return refs

# Joint DATA/INITIAL is a separate opt-in task; existing first-hit/first-side roles stay unchanged.
JOINT_MODEL_FUNCTION='native_m5_joint_state_path'
JOINT_NAMES={r:'M5_JOINT_STATE_PATH_'+r.upper()+'_20261208_001'for r in('data','initial')}
JOINT_SCHEMAS={r:'gx1_native_m5_joint_state_path_'+r+'_v1_plan'for r in JOINT_NAMES}
JOINT_SCOPE={'path':str(EVIDENCE/'M5_JOINT_STATE_PATH_DATA_INITIAL_SOURCE_20261208_001_SOURCE_SCOPE.json'),
    'sha256':'41800470711f30e64634daadcffcc6d1eb8f87863c47d6c74d9e643ce33dee82'}
JOINT_FIXED_REFS={
    'scope_authorization':JOINT_SCOPE,
    'statistics_result':{'path':str(EVIDENCE/'M5_JOINT_STATE_PATH_TRAIN_STATS_20261208_001_RESULT.json'),'sha256':'67891d44bbb721899a9f97e640911f3a5d123b0c74548414c363827678f18430'},
    'statistics_review':{'path':str(REPO/'docs/M5_JOINT_STATE_PATH_TRAIN_STATISTICS_REVIEW_20261208.json'),'sha256':'c406a87a47a2acee148ed2bda5056921e8a4978d6d2239e67d181243b6a5eb78'},
    'design':{'path':str(EVIDENCE/'M5_JOINT_NATIVE_STATE_PATH_20261208_001_DESIGN.json'),'sha256':'3503a742be516d142a104de576a16e784686ed4bd74782118e87ba5601a00c91'},
    'normalization':{'path':'/home/andre2/GX1_RUNS/NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001/NORMALIZATION.json','sha256':'d9483e66e2db7575feb237aa2d3479216aa512938a43d242629a333b73f01157'},
    'input_binding':{'path':'/home/andre2/GX1_RUNS/NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001/INPUT_BINDING.json','sha256':'99f7623880b32ae4f72d99a9309bde1a3b8b9b8562723abe6d825e4f4cbf38a3'}}
JOINT_DATA_REFS={
    'parent_physical_review':{'path':str(EVIDENCE/'M5_FIRST_SIDE_TRUTH_OBJECTIVE_COVERAGE_20261208_001_PARENT_PHYSICAL_REVIEW.json'),'sha256':'b356e7b7e604d61612edac6a6fb80d3f6d2a1c3dfe867175cfc2aa6707ecb582'},
    'HLC_dataset':{'path':'/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_TARGET_QUALIFICATION_20261125_001/FUTURE_STATE_HLC_DATASET001.json','sha256':'a2090061047f9befcca7befcf645aa9084e51cd2922b66836db2014efcba089d'},
    'HLC_certificate':{'path':'/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_TARGET_QUALIFICATION_20261125_001/ALL_TF_PROVIDER_HLC_CERTIFICATE001.json','sha256':'5d2df9f7ade9e29cd8dca17bb1d9b1ed7dd5ec88b6adc0c4a7bcb7153591bd2c'},
    'state_arrays':{'path':'/home/andre2/GX1_RUNS/NATIVE_ALL_TF_PROVIDER_HLC_TARGET_QUALIFICATION_20261125_001/FUTURE_STATE_HLC_TARGETS001.npz','sha256':'16928433b769b53935a5ca6ad5a04e7d903063f6f01b1c0f8736f8ec7af3fcee'},
    'raw_certificate':{'path':'/home/andre2/GX1_RUNS/GX1_M5_PRICE_PATH_RESEARCH_20261202_001/RAW_001/RAW_CERTIFICATE.json','sha256':'63c807468f84dc510931efc78d86903b2fb463fb015fc53e5bbe367c1ec06c65'},
    'raw_headers':{'path':'/home/andre2/GX1_RUNS/GX1_M5_PRICE_PATH_RESEARCH_20261202_001/RAW_001/RAW_ARRAY_HEADERS.json','sha256':'945f9fc934d7206987ae58a17a463985dae92bf85ac74e752e880b266ab98936'},
    'raw_arrays':{'path':'/home/andre2/GX1_RUNS/GX1_M5_PRICE_PATH_RESEARCH_20261202_001/RAW_001/RAW_TARGETS.npz','sha256':'01ecd004c16f2d7b8c1cc1e51bcc7091d19cbc996e3e3f8acd4f75ea1c0d631f'}}
JOINT_INITIAL_REFS={
    'recipe_reference':{'path':str(EVIDENCE/'M5_FIRST_SIDE_CONDITIONAL_SCI_20261208_001_PLAN.json'),'sha256':'7a6419f1c521f11f3705a19a8c2231a72ef0aaea68c91aeb720a9edadd8a4e34'},
    'feature_snapshot':{'path':'/home/andre2/GX1_RUNS/NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001/FEATURE_INPUTS.json','sha256':'a01de76521d9c831302ff3f2509815fadc8f90448b1f997732307caa7ac1088c'},
    'feature_archive':{'path':'/home/andre2/GX1_RUNS/NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001/FEATURE_INPUTS.npz','sha256':'5630e2d383f26dc90e4cab1aed56947b143968ddc09f5b9eb8fa61c7bbb5b58b'}}
JOINT_DATA_INPUTS=set(JOINT_FIXED_REFS)|set(JOINT_DATA_REFS)
JOINT_INITIAL_INPUTS=set(JOINT_FIXED_REFS)|set(JOINT_INITIAL_REFS)|{
    'data_result','data_terminal','data_qualification','target_arrays','target_certificate','task_contract','fit_statistics'}
JOINT_NUMERICAL_OWNERS={
    'gx1/contracts/native_m5_low_adverse_targets_v1.py':'24d9412d5299a89c8dfb2a24f9e1c10b3eac2efb0fe56145f13906c8ba6aeb25',
    'gx1/contracts/market_state_ta_integrated_objective_v1.py':'d5221b0a1a3edf11c585cbeae3295158982d4df54dac6a3df73f9f538b3006a0',
    'gx1/models/native_m5_low_adverse_mean_v1.py':'5f0251a5c7f0d0320b61e5e7bf62566623a507269ffa506dabe99513b25a2dbb'}
JOINT_DATA_LIMITS={'NPZ_file_SHA_checks':4,'NPZ_archive_decodes':2,'NPZ_arrays_decoded':25,
    'projection_calls':1,'target_archive_writes':1,'target_archive_readbacks':1,
    'target_prepublication_validations':1,'target_arrays_readback':19,'target_statistics_fits':0,
    'prior_fits':0,'normalization_fits':0,'model_constructions':0,'NN_forwards':0,'optimizer_updates':0,
    'model_fits':0,'backward_calls':0,'TEST_rows':0}
JOINT_DATA_OUTPUTS=sorted(['CLAIM.json','JOINT_TARGETS.npz','TASK_CONTRACT.json','TARGET_CERTIFICATE.json',
    'FIT_STATISTICS.json','DATA_QUALIFICATION.json','RESULT.json','TERMINAL.json'])


def is_joint(plan):
    return type(plan)is dict and plan.get('model_function')==JOINT_MODEL_FUNCTION


def joint_schema(role):
    need(type(role)is str and role in JOINT_NAMES,'JOINT_DATA_INITIAL_ONLY')
    return JOINT_SCHEMAS[role]


def joint_profile(role):
    joint_schema(role)
    return 'gx1_capped_cpu_audit_v1'if role=='data'else JOINT_MODEL_FUNCTION+'_cuda_v1'


def joint_limits(role):
    role=role.get('role')if type(role)is dict else role
    joint_schema(role)
    if role=='data':return copy.deepcopy(JOINT_DATA_LIMITS)
    return {**role_limits(),'target_arrays_decoded':19}


def joint_output_names(role):
    joint_schema(role)
    return list(JOINT_DATA_OUTPUTS)if role=='data'else output_names()


def joint_batch_support(support):
    keys={'rows','batch_rows','batches','tail_rows','state_known_counts_by_batch',
        'continuous_known_counts_by_batch','any_known_by_batch','all_batches_any_known'}
    need(type(support)is dict and set(support)==keys,'JOINT_BATCH_SUPPORT_KEYS')
    for key,value in(('rows',TRAIN_ROWS),('batch_rows',96),('batches',3694),('tail_rows',22)):
        need(type(support[key])is int and support[key]==value,'JOINT_BATCH_GEOMETRY')
    state=support['state_known_counts_by_batch'];continuous=support['continuous_known_counts_by_batch']
    flags=support['any_known_by_batch']
    need(type(state)is dict and set(state)=={'A','C','S'}and all(type(v)is list and len(v)==3694 for v in state.values())
        and type(continuous)is list and len(continuous)==3694
        and type(flags)is list and len(flags)==3694 and all(type(v)is bool for v in flags),'JOINT_BATCH_SUPPORT_AXES')
    for i,paths in enumerate(continuous):
        rows=22 if i==3693 else 96
        need(all(type(state[k][i])is list and len(state[k][i])==5
            and all(type(v)is int and 0<=v<=rows for v in state[k][i])for k in state)
            and all(state['S'][i][j]<=state['C'][i][j]<=state['A'][i][j]for j in range(5))
            and type(paths)is list and len(paths)==5 and all(type(row)is list and len(row)==7
            and all(type(v)is int and 0<=v<=rows for v in row)for row in paths),'JOINT_BATCH_SUPPORT_COUNTS')
        need(flags[i]is(sum(state['A'][i])+sum(map(sum,paths))>0),'JOINT_BATCH_SUPPORT_MEMBERSHIP')
    need(type(support['all_batches_any_known'])is bool
        and support['all_batches_any_known']is all(flags),'JOINT_BATCH_SUPPORT_CLOSURE')
    return support


def joint_physical_io(plan):
    role=plan.get('role');joint_schema(role);name=JOINT_NAMES[role]
    need(is_joint(plan)and plan.get('name')==name and plan.get('output_root')==str(EVIDENCE/name),'JOINT_IO_IDENTITY')
    if role=='data':
        counts={plan['inputs'][k]['path']:3 for k in('state_arrays','raw_arrays')}
        counts[str(EVIDENCE/name/'JOINT_TARGETS.npz')]=3
        need(len(counts)==3,'JOINT_DISTINCT_PAYLOADS')
    else:
        counts={plan['inputs']['feature_archive']['path']:4,plan['inputs']['target_arrays']['path']:3,
            str(EVIDENCE/name/'INITIAL.pt'):2,str(EVIDENCE/name/'INITIAL_PREDICTIONS.npz'):3}
        need(len(counts)==4,'JOINT_DISTINCT_PAYLOADS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def joint_launch_facts(path,sha256):
    p=read_plan(path,sha256);role=p.get('role');joint_schema(role);name=JOINT_NAMES[role]
    need(is_joint(p)and p.get('kind')==JOINT_MODEL_FUNCTION and p.get('schema_version')==joint_schema(role)
        and p.get('name')==name and Path(path)==EVIDENCE/(name+'_PLAN.json')and p.get('stage')==name.lower()
        and p.get('profile')==joint_profile(role)and p.get('output_root')==str(EVIDENCE/name)
        and type(p.get('max_invocations'))is int and p['max_invocations']==1,'JOINT_PLAN_IDENTITY')
    expected=JOINT_DATA_INPUTS if role=='data'else JOINT_INITIAL_INPUTS
    need(type(p.get('inputs'))is dict and set(p['inputs'])==expected,'JOINT_EXACT_INPUTS')
    for ref in p['inputs'].values():
        _typed_ref(ref);need('..'not in Path(ref['path']).parts,'JOINT_CANONICAL_INPUT_PATH')
    fixed={**JOINT_FIXED_REFS,**(JOINT_DATA_REFS if role=='data'else JOINT_INITIAL_REFS)}
    need(all(p['inputs'][k]==v for k,v in fixed.items()),'JOINT_FROZEN_INPUT_REFS')
    if role=='initial':
        outputs={'data_result':'RESULT.json','data_terminal':'TERMINAL.json','data_qualification':'DATA_QUALIFICATION.json',
            'target_arrays':'JOINT_TARGETS.npz','target_certificate':'TARGET_CERTIFICATE.json',
            'task_contract':'TASK_CONTRACT.json','fit_statistics':'FIT_STATISTICS.json'}
        need(all(p['inputs'][k]['path']==str(EVIDENCE/JOINT_NAMES['data']/v)for k,v in outputs.items()),'JOINT_OWN_DATA_PATHS')
    binary={k for k,v in p['inputs'].items()if Path(v['path']).suffix!='.json'}
    need(binary==({'state_arrays','raw_arrays'}if role=='data'else{'feature_archive','target_arrays'})
        and all(Path(p['inputs'][k]['path']).suffix=='.npz'for k in binary),'JOINT_NO_WEIGHT_OR_RAW_FEATURE_INPUTS')
    owners=p.get('source_owners')
    need(type(owners)is dict and WORKER in owners
        and 'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py'in owners
        and all(type(v)is str and re.fullmatch('[0-9a-f]{64}',v)for v in owners.values())
        and all(owners.get(k)==v for k,v in JOINT_NUMERICAL_OWNERS.items()),'JOINT_SOURCE_OWNERS')
    operator=_typed_ref(p.get('operator'));q=_typed_ref(p.get('source_qualification'))
    need(operator=={'path':str(REPO/WORKER),'sha256':owners[WORKER]}
        and Path(q['path']).parent==EVIDENCE and Path(q['path']).suffix=='.json','JOINT_Q_OPERATOR')
    profile=copy.deepcopy(FIRST_SIDE_DATA_EXECUTION)if role=='data'else execution_profile()
    need(p.get('execution')==profile and all(type(p['execution'][k])is int for k,v in profile.items()if type(v)is int)
        and type(p['execution'].get('cpu_affinity'))is list and all(type(v)is int for v in p['execution']['cpu_affinity'])
        and p.get('limits')==joint_limits(role)and all(type(v)is int for v in p['limits'].values())
        and p.get('output_names')==joint_output_names(role)and p.get('physical_io')==joint_physical_io(p)
        and type(p['physical_io']['total_payload_opens'])is int
        and all(type(v)is int for v in p['physical_io']['per_path_open_counts'].values()),'JOINT_RESOURCES_COUNTS_IO')
    need(type(p.get('metadata'))is dict,'JOINT_METADATA')
    joint_batch_support(p['metadata'].get('batch_support'))
    if role=='initial':
        spec=p['metadata'].get('model_contract')
        need(p.get('recipe')==RECIPE and type(spec)is dict and spec.get('model_function')==JOINT_MODEL_FUNCTION
            and type(spec.get('FIT_rows'))is int and spec['FIT_rows']==TRAIN_ROWS
            and type(spec.get('contract_sha256'))is str and re.fullmatch('[0-9a-f]{64}',spec['contract_sha256']),'JOINT_FRESH_FACTORY_RECIPE')
    need(all(p.get(k)is False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized',
        'TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority'))
        and 'training_order_identity'not in p,'JOINT_NO_TRAINING_AUTHORITY')
    root=Path(p['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'JOINT_FRESH_ROOT')
    return {'role':role,'execution':profile,'name':name,'output_root':str(root)}


def require_joint_data_execution(path,sha256,*,bound_metadata,environ=None,argv=None,executable=None,cwd=None):
    p=read_plan(path,sha256);facts=joint_launch_facts(path,sha256);args=sys.argv if argv is None else argv
    preflight=args[-1:]==['--preflight'];expected=['--plan-json',str(path),'--plan-sha256',sha256]+(['--preflight']if preflight else[])
    need(p['role']=='data'and Path(Path.cwd()if cwd is None else cwd)==REPO
        and Path(sys.executable if executable is None else executable).absolute()==REPO/'.venv/bin/python'
        and len(args)==len(expected)+1 and Path(args[0])==REPO/WORKER
        and Path(args[0]).resolve()==REPO/WORKER and args[1:]==expected,'JOINT_DATA_CLI')
    need(type(bound_metadata)is dict and bound_metadata.get('plan')=={'path':str(path),'sha256':sha256}
        and bound_metadata.get('plan_value')==p and bound_metadata.get('preflight')is preflight
        and bound_metadata.get('output_root')==facts['output_root']and type(bound_metadata.get('policy'))is dict
        and type(bound_metadata.get('documents'))is dict and type(bound_metadata.get('payload_guard'))is dict
        and bound_metadata['payload_guard'].get('physical_payload_opens')=={},'JOINT_DATA_METADATA')
    env=os.environ if environ is None else environ
    expected={PREFIX:'true',PREFIX+'_ROLE':'data',PREFIX+'_PLAN_JSON':str(path),PREFIX+'_PLAN_SHA256':sha256,
        'GX1_CAPPED_CLASS':'audit','GX1_TRAINER_EXECUTION_MODE':'canonical','GX1_TRAINER_MAX_WALL_SECONDS':'600',
        'GX1_TRAINER_MODEL_MAX_WALL_SECONDS':'570'}
    need(all(env.get(k)==v for k,v in expected.items())and all(not k.startswith(PREFIX)or k in expected for k in env)
        and all(v in('false','')for k,v in env.items()if k.startswith('GX1_NATIVE_')and not k.startswith(PREFIX)),'JOINT_DATA_PROTECTED_ENV')
    proof=guards.require_capped_cpu_audit_execution();require_first_side_data_kernel(proof);guards.require_capped_lock_ancestry()
    return {'role':'data','preflight':preflight,'execution':proof,'training_authority_granted':False,
        'bounded_update_authority_granted':False,'scientific_fit_authority_granted':False}

# Exact bounded joint mechanics only; DATA/INITIAL and scientific identities are not changed.
JOINT_TRAINING_NAMES={r:'M5_JOINT_STATE_PATH_'+r.upper()+'_20261208_001'for r in('warm','cold')}
JOINT_TRAINING_SCHEMA='gx1_native_m5_joint_state_path_training_v1_plan'
JOINT_TRAINING_SCOPE={'path':str(EVIDENCE/'M5_JOINT_STATE_PATH_WARM_COLD_SOURCE_20261208_001_SOURCE_SCOPE.json'),
    'sha256':'9e3af412bb86e0107096be574f96703c41b0d8aa1a386b9216f8bc2c2f3a09dd'}
JOINT_PHYSICAL_REBOOT_SCOPE={'path':str(EVIDENCE/'M5_JOINT_STATE_PATH_PHYSICAL_REBOOT_SOURCE_SCOPE_20261208_001.json'),
    'sha256':'a637bd3782cfe73fc1306065499a9f9c2ab8ecf48323349f27809930611e1364'}
JOINT_REBOOT_SCHEMA='gx1_joint_state_path_physical_reboot_receipt_v1'
JOINT_TRAINING_INPUTS=JOINT_INITIAL_INPUTS|{'initial_result','initial_terminal'}


def is_joint_training(plan):
    return is_joint(plan)and plan.get('schema_version')==JOINT_TRAINING_SCHEMA and plan.get('role')in JOINT_TRAINING_NAMES


def joint_training_limits(role,support):
    need(type(role)is str and role in JOINT_TRAINING_NAMES,'JOINT_WARM_COLD_ONLY')
    flags=joint_batch_support(support)['any_known_by_batch']
    return {**training_role_limits(role,RECIPE,flags),'target_arrays_decoded':19}


def joint_training_physical_io(plan):
    role=plan.get('role');name=JOINT_TRAINING_NAMES.get(role)
    need(name is not None and is_joint_training(plan)and plan.get('name')==name
        and plan.get('output_root')==str(EVIDENCE/name),'JOINT_TRAINING_IO_IDENTITY')
    counts={plan['inputs']['feature_archive']['path']:4,plan['inputs']['target_arrays']['path']:3}
    if role=='cold':counts[plan['inputs']['restore_checkpoint']['path']]=4
    for label in training_checkpoint_names(role):counts[str(EVIDENCE/name/(label+'.pt'))]=2
    need(len(counts)==2+int(role=='cold')+len(training_checkpoint_names(role)),'JOINT_TRAINING_DISTINCT_PAYLOADS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def joint_training_launch_facts(path,sha256):
    p=read_plan(path,sha256);role=p.get('role');name=JOINT_TRAINING_NAMES.get(role)
    need(name is not None and is_joint_training(p)and p.get('kind')==JOINT_MODEL_FUNCTION
        and p.get('name')==name and Path(path)==EVIDENCE/(name+'_PLAN.json')and p.get('stage')==name.lower()
        and p.get('profile')==JOINT_MODEL_FUNCTION+'_training_cuda_v1'and p.get('output_root')==str(EVIDENCE/name)
        and type(p.get('max_invocations'))is int and p['max_invocations']==1,'JOINT_TRAINING_PLAN_IDENTITY')
    need(type(p.get('inputs'))is dict and set(p['inputs'])==JOINT_TRAINING_INPUTS|(TRAINING_COLD_INPUTS if role=='cold'else set())
        and p['inputs']['scope_authorization']==JOINT_TRAINING_SCOPE,'JOINT_TRAINING_EXACT_INPUTS')
    for ref in p['inputs'].values():
        _typed_ref(ref);need('..'not in Path(ref['path']).parts,'JOINT_TRAINING_CANONICAL_INPUT')
    scope=_first_side_reboot_read(JOINT_TRAINING_SCOPE)
    need(scope['schema_version']=='gx1_joint_state_path_warm_cold_source_scope_v1'
        and scope['schema']==JOINT_TRAINING_SCHEMA and scope['names']==JOINT_TRAINING_NAMES
        and scope['roles']==['warm','cold']and scope['model_function']==JOINT_MODEL_FUNCTION
        and scope['source_preparation_and_focused_CPU_tests_authorized']is True
        and scope['genuine_payload_reads_authorized']is scope['genuine_native_model_or_optimizer_work_authorized']is False,
        'JOINT_TRAINING_SOURCE_SCOPE')
    fixed={k:v for k,v in JOINT_FIXED_REFS.items()if k!='scope_authorization'}
    fixed.update({k:v for k,v in JOINT_INITIAL_REFS.items()if k!='recipe_reference'})
    fixed.update(recipe_reference=scope['own_INITIAL']['plan'],initial_result=scope['own_INITIAL']['result'],
        initial_terminal=scope['own_INITIAL']['terminal'],data_result=scope['data']['result'],data_terminal=scope['data']['terminal'])
    fixed.update({key:scope['data']['outputs'][out]for key,out in(('data_qualification','data_qualification'),
        ('target_arrays','joint_targets'),('target_certificate','target_certificate'),('task_contract','task_contract'),('fit_statistics','fit_statistics'))})
    need(all(p['inputs'][k]==v for k,v in fixed.items()),'JOINT_TRAINING_OWN_DATA_INITIAL_REFS')
    warm=EVIDENCE/JOINT_TRAINING_NAMES['warm']
    if role=='cold':
        cold={'restore_plan':EVIDENCE/(warm.name+'_PLAN.json'),'restore_result':warm/'RESULT.json','restore_terminal':warm/'TERMINAL.json',
            'restore_receipt':warm/'CURSOR001_RECEIPT.json','reference_receipt':warm/'REFERENCE_CURSOR002_RECEIPT.json','restore_checkpoint':warm/'CURSOR001.pt'}
        need(all(p['inputs'][k]['path']==str(v)for k,v in cold.items()),'JOINT_TRAINING_OWN_WARM_RESTORE_PATHS')
    binary={k for k,v in p['inputs'].items()if Path(v['path']).suffix!='.json'}
    need(binary==({'feature_archive','target_arrays','restore_checkpoint'}if role=='cold'else{'feature_archive','target_arrays'})
        and all(Path(p['inputs'][k]['path']).suffix==('.pt'if k=='restore_checkpoint'else'.npz')for k in binary),'JOINT_TRAINING_NO_INITIAL_WEIGHTS')
    owners=p.get('source_owners')
    need(type(owners)is dict and WORKER in owners and all(type(v)is str and re.fullmatch('[0-9a-f]{64}',v)for v in owners.values())
        and all(owners.get(k)==v['sha256']for k,v in scope['immutable_math_owners'].items()),'JOINT_TRAINING_IMMUTABLE_NUMERICS')
    operator=_typed_ref(p.get('operator'));q=_typed_ref(p.get('source_qualification'))
    need(operator=={'path':str(REPO/WORKER),'sha256':owners[WORKER]}and Path(q['path']).parent==EVIDENCE
        and Path(q['path']).suffix=='.json','JOINT_TRAINING_Q_OPERATOR')
    execution=training_execution_profile(role);support=p.get('metadata',{}).get('batch_support')
    spec=p.get('metadata',{}).get('model_contract',{})
    need(p.get('recipe')==scope['recipe']==RECIPE and p.get('architecture')==scope['architecture']
        and spec.get('contract_sha256')==scope['model_contract_sha256']and spec.get('model_function')==JOINT_MODEL_FUNCTION
        and p.get('execution')==execution and all(type(p['execution'][k])is int for k,v in execution.items()if type(v)is int)
        and type(p['execution'].get('cpu_affinity'))is list and all(type(v)is int for v in p['execution']['cpu_affinity'])
        and p.get('limits')==joint_training_limits(role,support)and all(type(v)is int for v in p['limits'].values())
        and p.get('output_names')==training_output_names(role)and p.get('physical_io')==joint_training_physical_io(p)
        and type(p['physical_io']['total_payload_opens'])is int and all(type(v)is int for v in p['physical_io']['per_path_open_counts'].values()),
        'JOINT_TRAINING_RECIPE_COUNTS_IO')
    need(p.get('training_authorized')is p.get('bounded_optimizer_updates_authorized')is True
        and all(p.get(k)is False for k in('scientific_fit_authorized','TEST_authorized','run_authority','M1_used','GC_used',
        'TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority'))and 'training_order_identity'not in p,'JOINT_TRAINING_BOUND_ROLE_AUTHORITY')
    root=Path(p['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'JOINT_TRAINING_FRESH_ROOT')
    return {'role':role,'execution':execution,'name':name,'output_root':str(root)}


# Explicit dynamic-state/first-turn generation; legacy one-use campaigns stay closed.
DYNAMIC_MODEL_FUNCTION = 'native_m5_dynamic_state_transition'
DYNAMIC_SCHEMA = 'gx1_native_m5_dynamic_state_transition_v1_plan'
DYNAMIC_SCOPE = {'path': str(EVIDENCE / 'M5_DYNAMIC_STATE_TRANSITION_SOURCE_20261208_001_SCOPE.json'),
    'sha256': 'f9e502723acc9a8dc6cef41a34f08806ce39c91957576f4201d23a92fb97c44b'}
DYNAMIC_FAILED_DATA_NAME = 'M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001'
DYNAMIC_NAMES = {'data': 'M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_002',
                 'initial': 'M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_003'}
DYNAMIC_DATA_INPUTS = {'scope_authorization', 'task_contract', 'target_certificate', 'fit_statistics',
    'target_arrays', 'native_manifest', 'normalization', 'input_binding', 'recipe_reference',
    'failed_state_tape', 'failed_target_arrays', 'failed_target_certificate', 'failed_plan',
    'failed_claim', 'failed_terminal', 'support_audit'}
DYNAMIC_INITIAL_INPUTS = TRAINING_CORE_INPUTS | {'dynamic_target_arrays', 'dynamic_target_certificate',
    'dynamic_task_contract', 'dynamic_fit_statistics', 'native_manifest'}
DYNAMIC_DATA_LIMITS = {'raw_archive_decodes': 0, 'raw_arrays_decoded': 0,
    'target_archive_decodes': 1, 'target_arrays_decoded': 19, 'state_tape_builds': 0,
    'dynamic_projection_calls': 0, 'target_statistics_fits': 1, 'prior_fits': 1,
    'base_statistics_refits': 0, 'normalization_fits': 0, 'target_archive_writes': 0,
    'target_archive_readbacks': 0, 'target_prepublication_validations': 0,
    'target_arrays_readback': 0, 'NPZ_file_SHA_checks': 5, 'output_payload_SHA_checks': 0,
    'failed_target_archive_decodes': 1, 'failed_target_arrays_decoded': 25,
    'model_constructions': 0, 'NN_forwards': 0, 'optimizer_constructions': 0,
    'optimizer_updates': 0, 'backward_calls': 0, 'model_fits': 0, 'TEST_rows': 0}


def is_dynamic(plan):
    return type(plan) is dict and plan.get('model_function') == DYNAMIC_MODEL_FUNCTION


def dynamic_role_limits(role):
    need(type(role) is str and role in DYNAMIC_NAMES, 'DYNAMIC_SOURCE_QUALIFIED_ROLES_ONLY')
    if role == 'data':
        return copy.deepcopy(DYNAMIC_DATA_LIMITS)
    value = joint_limits('initial')
    value.update(score_calls=3, dynamic_target_archive_decodes=1,
                 dynamic_target_arrays_decoded=25, base_statistics_refits=0)
    return value


def dynamic_output_names(role):
    dynamic_role_limits(role)
    if role == 'initial':
        return joint_output_names('initial')
    return sorted(['CLAIM.json', 'RESULT.json', 'TERMINAL.json', 'DYNAMIC_TASK_CONTRACT.json',
        'DYNAMIC_FIT_STATISTICS.json', 'DATA_QUALIFICATION.json'])


def dynamic_execution_profile(role):
    dynamic_role_limits(role)
    return copy.deepcopy(FIRST_SIDE_DATA_EXECUTION) if role == 'data' else execution_profile()


def dynamic_physical_io(plan):
    role = plan.get('role'); dynamic_role_limits(role); root = Path(plan['output_root'])
    if role == 'data':
        counts = {plan['inputs'][k]['path']: 3 for k in ('target_arrays', 'failed_target_arrays')}
        counts[plan['inputs']['failed_state_tape']['path']] = 1
        need(len(counts) == 3, 'DYNAMIC_DATA_DISTINCT_PAYLOADS')
    else:
        counts = {plan['inputs']['feature_archive']['path']: 4,
            plan['inputs']['target_arrays']['path']: 3,
            plan['inputs']['dynamic_target_arrays']['path']: 3,
            str(root / 'INITIAL.pt'): 2, str(root / 'INITIAL_PREDICTIONS.npz'): 3}
        need(len(counts) == 5, 'DYNAMIC_INITIAL_DISTINCT_PAYLOADS')
    return {'per_path_open_counts': counts, 'total_payload_opens': sum(counts.values())}


def dynamic_launch_facts(path, sha256):
    plan = read_plan(path, sha256); role = plan.get('role')
    need(type(role) is str and role in DYNAMIC_NAMES, 'DYNAMIC_ROLES_SOURCE_NOT_YET_QUALIFIED')
    name = DYNAMIC_NAMES[role]; root = EVIDENCE / name
    need(is_dynamic(plan) and plan.get('schema_version') == DYNAMIC_SCHEMA
        and plan.get('kind') == DYNAMIC_MODEL_FUNCTION and plan.get('name') == name
        and Path(path) == EVIDENCE / (name + '_PLAN.json') and plan.get('stage') == name.lower()
        and plan.get('profile') == DYNAMIC_MODEL_FUNCTION + '_' + role + '_v1'
        and plan.get('output_root') == str(root)
        and type(plan.get('max_invocations')) is int and plan['max_invocations'] == 1,
        'DYNAMIC_EXACT_PLAN_ROLE_IDENTITY')
    expected = DYNAMIC_DATA_INPUTS if role == 'data' else DYNAMIC_INITIAL_INPUTS
    need(type(plan.get('inputs')) is dict and set(plan['inputs']) == expected
        and plan['inputs']['scope_authorization'] == DYNAMIC_SCOPE, 'DYNAMIC_EXACT_INPUT_ROLES')
    for value in plan['inputs'].values():
        _typed_ref(value); p = Path(value['path'])
        need('..' not in p.parts and p.resolve() == p and p.is_file() and not p.is_symlink(),
             'DYNAMIC_CANONICAL_INPUT_PATH')
    binary = {k for k, v in plan['inputs'].items() if Path(v['path']).suffix != '.json'}
    need(binary == ({'target_arrays', 'failed_target_arrays', 'failed_state_tape'} if role == 'data'
                    else {'feature_archive', 'target_arrays', 'dynamic_target_arrays'})
        and all(Path(plan['inputs'][k]['path']).suffix == '.npz' for k in binary),
        'DYNAMIC_NO_WEIGHT_OR_UNBOUND_PAYLOAD')
    owners = plan.get('source_owners')
    required = {WORKER, 'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py',
        'gx1/contracts/market_state_native_m5_targets_v1.py',
        'gx1/models/native_m5_low_adverse_mean_v1.py',
        'gx1/contracts/market_state_ta_integrated_objective_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py',
        'gx1/contracts/native_m5_direction_io_firewall_v1.py', 'scripts/gx1_capped_run.sh'}
    need(type(owners) is dict and required <= set(owners)
        and type(plan.get('source_owner_count')) is int and plan['source_owner_count'] == len(owners)
        and all(type(v) is str and re.fullmatch('[0-9a-f]{64}', v) for v in owners.values()),
        'DYNAMIC_EXACT_SOURCE_OWNER_SET')
    operator, q = _typed_ref(plan.get('operator')), _typed_ref(plan.get('source_qualification'))
    need(operator == {'path': str(REPO / WORKER), 'sha256': owners[WORKER]}
        and Path(q['path']).parent == EVIDENCE and Path(q['path']).suffix == '.json',
        'DYNAMIC_CANONICAL_OPERATOR_AND_QUALIFICATION')
    profile = dynamic_execution_profile(role)
    need(plan.get('execution') == profile and plan.get('limits') == dynamic_role_limits(role)
        and all(type(v) is int for v in plan['limits'].values())
        and plan.get('output_names') == dynamic_output_names(role)
        and plan.get('physical_io') == dynamic_physical_io(plan)
        and plan.get('recipe') == RECIPE and type(plan.get('architecture')) is dict,
        'DYNAMIC_BOUND_RECIPE_COUNTS_RESOURCES_IO')
    need(type(plan.get('metadata')) is dict, 'DYNAMIC_METADATA')
    joint_batch_support(plan['metadata'].get('batch_support'))
    if role == 'initial':
        spec = plan['metadata'].get('model_contract')
        need(type(spec) is dict and spec.get('model_function') == DYNAMIC_MODEL_FUNCTION
            and type(spec.get('contract_sha256')) is str
            and re.fullmatch('[0-9a-f]{64}', spec['contract_sha256'])
            and type(plan['metadata'].get('runtime')) is dict, 'DYNAMIC_OWN_FACTORY_RUNTIME')
    need(all(plan.get(k) is False for k in ('training_authorized', 'scientific_fit_authorized',
        'bounded_optimizer_updates_authorized', 'TEST_authorized', 'run_authority', 'M1_used',
        'GC_used', 'TEST_read_allowed', 'Entry_Exit_broker_orders_spending_promotion_authority'))
        and 'training_order_identity' not in plan, 'DYNAMIC_DATA_INITIAL_ONLY_AUTHORITY')
    need(root.resolve() == root and not root.exists() and not root.is_symlink(),
         'DYNAMIC_FRESH_OUTPUT_ROOT')
    return {'role': role, 'name': name, 'output_root': str(root), 'execution': profile}


def require_dynamic_execution(path, sha256, role, *, bound_metadata, environ=None,
                              argv=None, executable=None, cwd=None,
                              trainer_check=None, power_check=None):
    plan = read_plan(path, sha256); facts = dynamic_launch_facts(path, sha256)
    args = sys.argv if argv is None else argv; preflight = args[-1:] == ['--preflight']
    expected_args = ['--plan-json', str(path), '--plan-sha256', sha256] + (['--preflight'] if preflight else [])
    need(type(role) is str and role == plan['role']
        and Path(Path.cwd() if cwd is None else cwd) == REPO
        and Path(sys.executable if executable is None else executable).absolute() == REPO / '.venv/bin/python'
        and len(args) == len(expected_args) + 1 and Path(args[0]) == REPO / WORKER
        and Path(args[0]).resolve() == REPO / WORKER and args[1:] == expected_args,
        'DYNAMIC_EXACT_CLI')
    b = bound_metadata
    need(type(b) is dict and b.get('plan') == {'path': str(path), 'sha256': sha256}
        and b.get('plan_value') == plan and b.get('preflight') is preflight
        and b.get('output_root') == facts['output_root'] and type(b.get('policy')) is dict
        and type(b.get('documents')) is dict and type(b.get('payload_guard')) is dict
        and b['payload_guard'].get('physical_payload_opens') == {},
        'DYNAMIC_ZERO_PAYLOAD_INSPECTED_METADATA')
    env = os.environ if environ is None else environ
    if role == 'data':
        expected = {PREFIX: 'true', PREFIX + '_ROLE': 'data', PREFIX + '_PLAN_JSON': str(path),
            PREFIX + '_PLAN_SHA256': sha256, 'GX1_CAPPED_CLASS': 'audit',
            'GX1_TRAINER_EXECUTION_MODE': 'canonical', 'GX1_TRAINER_MAX_WALL_SECONDS': '600',
            'GX1_TRAINER_MODEL_MAX_WALL_SECONDS': '570'}
    else:
        expected = environment_binding(path, sha256, 'initial', facts['execution'])
    need(all(env.get(k) == v for k, v in expected.items())
        and all(not k.startswith(PREFIX) or k in expected for k in env)
        and all(v in ('false', '') for k, v in env.items()
                if k.startswith('GX1_NATIVE_') and not k.startswith(PREFIX)),
        'DYNAMIC_EXACT_PROTECTED_ENVIRONMENT')
    if role == 'data':
        proof = guards.require_capped_cpu_audit_execution()
        require_first_side_data_kernel(proof); guards.require_capped_lock_ancestry()
        return {'role': role, 'preflight': preflight, 'execution': proof,
            'training_authority_granted': False, 'bounded_update_authority_granted': False,
            'scientific_fit_authority_granted': False}
    live, recorded = b.get('live_runtime'), plan['metadata']['runtime']
    need(type(live) is dict and set(live) == set(recorded)
        and all(live[k] == recorded[k] for k in recorded if k != 'observed_utc'),
        'DYNAMIC_EXACT_LIVE_RUNTIME')
    proof = (trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power = (power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
    need(type(power) is dict and power.get('exact_power_verified_before_NN') is True
        and type(power.get('target_power_limit_w')) is int and power['target_power_limit_w'] == 200,
        'DYNAMIC_SIGNED_NVML_200W_BEFORE_NN')
    return {**proof, 'role': role, 'plan': b['plan'], 'preflight': preflight,
        'execution': facts['execution'], 'power_proof': power,
        'initial_baseline_authority_granted': not preflight,
        'training_authority_granted': False, 'bounded_update_authority_granted': False,
        'scientific_fit_authority_granted': False}


_pre_dynamic_launch_facts = launch_facts
_pre_dynamic_physical_io = physical_io
_pre_dynamic_require_execution = require_execution


def launch_facts(path, sha256):
    plan = read_plan(path, sha256)
    return dynamic_training_launch_facts(path,sha256)if is_dynamic_training(plan)else dynamic_launch_facts(path, sha256) if is_dynamic(plan) else _pre_dynamic_launch_facts(path, sha256)


def physical_io(plan):
    return dynamic_training_physical_io(plan)if is_dynamic_training(plan)else dynamic_physical_io(plan) if is_dynamic(plan) else _pre_dynamic_physical_io(plan)


def require_execution(path, sha256, role, *, bound_metadata, **kwargs):
    plan = read_plan(path, sha256)
    if is_dynamic_training(plan):
        return require_dynamic_training_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    if is_dynamic(plan):
        return require_dynamic_execution(path, sha256, role, bound_metadata=bound_metadata, **kwargs)
    return _pre_dynamic_require_execution(path, sha256, role, bound_metadata=bound_metadata, **kwargs)


# Exact dynamic70 WARM/COLD and one chronological TRAIN pass. No launch at import.
DYNAMIC_TRAINING_SCHEMA='gx1_native_m5_dynamic_state_transition_training_v1_plan'
DYNAMIC_TRAINING_SCOPE={'path':str(EVIDENCE/'M5_DYNAMIC_STATE_TRANSITION_TRAINING_SOURCE_20261209_002_SCOPE.json'),
    'sha256':'d349ffa1068e66b55ef47f57ae3fac68f8cc9ea0be7f1b0f82cd5065e8358e42'}
DYNAMIC_TRAINING_NAMES={r:'M5_DYNAMIC_STATE_TRANSITION_'+label+'_20261209_001'for r,label in
    (('warm','WARM'),('cold','COLD'),('scientific','SCI'))}
DYNAMIC_TRAINING_CORE_INPUTS=DYNAMIC_INITIAL_INPUTS|{'data_scope_authorization','initial_plan','initial_result',
    'initial_terminal','initial_prediction'}
DYNAMIC_TRAINING_COLD_INPUTS={'warm_plan','warm_result','warm_terminal','warm_checkpoint'}
DYNAMIC_TRAINING_SCI_INPUTS={'warm_plan','warm_result','warm_terminal','cold_plan','cold_result','cold_terminal'}
DYNAMIC_RECIPE_REFERENCE={'path':str(EVIDENCE/'M5_JOINT_STATE_PATH_INITIAL_20261208_001_PLAN.json'),
    'sha256':'352e2d711f1211e48ba1fcb924c6bcc19e49c00e56ec82b1760ef65aa09fb3c0'}


def is_dynamic_training(plan):
    return is_dynamic(plan)and plan.get('schema_version')==DYNAMIC_TRAINING_SCHEMA and plan.get('role')in DYNAMIC_TRAINING_NAMES


# Dynamic score_calls count primitive joint_state_path_score_sums and
# dynamic_transition_score_sums calls; wrappers/full70 arithmetic add no calls.
def dynamic_training_limits(role,support):
    need(type(role)is str and role in DYNAMIC_TRAINING_NAMES,'DYNAMIC_TRAINING_EXACT_ROLES')
    flags=joint_batch_support(support)['any_known_by_batch']
    need(all(flags),'DYNAMIC_TRAINING_GENUINE_BASE_ALL_BATCHES_SUPPORTED')
    value=training_role_limits(role,RECIPE,flags)
    value.update(target_arrays_decoded=19,dynamic_target_archive_decodes=1,dynamic_target_arrays_decoded=25,
        initial_prediction_archive_decodes=1,initial_prediction_arrays_decoded=11,base_statistics_refits=0)
    if role=='scientific':value['score_calls']=4
    return value


def dynamic_training_output_names(role):
    need(role in DYNAMIC_TRAINING_NAMES,'DYNAMIC_TRAINING_OUTPUT_ROLES');return training_output_names(role,RECIPE)


def dynamic_training_physical_io(plan):
    role=plan.get('role');name=DYNAMIC_TRAINING_NAMES.get(role)
    need(is_dynamic_training(plan)and plan.get('name')==name and plan.get('output_root')==str(EVIDENCE/name),
        'DYNAMIC_TRAINING_IO_IDENTITY')
    counts={plan['inputs'][key]['path']:opens for key,opens in(('feature_archive',4),('target_arrays',3),
        ('dynamic_target_arrays',3),('initial_prediction',3))}
    if role=='cold':counts[plan['inputs']['warm_checkpoint']['path']]=4
    for label in training_checkpoint_names(role,RECIPE):counts[str(EVIDENCE/name/(label+'.pt'))]=2
    if role=='scientific':counts[str(EVIDENCE/name/'TRAIN_FINAL.npz')]=3
    need(len(counts)==4+int(role=='cold')+len(training_checkpoint_names(role,RECIPE))+int(role=='scientific'),
        'DYNAMIC_TRAINING_DISTINCT_INPUT_OUTPUT_PAYLOADS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def dynamic_training_launch_facts(path,sha256):
    plan=read_plan(path,sha256);role=plan.get('role');name=DYNAMIC_TRAINING_NAMES.get(role)
    need(name is not None and is_dynamic_training(plan)and plan.get('kind')==DYNAMIC_MODEL_FUNCTION
        and plan.get('name')==name and Path(path)==EVIDENCE/(name+'_PLAN.json')and plan.get('stage')==name.lower()
        and plan.get('profile')==DYNAMIC_MODEL_FUNCTION+'_training_cuda_v1'and plan.get('output_root')==str(EVIDENCE/name)
        and type(plan.get('max_invocations'))is int and plan['max_invocations']==1,'DYNAMIC_TRAINING_PLAN_IDENTITY')
    expected=DYNAMIC_TRAINING_CORE_INPUTS|(DYNAMIC_TRAINING_COLD_INPUTS if role=='cold'else DYNAMIC_TRAINING_SCI_INPUTS if role=='scientific'else set())
    need(type(plan.get('inputs'))is dict and set(plan['inputs'])==expected
        and plan['inputs']['scope_authorization']==DYNAMIC_TRAINING_SCOPE
        and plan['inputs']['data_scope_authorization']==DYNAMIC_SCOPE
        and plan['inputs']['recipe_reference']==DYNAMIC_RECIPE_REFERENCE,'DYNAMIC_TRAINING_EXACT_SOURCE_DATA_INPUTS')
    for ref in plan['inputs'].values():
        _typed_ref(ref);p=Path(ref['path'])
        need('..'not in p.parts and p.is_file()and not p.is_symlink()and p.resolve()==p,'DYNAMIC_TRAINING_CANONICAL_INPUT_PATH')
    binary={key for key,ref in plan['inputs'].items()if Path(ref['path']).suffix!='.json'}
    need(binary=={'feature_archive','target_arrays','dynamic_target_arrays','initial_prediction'}|({'warm_checkpoint'}if role=='cold'else set())
        and all(Path(plan['inputs'][key]['path']).suffix==('.pt'if key=='warm_checkpoint'else'.npz')for key in binary),
        'DYNAMIC_TRAINING_NO_INITIAL_OR_SCI_WEIGHT_INPUTS')
    initial=EVIDENCE/DYNAMIC_NAMES['initial'];warm=EVIDENCE/DYNAMIC_TRAINING_NAMES['warm'];cold=EVIDENCE/DYNAMIC_TRAINING_NAMES['cold']
    paths={'initial_plan':EVIDENCE/(initial.name+'_PLAN.json'),'initial_result':initial/'RESULT.json',
        'initial_terminal':initial/'TERMINAL.json','initial_prediction':initial/'INITIAL_PREDICTIONS.npz'}
    if role in('cold','scientific'):
        paths.update(warm_plan=EVIDENCE/(warm.name+'_PLAN.json'),warm_result=warm/'RESULT.json',warm_terminal=warm/'TERMINAL.json')
    if role=='cold':paths['warm_checkpoint']=warm/'CURSOR001.pt'
    if role=='scientific':paths.update(cold_plan=EVIDENCE/(cold.name+'_PLAN.json'),cold_result=cold/'RESULT.json',cold_terminal=cold/'TERMINAL.json')
    need(all(plan['inputs'][key]['path']==str(value)for key,value in paths.items()),'DYNAMIC_TRAINING_OWN70_INITIAL_WARM_COLD_PATHS')
    scope=_first_side_reboot_read(DYNAMIC_TRAINING_SCOPE)
    need(scope['schema']==DYNAMIC_TRAINING_SCHEMA and scope['model_function']==DYNAMIC_MODEL_FUNCTION
        and scope['roles']==['warm','cold','scientific']and scope['names']==DYNAMIC_TRAINING_NAMES
        and scope['data_scope_authorization']==DYNAMIC_SCOPE and scope['source_preparation_authorized']is True
        and all(scope[key]is False for key in('execution_authorized','genuine_payload_reads_authorized','genuine_native_model_or_optimizer_work_authorized',
            'training_authorized','TEST_authorized'))and scope['own_INITIAL']=={'name':DYNAMIC_NAMES['initial'],'role':'initial',
                'actual_references_required_at_plan_admission':True}
        and plan['inputs']['data_result']==scope['data']['result']and plan['inputs']['data_terminal']==scope['data']['terminal'],
        'DYNAMIC_TRAINING_SOURCE_ONLY_SCOPE')
    owners=plan.get('source_owners')
    required={WORKER,'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py',
        'gx1/contracts/market_state_native_m5_targets_v1.py','gx1/contracts/native_m5_low_adverse_targets_v1.py',
        'gx1/contracts/market_state_ta_integrated_objective_v1.py','gx1/models/native_m5_low_adverse_mean_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py','gx1/audit/native_future_state_training_v1.py',
        'gx1/audit/qualify_native_m5_full_gc_direction_v1.py','gx1/contracts/native_m5_direction_io_firewall_v1.py',
        'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}
    need(type(owners)is dict and required<=set(owners)and type(plan.get('source_owner_count'))is int
        and plan['source_owner_count']==len(owners)
        and all(type(value)is str and re.fullmatch('[0-9a-f]{64}',value)for value in owners.values())
        and all(type(digest)is str and owners.get(key)==digest for key,digest in scope['immutable_math_owners'].items()),
        'DYNAMIC_TRAINING_QUALIFIED_OWNER_CLOSURE')
    for key in owners:need(not Path(key).is_absolute()and '..'not in Path(key).parts,'DYNAMIC_TRAINING_OWNER_PATH')
    operator=_typed_ref(plan.get('operator'));q=_typed_ref(plan.get('source_qualification'))
    need(operator=={'path':str(REPO/WORKER),'sha256':owners[WORKER]}and Path(q['path']).parent==EVIDENCE
        and Path(q['path']).suffix=='.json','DYNAMIC_TRAINING_SOURCE_Q_OPERATOR')
    support=plan.get('metadata',{}).get('batch_support');spec=plan.get('metadata',{}).get('model_contract',{})
    profile=training_execution_profile(role)
    need(plan.get('recipe')==scope['recipe']==RECIPE and plan.get('architecture')==scope['architecture']
        and spec.get('contract_sha256')==scope['model_contract_sha256']and spec.get('model_function')==DYNAMIC_MODEL_FUNCTION
        and spec.get('dynamic_fit_statistics',{}).get('global_TRAIN_M')==scope['global_TRAIN_M']
        and plan.get('execution')==profile and all(type(plan['execution'][key])is int for key,value in profile.items()if type(value)is int)
        and type(plan['execution']['cpu_affinity'])is list and all(type(v)is int for v in plan['execution']['cpu_affinity'])
        and plan.get('limits')==dynamic_training_limits(role,support)and all(type(v)is int for v in plan['limits'].values())
        and plan.get('output_names')==dynamic_training_output_names(role)and plan.get('physical_io')==dynamic_training_physical_io(plan)
        and type(plan['physical_io']['total_payload_opens'])is int and all(type(v)is int for v in plan['physical_io']['per_path_open_counts'].values())
        and type(plan['metadata'].get('runtime'))is dict,'DYNAMIC_TRAINING_FIXED_RECIPE_COUNTS_IO')
    need(plan.get('training_authorized')is True and plan.get('bounded_optimizer_updates_authorized')is(role in('warm','cold'))
        and plan.get('scientific_fit_authorized')is(role=='scientific')
        and all(plan.get(key)is False for key in('TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed',
            'Entry_Exit_broker_orders_spending_promotion_authority'))and 'training_order_identity'not in plan,
        'DYNAMIC_TRAINING_EXACT_ROLE_ONLY_AUTHORITY')
    root=Path(plan['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'DYNAMIC_TRAINING_FRESH_ROOT')
    return {'role':role,'name':name,'output_root':str(root),'execution':profile}


def require_dynamic_training_execution(path,sha256,role,*,bound_metadata,**kwargs):
    need(is_dynamic_training(read_plan(path,sha256)),'DYNAMIC_TRAINING_EXPLICIT_DISPATCH')
    need(type(bound_metadata)is dict and type(bound_metadata.get('payload_guard'))is dict
        and bound_metadata['payload_guard'].get('physical_payload_opens')=={}
        and bound_metadata['payload_guard'].get('denied_attempts',0)==0,'DYNAMIC_TRAINING_ZERO_PRECLAIM_PAYLOAD')
    # The shared owner calls require_dynamic_physical_reboot for every actual
    # optimizer role; preflight never claims a reboot or training authority.
    return require_training_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)


DYNAMIC_PHYSICAL_REBOOT_SCOPE={'path':str(EVIDENCE/'M5_DYNAMIC_STATE_TRANSITION_PHYSICAL_REBOOT_SOURCE_SCOPE_20261209_003.json'),
    'sha256':'9f8ea83b064047ac160e741539d0bd765ad801f1ecf0d0f695b22c7700dafeb8'}
DYNAMIC_REBOOT_SCHEMA='gx1_dynamic_state_transition_physical_reboot_receipt_v1'


def require_dynamic_physical_reboot(plan,binding,bound_metadata):
    """Read existing policy/immutable proof only; no reboot or telemetry side effects."""
    need(type(bound_metadata)is dict and type(bound_metadata.get('policy'))is dict
        and set(bound_metadata['policy'])=={'path','sha256'},'FIRST_SIDE_PHYSICAL_REBOOT_QUALIFICATION_UNAVAILABLE')
    policyref=bound_metadata['policy'];need(policyref['path']==str(REPO/'NEXT_RUN_POLICY.json'),'PHYSICAL_REBOOT_CURRENT_POLICY')
    policy=_first_side_reboot_read(policyref);gate=policy[plan['stage']]
    jobs=policy['current_work']['direction_low_adverse_work']['dynamic_state_transition_work']['training_campaign']['jobs']
    scope_ref=DYNAMIC_PHYSICAL_REBOOT_SCOPE;receipt_schema=DYNAMIC_REBOOT_SCHEMA
    need(is_dynamic_training(plan)and plan['role']in TRAINING_ROLES and gate['plan']==binding
        and jobs[plan['role']]['plan']==binding and jobs[plan['role']]['stage']==plan['stage']
        and gate.get('physical_reboot_scope')==scope_ref and type(gate.get('physical_reboot'))is dict,
        'DYNAMIC_PHYSICAL_REBOOT_QUALIFICATION_UNAVAILABLE')
    need(gate['status']=='ADMITTED_ONE_USE'and gate['execution_authorized']is True
        and all(type(gate[k])is int and gate[k]==v for k,v in{'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}.items()),
        'PHYSICAL_REBOOT_EXACT_ONE_USE_GATE')
    scope=_first_side_reboot_read(scope_ref);training_scope=_first_side_reboot_read(DYNAMIC_TRAINING_SCOPE)
    need(scope['schema_version']=='gx1_dynamic_state_transition_physical_reboot_source_scope_v1'
        and scope['source_preparation_authorized']is True and scope['physical_reboot_already_user_authorized']is False
        and all(scope[k]is False for k in('actual_reboot_or_training_authority_granted_by_this_scope',
            'execution_authorized','training_authorized','TEST_authorized'))
        and scope['training_scope']==DYNAMIC_TRAINING_SCOPE and scope['data_scope']==DYNAMIC_SCOPE
        and scope['model_function']==DYNAMIC_MODEL_FUNCTION and scope['roles']==['initial','warm','cold','scientific']
        and scope['names']=={'initial':DYNAMIC_NAMES['initial'],**DYNAMIC_TRAINING_NAMES}
        and scope['receipt_schema']==DYNAMIC_REBOOT_SCHEMA
        and all(type(v)is str and plan['source_owners'].get(k)==v for k,v in training_scope['immutable_math_owners'].items()),
        'DYNAMIC_PHYSICAL_REBOOT_SOURCE_ONLY_SCOPE_UNCHANGED_NUMERICS')
    receiptref=_typed_ref(gate['physical_reboot']);receipt=_first_side_reboot_read(receiptref,sealed=True)
    need(receipt['schema_version']==receipt_schema and receipt['status']=='PASS_NEW_PHYSICAL_BOOT_QUALIFIED'
        and receipt['role']==plan['role']and receipt['plan']==binding and receipt['source_commit']==plan['source_commit']
        and receipt['source_qualification']==plan['source_qualification']and receipt['scope_authorization']==scope_ref
        and receipt['training_authority']is False,'PHYSICAL_REBOOT_EXACT_PLAN_SOURCE_ROLE')
    before,after=receipt['before'],receipt['after'];before_time=_first_side_reboot_boot(before);after_time=_first_side_reboot_boot(after)
    need(after['physical_windows_boot_id']>before['physical_windows_boot_id']and after_time>before_time
        and after['wsl_boot_id']!=before['wsl_boot_id'],'PHYSICAL_REBOOT_NEW_WINDOWS_AND_WSL_BOOT')
    pre,dispatch,post,proof=(_first_side_reboot_read(receipt[k],sealed=k!='postboot_proof')for k in('pre_inspection','dispatch','post_inspection','postboot_proof'))
    need(all(v['readiness_clearance']is True and type(v['unknowns'])is list and not v['unknowns']
        and v['initial_maintenance_pending_exception']is False for v in(pre,post)),
        'PHYSICAL_REBOOT_WHOLE_HOST_CLEARANCE')
    need(dispatch['command']==['shutdown.exe','/r','/t','0']and type(dispatch['physical_reboots_dispatched'])is int
        and dispatch['physical_reboots_dispatched']==1 and dispatch['force']is False and dispatch['retry_authorized']is False
        and type(dispatch['returncode'])is int and dispatch['returncode']==0 and dispatch['pre_inspection']==receipt['pre_inspection'],
        'PHYSICAL_REBOOT_ONE_NONFORCE_DISPATCH')
    intent=_first_side_reboot_read(dispatch['intent'],sealed=True)
    need(pre['boot']==before and post['boot']==after and dispatch['before']==before,'PHYSICAL_REBOOT_CHILD_BOOT_LINEAGE')
    need(all(v['role']==plan['role']and v['target_name']==plan['name']and v['source_commit']==plan['source_commit']
        and v['scope_authorization']==scope_ref and v['source_qualification']==plan['source_qualification']
        and v['helper_source']==pre['helper_source']and v['configuration']==pre['configuration']for v in(pre,post,intent,dispatch))
        and pre['helper_source']['path']==scope['private_helper_authorized']and pre['collector_source']==post['collector_source']
        and all(v['pre_inspection']==receipt['pre_inspection']and v['command']==dispatch['command']for v in(intent,dispatch)),
        'PHYSICAL_REBOOT_INTENT_AND_INSPECTION_LINEAGE')
    q=_first_side_reboot_read(plan['source_qualification']);helper=_typed_ref(q['private_operators']['physical_reboot_operator'])
    need(q['scope_authorization']==DYNAMIC_TRAINING_SCOPE and q['source_commit']==plan['source_commit']
        and q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
        and q['source_owner_scopes'][DYNAMIC_TRAINING_SCHEMA]==plan['source_owners']
        and pre['helper_source']==helper and helper['path']==scope['private_helper_authorized'],
        'DYNAMIC_PHYSICAL_REBOOT_QUALIFIED_HELPER_SCOPE')
    configuration=_first_side_reboot_read(pre['configuration'])
    need(configuration['schema_version']=='gx1_dynamic_state_transition_physical_reboot_configuration_v1'
        and configuration['physical_reboot_authorized']is True and configuration['scope_authorization']==scope_ref
        and configuration['role']==plan['role']and configuration['target_name']==plan['name']
        and configuration['source_commit']==plan['source_commit']and configuration['source_qualification']==plan['source_qualification']
        and configuration['helper_source']==helper,'DYNAMIC_EXPLICIT_ROOT_PHYSICAL_DISPATCH_CONFIGURATION')

    live=bound_metadata['live_runtime'];runtime=proof['runtime'];power=proof['power_proof']
    need(proof['windows_boot_utc']==after['windows_boot_utc']and set(runtime)==set(live)
        and all(runtime[k]==live[k]for k in runtime if k!='observed_utc')
        and type(live['physical_windows_boot_id'])is int and live['physical_windows_boot_id']==after['physical_windows_boot_id']
        and live['wsl_boot_id']==after['wsl_boot_id']and live['source_commit']==plan['source_commit']
        and runtime['cuda_initialized']is False and runtime['no_model_or_checkpoint_opened']is True
        and power['exact_power_verified_before_NN']is True and type(power['target_power_limit_w'])is int
        and power['target_power_limit_w']==200 and power['gpu_uuid']==live['gpu']['uuid'],'PHYSICAL_REBOOT_CURRENT_RUNTIME_AND_POSTBOOT_POWER')
    prior_refs=[]
    for other in TRAINING_ROLES:
        if other==plan['role']or other not in jobs:continue
        previous_gate=policy[jobs[other]['stage']]
        need(all(type(previous_gate[k])is int and 0<=previous_gate[k]<=1 for k in('claimed_invocations','completed_invocations')),
            'PHYSICAL_REBOOT_PRIOR_CLAIM_COUNTS')
        if previous_gate['claimed_invocations']or previous_gate['completed_invocations']:
            prior_refs.append(_typed_ref(previous_gate['physical_reboot']))
            previous=_first_side_reboot_read(prior_refs[-1],sealed=True);_first_side_reboot_boot(previous['after'])
            need(previous['schema_version']==receipt_schema and previous['status']=='PASS_NEW_PHYSICAL_BOOT_QUALIFIED'
                and previous['role']==other and previous['plan']==previous_gate['plan']==jobs[other]['plan']
                and after['physical_windows_boot_id']>previous['after']['physical_windows_boot_id'],'PHYSICAL_REBOOT_BOOT_NOT_REUSED')
    refs=[receiptref,scope_ref,*prior_refs]+_first_side_reboot_direct_refs(receipt)
    for value in(pre,dispatch,post,proof,intent,scope,configuration):refs.extend(_first_side_reboot_direct_refs(value))
    pair=gate['SOURCE_backup'];manifest=_first_side_reboot_read(pair['manifest']);physical=_first_side_reboot_read(pair['receipt'])
    source_plan=_typed_ref(physical['plan']);authority=_first_side_reboot_read(source_plan)
    backup_operator=_typed_ref(authority['backup_operator'])
    need(authority['schema_version']==scope['backup_authority_schema']
        and authority['execution_plan']==binding and authority['role']==plan['role']
        and authority['name']==authority['run_id']==plan['name']and authority['model_function']==DYNAMIC_MODEL_FUNCTION
        and authority['source_commit']==plan['source_commit']and authority['source_qualification']==plan['source_qualification']
        and authority['scope_authorization']==DYNAMIC_TRAINING_SCOPE and authority['physical_reboot_scope']==scope_ref
        and backup_operator==q['private_operators']['backup_operator']
        and backup_operator['path']==scope['private_backup_operator_authorized'],'DYNAMIC_PHYSICAL_REBOOT_BACKUP_AUTHORITY')
    extra=[source_plan,binding,backup_operator,DYNAMIC_TRAINING_SCOPE]
    need(physical['plan']==manifest['plan']==source_plan and physical['manifest_sha256']==pair['manifest']['sha256']
        and physical['label']==manifest['label']=='SOURCE'and physical['run_id']==manifest['run_id']==plan['name']
        and type(physical['members_verified'])is int and physical['members_verified']==len(manifest['files'])
        and all(physical[k]is True for k in('separate_mac_disk','F_FULLFSYNC','independent_member_readback')),
        'PHYSICAL_REBOOT_SOURCE_BACKUP')
    members={(v['path'],v['sha256'])for v in manifest['files']}
    need(all((v['path'],v['sha256'])in members for v in refs+extra),'PHYSICAL_REBOOT_ALL_DIRECT_SOURCE_DEPENDENCIES')
    return {'receipt':receiptref,'scope_authorization':scope_ref,'plan':binding,'physical_windows_boot_id':after['physical_windows_boot_id'],
        'windows_boot_utc':after['windows_boot_utc'],'wsl_boot_id':after['wsl_boot_id'],'one_job_only':True}


# Explicit compact direction-path DATA/zero-update INITIAL. No optimizer route.
DIRECTION_PATH_MODEL_FUNCTION = 'native_m5_direction_full_day'
DIRECTION_PATH_SCHEMA = 'gx1_native_m5_direction_full_day_v1_plan'
DIRECTION_PATH_SCOPE = {'path':str(EVIDENCE/'M5_DIRECTION_FULL_DAY_SOURCE_20261210_001_SCOPE.json'),
    'sha256':'cc813ca1feb464f2f55069d6eb736cd964346443c76fa56ccd17353d5c405734'}
DIRECTION_PATH_NAMES = {'data':'M5_DIRECTION_FULL_DAY_DATA_20261210_001',
    'initial':'M5_DIRECTION_FULL_DAY_INITIAL_20261210_001'}
DIRECTION_PATH_DATA_INPUTS = {'scope_authorization','task_contract','target_certificate','fit_statistics',
    'target_arrays','native_manifest','normalization','input_binding','recipe_reference',
    'raw_plan','raw_result','raw_tape','state_tape','state_certificate'}
DIRECTION_PATH_INITIAL_INPUTS = TRAINING_CORE_INPUTS | {'direction_path_target_arrays',
    'direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics','native_manifest'}
DIRECTION_PATH_DATA_LIMITS = {'raw_archive_decodes':1,'raw_arrays_decoded':59,
    'target_archive_decodes':1,'target_arrays_decoded':19,
    'state_tape_archive_decodes':1,'state_tape_arrays_decoded':20,'state_tape_builds':0,
    'direction_path_projection_calls':(TRAIN_ROWS+4095)//4096,'target_statistics_fits':1,'prior_fits':1,
    'base_statistics_refits':0,'normalization_fits':0,'target_archive_writes':1,
    'target_archive_readbacks':1,'target_prepublication_validations':1,'target_arrays_readback':22,
    'NPZ_file_SHA_checks':6,'output_payload_SHA_checks':1,'model_constructions':0,'NN_forwards':0,
    'optimizer_constructions':0,'optimizer_updates':0,'backward_calls':0,'model_fits':0,'TEST_rows':0}


def is_direction_path(plan):
    return type(plan) is dict and plan.get('model_function') == DIRECTION_PATH_MODEL_FUNCTION


def direction_path_role_limits(role):
    need(type(role) is str and role in DIRECTION_PATH_NAMES, 'DIRECTION_PATH_DATA_INITIAL_ONLY')
    if role == 'data':return copy.deepcopy(DIRECTION_PATH_DATA_LIMITS)
    value = joint_limits('initial')
    value.update(score_calls=3,direction_path_target_archive_decodes=1,
        direction_path_target_arrays_decoded=22,base_statistics_refits=0,native_projection_calls=3694)
    return value



def direction_path_report_names():
    """Exact immutable score shards; shared axes keep every TF/lead/reference."""
    return {reference:{'per_tf':{tf:'DIRECTION_PATH_METRICS_'+tag+'_'+tf+'.json'
            for tf in ('M5','M15','H1','H4','D1')},
        'raw':'DIRECTION_PATH_METRICS_'+tag+'_RAW.json'}
        for reference,tag in (('model','MODEL'),('own_INITIAL_F32','INITIAL'),('frozen_TRAIN_F64','TRAIN'))}


def direction_path_output_names(role):
    direction_path_role_limits(role)
    if role == 'initial':
        reports=direction_path_report_names()
        return sorted(joint_output_names('initial')+[name for value in reports.values()
            for name in (*value['per_tf'].values(),value['raw'])])
    return sorted(['CLAIM.json','RESULT.json','TERMINAL.json','DIRECTION_PATH_TARGETS.npz',
        'DIRECTION_PATH_TARGET_CERTIFICATE.json','DIRECTION_PATH_TASK_CONTRACT.json',
        'DIRECTION_PATH_FIT_STATISTICS.json','DATA_QUALIFICATION.json'])


def direction_path_execution_profile(role):
    direction_path_role_limits(role)
    return copy.deepcopy(FIRST_SIDE_DATA_EXECUTION) if role == 'data' else training_execution_profile('scientific')


def direction_path_physical_io(plan):
    role = plan.get('role');direction_path_role_limits(role);root = EVIDENCE/DIRECTION_PATH_NAMES[role]
    need(is_direction_path(plan) and plan.get('name') == root.name and plan.get('output_root') == str(root), 'DIRECTION_PATH_IO_IDENTITY')
    if role == 'data':
        counts = {plan['inputs'][k]['path']:3 for k in ('raw_tape','target_arrays','state_tape')}
        counts[str(root/'DIRECTION_PATH_TARGETS.npz')] = 3
        need(len(counts) == 4, 'DIRECTION_PATH_DATA_DISTINCT_PAYLOADS')
    else:
        counts = {plan['inputs']['feature_archive']['path']:4,plan['inputs']['target_arrays']['path']:3,
            plan['inputs']['direction_path_target_arrays']['path']:3,
            str(root/'INITIAL_PREDICTIONS.npz'):3,str(root/'INITIAL.pt'):2}
        need(len(counts) == 5, 'DIRECTION_PATH_INITIAL_DISTINCT_PAYLOADS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def direction_path_launch_facts(path,sha256):
    plan = read_plan(path,sha256);role = plan.get('role')
    need(type(role) is str and role in DIRECTION_PATH_NAMES, 'DIRECTION_PATH_DATA_INITIAL_ONLY')
    name = DIRECTION_PATH_NAMES[role];root = EVIDENCE/name
    need(is_direction_path(plan) and plan.get('schema_version') == DIRECTION_PATH_SCHEMA
        and plan.get('kind') == DIRECTION_PATH_MODEL_FUNCTION and plan.get('name') == name
        and Path(path) == EVIDENCE/(name+'_PLAN.json') and plan.get('stage') == name.lower()
        and plan.get('profile') == DIRECTION_PATH_MODEL_FUNCTION+('_data_cpu_v1' if role == 'data' else '_initial_cuda_v1')
        and plan.get('output_root') == str(root) and type(plan.get('max_invocations')) is int
        and plan['max_invocations'] == 1, 'DIRECTION_PATH_EXACT_PLAN_IDENTITY')
    expected = DIRECTION_PATH_DATA_INPUTS if role == 'data' else DIRECTION_PATH_INITIAL_INPUTS
    need(type(plan.get('inputs')) is dict and set(plan['inputs']) == expected
        and plan['inputs']['scope_authorization'] == DIRECTION_PATH_SCOPE, 'DIRECTION_PATH_EXACT_INPUT_ROLES')
    for value in plan['inputs'].values():
        _typed_ref(value);p = Path(value['path'])
        need('..' not in p.parts and p.resolve() == p and p.is_file() and not p.is_symlink(), 'DIRECTION_PATH_CANONICAL_INPUT_PATH')
    binary = {k for k,v in plan['inputs'].items() if Path(v['path']).suffix != '.json'}
    need(binary == ({'raw_tape','target_arrays','state_tape'} if role == 'data' else
        {'feature_archive','target_arrays','direction_path_target_arrays'})
        and all(Path(plan['inputs'][k]['path']).suffix == '.npz' for k in binary), 'DIRECTION_PATH_NO_WEIGHTS_OR_UNBOUND_PAYLOAD')
    scope = _first_side_reboot_read(DIRECTION_PATH_SCOPE)
    need(scope['schema'] == DIRECTION_PATH_SCHEMA and scope['model_function'] == DIRECTION_PATH_MODEL_FUNCTION
        and scope['roles'] == ['data','initial'] and scope['names'] == DIRECTION_PATH_NAMES
        and scope['source_preparation_authorized'] is True and scope['source_only_not_job_admission'] is True
        and scope['prior_INITIAL003_is_not_current_baseline'] is True and scope['raw_scalar_outputs'] == 6386
        and scope['TRAIN_rows'] == TRAIN_ROWS and all(scope[k] is False for k in
            ('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized')),
        'DIRECTION_PATH_SOURCE_ONLY_SCOPE')
    need(all(plan['inputs'][k] == value for k,value in scope['base_data'].items()
        if k != 'scope_authorization' and k in plan['inputs'])
        and plan['inputs']['recipe_reference'] == scope['base_recipe_reference'], 'DIRECTION_PATH_EXACT_QUALIFIED_BASE_REFS')
    if role == 'data':
        need(plan['inputs']['state_tape'] == scope['qualified_full_state_tape']
            and plan['inputs']['state_certificate'] == scope['qualified_full_state_certificate'], 'DIRECTION_PATH_PINNED_STATE_SOURCE')
    else:
        data = EVIDENCE/DIRECTION_PATH_NAMES['data']
        paths = {'data_result':data/'RESULT.json','data_terminal':data/'TERMINAL.json',
            'data_qualification':data/'DATA_QUALIFICATION.json','direction_path_target_arrays':data/'DIRECTION_PATH_TARGETS.npz',
            'direction_path_target_certificate':data/'DIRECTION_PATH_TARGET_CERTIFICATE.json',
            'direction_path_task_contract':data/'DIRECTION_PATH_TASK_CONTRACT.json',
            'direction_path_fit_statistics':data/'DIRECTION_PATH_FIT_STATISTICS.json'}
        need(all(plan['inputs'][k]['path'] == str(value) for k,value in paths.items()), 'DIRECTION_PATH_OWN_DATA_PATHS')
        recipe = _first_side_reboot_read(scope['base_recipe_reference'])
        need(all(plan['inputs'][k] == recipe['inputs'][k] for k in ('feature_archive','feature_snapshot')), 'DIRECTION_PATH_EXACT_FEATURE_CACHE')
    owners = plan.get('source_owners')
    required = {WORKER,'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py',
        'gx1/contracts/market_state_native_m5_targets_v1.py','gx1/contracts/native_m5_low_adverse_targets_v1.py',
        'gx1/models/native_m5_low_adverse_mean_v1.py','gx1/contracts/market_state_ta_integrated_objective_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py','gx1/contracts/native_m5_direction_io_firewall_v1.py','scripts/gx1_capped_run.sh'}
    need(type(owners) is dict and required <= set(owners) and type(plan.get('source_owner_count')) is int
        and plan['source_owner_count'] == len(owners) == 315
        and all(type(v) is str and re.fullmatch('[0-9a-f]{64}',v) for v in owners.values())
        and all(not Path(k).is_absolute() and '..' not in Path(k).parts for k in owners), 'DIRECTION_PATH_SOURCE315')
    operator,q = _typed_ref(plan.get('operator')),_typed_ref(plan.get('source_qualification'))
    need(operator == {'path':str(REPO/WORKER),'sha256':owners[WORKER]}
        and Path(q['path']).parent == EVIDENCE and Path(q['path']).suffix == '.json', 'DIRECTION_PATH_OPERATOR_SOURCE_Q')
    profile = direction_path_execution_profile(role)
    need(plan.get('execution') == profile and all(type(plan['execution'][k]) is int for k,v in profile.items() if type(v) is int)
        and type(plan['execution'].get('cpu_affinity')) is list and all(type(v) is int for v in plan['execution']['cpu_affinity'])
        and plan.get('limits') == direction_path_role_limits(role) and all(type(v) is int for v in plan['limits'].values())
        and plan.get('output_names') == direction_path_output_names(role) and plan.get('physical_io') == direction_path_physical_io(plan)
        and type(plan['physical_io']['total_payload_opens']) is int and all(type(v) is int for v in plan['physical_io']['per_path_open_counts'].values())
        and plan.get('recipe') == scope['recipe'] == RECIPE and plan.get('architecture') == scope['architecture'], 'DIRECTION_PATH_RECIPE_COUNTS_RESOURCES_IO')
    need(type(plan.get('metadata')) is dict, 'DIRECTION_PATH_METADATA')
    joint_batch_support(plan['metadata'].get('batch_support'))
    if role == 'initial':
        spec = plan['metadata'].get('model_contract')
        need(type(spec) is dict and spec.get('model_function') == DIRECTION_PATH_MODEL_FUNCTION
            and spec.get('raw_scalar_outputs') == 6386 and type(spec.get('contract_sha256')) is str
            and re.fullmatch('[0-9a-f]{64}',spec['contract_sha256'])
            and type(plan['metadata'].get('runtime')) is dict, 'DIRECTION_PATH_OWN_FACTORY_RUNTIME')
    need(all(plan.get(k) is False for k in ('training_authorized','scientific_fit_authorized',
        'bounded_optimizer_updates_authorized','TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed',
        'Entry_Exit_broker_orders_spending_promotion_authority')) and 'training_order_identity' not in plan,
        'DIRECTION_PATH_NO_TRAINING_OR_OTHER_AUTHORITY')
    need(root.resolve() == root and not root.exists() and not root.is_symlink(), 'DIRECTION_PATH_FRESH_OUTPUT_ROOT')
    return {'role':role,'name':name,'output_root':str(root),'execution':profile}


def direction_path_environment_binding(path,sha256,role,execution):
    need(execution == direction_path_execution_profile(role), 'DIRECTION_PATH_ENVIRONMENT_PROFILE')
    if role == 'data':
        return {PREFIX:'true',PREFIX+'_ROLE':'data',PREFIX+'_PLAN_JSON':str(path),PREFIX+'_PLAN_SHA256':sha256,
            'GX1_CAPPED_CLASS':'audit','GX1_TRAINER_EXECUTION_MODE':'canonical',
            'GX1_TRAINER_MAX_WALL_SECONDS':'600','GX1_TRAINER_MODEL_MAX_WALL_SECONDS':'570'}
    expected = environment_binding(path,sha256,'initial',execution_profile())
    expected.update(GX1_TRAINER_MAX_WALL_SECONDS='9000',GX1_TRAINER_MODEL_MAX_WALL_SECONDS='8970')
    return expected


def require_direction_path_execution(path,sha256,role,*,bound_metadata,environ=None,
        argv=None,executable=None,cwd=None,trainer_check=None,power_check=None):
    plan = read_plan(path,sha256);facts = direction_path_launch_facts(path,sha256)
    args = sys.argv if argv is None else argv;preflight = args[-1:] == ['--preflight']
    expected_args = ['--plan-json',str(path),'--plan-sha256',sha256]+(['--preflight'] if preflight else [])
    need(type(role) is str and role == plan['role'] and Path(Path.cwd() if cwd is None else cwd) == REPO
        and Path(sys.executable if executable is None else executable).absolute() == REPO/'.venv/bin/python'
        and len(args) == len(expected_args)+1 and Path(args[0]) == REPO/WORKER
        and Path(args[0]).resolve() == REPO/WORKER and args[1:] == expected_args, 'DIRECTION_PATH_EXACT_CLI')
    b = bound_metadata
    need(type(b) is dict and b.get('plan') == {'path':str(path),'sha256':sha256} and b.get('plan_value') == plan
        and b.get('preflight') is preflight and b.get('output_root') == facts['output_root'] and type(b.get('policy')) is dict
        and type(b.get('documents')) is dict and type(b.get('payload_guard')) is dict
        and b['payload_guard'].get('physical_payload_opens') == {}, 'DIRECTION_PATH_ZERO_PAYLOAD_INSPECTED_METADATA')
    env = os.environ if environ is None else environ;expected = direction_path_environment_binding(path,sha256,role,facts['execution'])
    need(all(env.get(k) == v for k,v in expected.items()) and all(not k.startswith(PREFIX) or k in expected for k in env)
        and all(v in ('false','') for k,v in env.items() if k.startswith('GX1_NATIVE_') and not k.startswith(PREFIX)), 'DIRECTION_PATH_EXACT_PROTECTED_ENVIRONMENT')
    if role == 'data':
        proof = guards.require_capped_cpu_audit_execution();require_first_side_data_kernel(proof);guards.require_capped_lock_ancestry()
        return {'role':role,'preflight':preflight,'execution':proof,'training_authority_granted':False,
            'bounded_update_authority_granted':False,'scientific_fit_authority_granted':False}
    live,recorded = b.get('live_runtime'),plan['metadata']['runtime']
    need(type(live) is dict and set(live) == set(recorded) and all(live[k] == recorded[k] for k in recorded if k != 'observed_utc'), 'DIRECTION_PATH_EXACT_LIVE_RUNTIME')
    proof = (trainer_check or guards.require_guarded_cuda_trainer_execution)()
    power = (power_check or guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
    need(type(power) is dict and power.get('exact_power_verified_before_NN') is True
        and type(power.get('target_power_limit_w')) is int and power['target_power_limit_w'] == 200, 'DIRECTION_PATH_SIGNED_NVML_200W_BEFORE_NN')
    return {**proof,'role':role,'plan':b['plan'],'preflight':preflight,'execution':facts['execution'],'power_proof':power,
        'initial_baseline_authority_granted':not preflight,'training_authority_granted':False,
        'bounded_update_authority_granted':False,'scientific_fit_authority_granted':False}


_pre_direction_path_launch_facts = launch_facts
_pre_direction_path_physical_io = physical_io
_pre_direction_path_require_execution = require_execution


def launch_facts(path,sha256):
    plan = read_plan(path,sha256)
    return direction_path_launch_facts(path,sha256) if is_direction_path(plan) else _pre_direction_path_launch_facts(path,sha256)


def physical_io(plan):
    return direction_path_physical_io(plan) if is_direction_path(plan) else _pre_direction_path_physical_io(plan)


def require_execution(path,sha256,role,*,bound_metadata,**kwargs):
    plan = read_plan(path,sha256)
    if is_direction_path(plan):return require_direction_path_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    return _pre_direction_path_require_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)


# Explicit full-day6386 WARM/COLD and one chronological TRAIN pass.
DIRECTION_PATH_TRAINING_SCHEMA='gx1_native_m5_direction_full_day_training_v1_plan'
# Historical immutable pointers deliberately stay fail-closed until genuine new
# DATA/model evidence can bind fresh TRAIN and physical-reboot source scopes.
DIRECTION_PATH_TRAINING_SCOPE={'path':str(EVIDENCE/'M5_DIRECTION_PATH_TRAINING_SOURCE_20261209_001_SCOPE.json'),
    'sha256':'1c3b25fb5b6e310af7b7e3fcc039a9faadd374a9e704067ad7ae225856508606'}
DIRECTION_PATH_TRAINING_NAMES={r:'M5_DIRECTION_FULL_DAY_'+label+'_20261210_001'for r,label in
    (('warm','WARM'),('cold','COLD'),('scientific','SCI'))}
DIRECTION_PATH_TRAINING_CORE_INPUTS=DIRECTION_PATH_INITIAL_INPUTS|{'data_scope_authorization','initial_plan',
    'initial_result','initial_terminal','initial_prediction'}
DIRECTION_PATH_TRAINING_COLD_INPUTS={'warm_plan','warm_result','warm_terminal','warm_checkpoint'}
DIRECTION_PATH_TRAINING_SCI_INPUTS={'warm_plan','warm_result','warm_terminal','cold_plan','cold_result','cold_terminal'}


def is_direction_path_training(plan):
    return is_direction_path(plan)and plan.get('schema_version')==DIRECTION_PATH_TRAINING_SCHEMA and plan.get('role')in DIRECTION_PATH_TRAINING_NAMES


def direction_path_training_limits(role,support):
    need(type(role)is str and role in DIRECTION_PATH_TRAINING_NAMES,'DIRECTION_PATH_TRAINING_EXACT_ROLES')
    flags=joint_batch_support(support)['any_known_by_batch']
    need(all(flags),'DIRECTION_PATH_TRAINING_GENUINE_BASE_ALL_BATCHES_SUPPORTED')
    value=training_role_limits(role,RECIPE,flags)
    value.update(target_arrays_decoded=19,direction_path_target_archive_decodes=1,direction_path_target_arrays_decoded=22,
        initial_prediction_archive_decodes=1,initial_prediction_arrays_decoded=13,base_statistics_refits=0,
        native_projection_calls=3694 if role=='scientific'else 0)
    # Primitive proper-scorer entrypoints: three oldjoint plus one path call.
    if role=='scientific':value['score_calls']=4
    return value


def direction_path_training_output_names(role):
    need(role in DIRECTION_PATH_TRAINING_NAMES,'DIRECTION_PATH_TRAINING_OUTPUT_ROLES')
    names=training_output_names(role,RECIPE)
    if role=='scientific':
        names += [name for value in direction_path_report_names().values()
            for name in (*value['per_tf'].values(),value['raw'])]
    return sorted(names)


def direction_path_training_physical_io(plan):
    role=plan.get('role');name=DIRECTION_PATH_TRAINING_NAMES.get(role)
    need(is_direction_path_training(plan)and plan.get('name')==name and plan.get('output_root')==str(EVIDENCE/name),
        'DIRECTION_PATH_TRAINING_IO_IDENTITY')
    counts={plan['inputs'][key]['path']:opens for key,opens in(('feature_archive',4),('target_arrays',3),
        ('direction_path_target_arrays',3),('initial_prediction',3))}
    if role=='cold':counts[plan['inputs']['warm_checkpoint']['path']]=4
    for label in training_checkpoint_names(role,RECIPE):counts[str(EVIDENCE/name/(label+'.pt'))]=2
    if role=='scientific':counts[str(EVIDENCE/name/'TRAIN_FINAL.npz')]=3
    need(len(counts)==4+int(role=='cold')+len(training_checkpoint_names(role,RECIPE))+int(role=='scientific'),
        'DIRECTION_PATH_TRAINING_DISTINCT_INPUT_OUTPUT_PAYLOADS')
    return {'per_path_open_counts':counts,'total_payload_opens':sum(counts.values())}


def direction_path_training_launch_facts(path,sha256):
    plan=read_plan(path,sha256);role=plan.get('role');name=DIRECTION_PATH_TRAINING_NAMES.get(role)
    need(name is not None and is_direction_path_training(plan)and plan.get('kind')==DIRECTION_PATH_MODEL_FUNCTION
        and plan.get('name')==name and Path(path)==EVIDENCE/(name+'_PLAN.json')and plan.get('stage')==name.lower()
        and plan.get('profile')==DIRECTION_PATH_MODEL_FUNCTION+'_training_cuda_v1'and plan.get('output_root')==str(EVIDENCE/name)
        and type(plan.get('max_invocations'))is int and plan['max_invocations']==1,'DIRECTION_PATH_TRAINING_PLAN_IDENTITY')
    expected=DIRECTION_PATH_TRAINING_CORE_INPUTS|(DIRECTION_PATH_TRAINING_COLD_INPUTS if role=='cold'else DIRECTION_PATH_TRAINING_SCI_INPUTS if role=='scientific'else set())
    need(type(plan.get('inputs'))is dict and set(plan['inputs'])==expected
        and plan['inputs']['scope_authorization']==DIRECTION_PATH_TRAINING_SCOPE
        and plan['inputs']['data_scope_authorization']==DIRECTION_PATH_SCOPE,'DIRECTION_PATH_TRAINING_EXACT_SOURCE_DATA_INPUTS')
    for ref in plan['inputs'].values():
        _typed_ref(ref);p=Path(ref['path'])
        need('..'not in p.parts and p.is_file()and not p.is_symlink()and p.resolve()==p,'DIRECTION_PATH_TRAINING_CANONICAL_INPUT_PATH')
    binary={key for key,ref in plan['inputs'].items()if Path(ref['path']).suffix!='.json'}
    need(binary=={'feature_archive','target_arrays','direction_path_target_arrays','initial_prediction'}|({'warm_checkpoint'}if role=='cold'else set())
        and all(Path(plan['inputs'][key]['path']).suffix==('.pt'if key=='warm_checkpoint'else'.npz')for key in binary),
        'DIRECTION_PATH_TRAINING_NO_INITIAL_OR_SCI_WEIGHT_INPUTS')
    initial=EVIDENCE/DIRECTION_PATH_NAMES['initial'];warm=EVIDENCE/DIRECTION_PATH_TRAINING_NAMES['warm'];cold=EVIDENCE/DIRECTION_PATH_TRAINING_NAMES['cold']
    paths={'initial_plan':EVIDENCE/(initial.name+'_PLAN.json'),'initial_result':initial/'RESULT.json',
        'initial_terminal':initial/'TERMINAL.json','initial_prediction':initial/'INITIAL_PREDICTIONS.npz'}
    if role in('cold','scientific'):
        paths.update(warm_plan=EVIDENCE/(warm.name+'_PLAN.json'),warm_result=warm/'RESULT.json',warm_terminal=warm/'TERMINAL.json')
    if role=='cold':paths['warm_checkpoint']=warm/'CURSOR001.pt'
    if role=='scientific':paths.update(cold_plan=EVIDENCE/(cold.name+'_PLAN.json'),cold_result=cold/'RESULT.json',cold_terminal=cold/'TERMINAL.json')
    data=EVIDENCE/DIRECTION_PATH_NAMES['data']
    paths.update(data_result=data/'RESULT.json',data_terminal=data/'TERMINAL.json',data_qualification=data/'DATA_QUALIFICATION.json',
        direction_path_target_arrays=data/'DIRECTION_PATH_TARGETS.npz',direction_path_target_certificate=data/'DIRECTION_PATH_TARGET_CERTIFICATE.json',
        direction_path_task_contract=data/'DIRECTION_PATH_TASK_CONTRACT.json',direction_path_fit_statistics=data/'DIRECTION_PATH_FIT_STATISTICS.json')
    need(all(plan['inputs'][key]['path']==str(value)for key,value in paths.items()),'DIRECTION_PATH_TRAINING_OWN_INITIAL_DATA_WARM_COLD_PATHS')
    scope=_first_side_reboot_read(DIRECTION_PATH_TRAINING_SCOPE);parent=_first_side_reboot_read(DIRECTION_PATH_SCOPE)
    need(scope['schema']==DIRECTION_PATH_TRAINING_SCHEMA and scope['model_function']==DIRECTION_PATH_MODEL_FUNCTION
        and scope['roles']==['warm','cold','scientific']and scope['names']==DIRECTION_PATH_TRAINING_NAMES
        and scope['data_scope_authorization']==DIRECTION_PATH_SCOPE and scope['source_preparation_authorized']is True
        and all(scope[key]is False for key in('execution_authorized','genuine_payload_reads_authorized','genuine_native_model_or_optimizer_work_authorized',
            'training_authorized','TEST_authorized'))and scope['own_INITIAL']=={'name':DIRECTION_PATH_NAMES['initial'],'role':'initial',
                'actual_references_required_at_plan_admission':True}
        and plan['inputs']['data_result']==scope['data']['result']and plan['inputs']['data_terminal']==scope['data']['terminal']
        and scope['base_global_TRAIN_M']==11931025 and type(scope.get('global_TRAIN_M'))is int
        and scope['global_TRAIN_M']>0 and scope['raw_scalar_outputs']==6386,
        'DIRECTION_PATH_TRAINING_SOURCE_ONLY_SCOPE')
    need(all(plan['inputs'][k]==value for k,value in parent['base_data'].items()if k!='scope_authorization'and k in plan['inputs'])
        and plan['inputs']['recipe_reference']==parent['base_recipe_reference'],'DIRECTION_PATH_TRAINING_EXACT_BASE_REFS')
    recipe=_first_side_reboot_read(parent['base_recipe_reference'])
    need(all(plan['inputs'][k]==recipe['inputs'][k]for k in('feature_archive','feature_snapshot')),'DIRECTION_PATH_TRAINING_EXACT_FEATURE_CACHE')
    data_result=_first_side_reboot_read(scope['data']['result'])
    need(all(plan['inputs'][k]==data_result['outputs'][k]for k in('data_qualification','direction_path_target_arrays',
        'direction_path_target_certificate','direction_path_task_contract','direction_path_fit_statistics')),
        'DIRECTION_PATH_TRAINING_ACTUAL_DATA_OUTPUT_REFS')
    owners=plan.get('source_owners')
    required={WORKER,'gx1/contracts/native_m5_first_hit_opportunity_execution_v1.py',
        'gx1/contracts/market_state_native_m5_targets_v1.py','gx1/contracts/native_m5_low_adverse_targets_v1.py',
        'gx1/contracts/market_state_ta_integrated_objective_v1.py','gx1/models/native_m5_low_adverse_mean_v1.py',
        'gx1/audit/native_ta_feature_evidence_v1.py','gx1/audit/native_future_state_training_v1.py',
        'gx1/audit/qualify_native_m5_full_gc_direction_v1.py','gx1/contracts/native_m5_direction_io_firewall_v1.py',
        'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh'}
    need(type(owners)is dict and required<=set(owners)and type(plan.get('source_owner_count'))is int
        and plan['source_owner_count']==len(owners)==315
        and all(type(value)is str and re.fullmatch('[0-9a-f]{64}',value)for value in owners.values())
        and all(type(digest)is str and owners.get(key)==digest for key,digest in scope['immutable_math_owners'].items()),
        'DIRECTION_PATH_TRAINING_QUALIFIED_OWNER_CLOSURE')
    for key in owners:need(not Path(key).is_absolute()and '..'not in Path(key).parts,'DIRECTION_PATH_TRAINING_OWNER_PATH')
    operator=_typed_ref(plan.get('operator'));q=_typed_ref(plan.get('source_qualification'))
    need(operator=={'path':str(REPO/WORKER),'sha256':owners[WORKER]}and Path(q['path']).parent==EVIDENCE
        and Path(q['path']).suffix=='.json','DIRECTION_PATH_TRAINING_SOURCE_Q_OPERATOR')
    support=plan.get('metadata',{}).get('batch_support');spec=plan.get('metadata',{}).get('model_contract',{});profile=training_execution_profile(role)
    need(plan.get('recipe')==scope['recipe']==RECIPE and plan.get('architecture')==scope['architecture']
        and spec.get('contract_sha256')==scope['model_contract_sha256']and spec.get('model_function')==DIRECTION_PATH_MODEL_FUNCTION
        and spec.get('raw_scalar_outputs')==6386 and spec.get('direction_path_fit_statistics',{}).get('global_TRAIN_M')==scope['global_TRAIN_M']
        and spec['direction_path_fit_statistics'].get('base_global_TRAIN_M')==scope['base_global_TRAIN_M']
        and plan.get('execution')==profile and all(type(plan['execution'][key])is int for key,value in profile.items()if type(value)is int)
        and type(plan['execution']['cpu_affinity'])is list and all(type(v)is int for v in plan['execution']['cpu_affinity'])
        and plan.get('limits')==direction_path_training_limits(role,support)and all(type(v)is int for v in plan['limits'].values())
        and plan.get('output_names')==direction_path_training_output_names(role)and plan.get('physical_io')==direction_path_training_physical_io(plan)
        and type(plan['physical_io']['total_payload_opens'])is int and all(type(v)is int for v in plan['physical_io']['per_path_open_counts'].values())
        and type(plan['metadata'].get('runtime'))is dict,'DIRECTION_PATH_TRAINING_FIXED_RECIPE_COUNTS_IO')
    need(plan.get('training_authorized')is True and plan.get('bounded_optimizer_updates_authorized')is(role in('warm','cold'))
        and plan.get('scientific_fit_authorized')is(role=='scientific')
        and all(plan.get(key)is False for key in('TEST_authorized','run_authority','M1_used','GC_used','TEST_read_allowed',
            'Entry_Exit_broker_orders_spending_promotion_authority'))and 'training_order_identity'not in plan,
        'DIRECTION_PATH_TRAINING_EXACT_ROLE_ONLY_AUTHORITY')
    root=Path(plan['output_root']);need(root.resolve()==root and not root.exists()and not root.is_symlink(),'DIRECTION_PATH_TRAINING_FRESH_ROOT')
    return {'role':role,'name':name,'output_root':str(root),'execution':profile}


_pre_direction_path_training_is_training=is_training
_pre_direction_path_training_training_facts=training_launch_facts
_pre_direction_path_training_training_IO=training_physical_io
_pre_direction_path_training_training_require=require_training_execution
_pre_direction_path_training_launch_facts=launch_facts
_pre_direction_path_training_physical_io=physical_io
_pre_direction_path_training_require_execution=require_execution


def is_training(plan):
    return is_direction_path_training(plan)or _pre_direction_path_training_is_training(plan)


def training_launch_facts(path,sha256):
    return direction_path_training_launch_facts(path,sha256)if is_direction_path_training(read_plan(path,sha256))else _pre_direction_path_training_training_facts(path,sha256)


def training_physical_io(plan):
    return direction_path_training_physical_io(plan)if is_direction_path_training(plan)else _pre_direction_path_training_training_IO(plan)


def require_direction_path_training_execution(path,sha256,role,*,bound_metadata,**kwargs):
    plan=read_plan(path,sha256)
    need(is_direction_path_training(plan),'DIRECTION_PATH_TRAINING_EXPLICIT_DISPATCH')
    need(type(bound_metadata)is dict and type(bound_metadata.get('payload_guard'))is dict
        and bound_metadata['payload_guard'].get('physical_payload_opens')=={}
        and bound_metadata['payload_guard'].get('denied_attempts',0)==0,'DIRECTION_PATH_TRAINING_ZERO_PRECLAIM_PAYLOAD')
    args=sys.argv if kwargs.get('argv')is None else kwargs['argv'];preflight=args[-1:]==['--preflight']
    reboot={}if preflight else{'physical_reboot':require_direction_path_physical_reboot(plan,{'path':str(path),'sha256':sha256},bound_metadata)}
    proof=_pre_direction_path_training_training_require(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    return {**proof,**reboot}


def require_training_execution(path,sha256,role,*,bound_metadata,**kwargs):
    if is_direction_path_training(read_plan(path,sha256)):
        return require_direction_path_training_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    return _pre_direction_path_training_training_require(path,sha256,role,bound_metadata=bound_metadata,**kwargs)


def launch_facts(path,sha256):
    return direction_path_training_launch_facts(path,sha256)if is_direction_path_training(read_plan(path,sha256))else _pre_direction_path_training_launch_facts(path,sha256)


def physical_io(plan):
    return direction_path_training_physical_io(plan)if is_direction_path_training(plan)else _pre_direction_path_training_physical_io(plan)


def require_execution(path,sha256,role,*,bound_metadata,**kwargs):
    if is_direction_path_training(read_plan(path,sha256)):
        return require_direction_path_training_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    return _pre_direction_path_training_require_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)


DIRECTION_PATH_PHYSICAL_REBOOT_SCOPE={'path':str(EVIDENCE/'M5_DIRECTION_PATH_PHYSICAL_REBOOT_SOURCE_SCOPE_20261210_001.json'),
    'sha256':'f8fe05aeffe03470da477f29d3b0012c40f260ab299b1f1fbda7151b34aed2e3'}
DIRECTION_PATH_REBOOT_SCHEMA='gx1_direction_path_physical_reboot_receipt_v1'


def require_direction_path_physical_reboot(plan,binding,bound_metadata):
    """Read existing policy/immutable proof only; no reboot or telemetry side effects."""
    need(type(bound_metadata)is dict and type(bound_metadata.get('policy'))is dict
        and set(bound_metadata['policy'])=={'path','sha256'},'FIRST_SIDE_PHYSICAL_REBOOT_QUALIFICATION_UNAVAILABLE')
    policyref=bound_metadata['policy'];need(policyref['path']==str(REPO/'NEXT_RUN_POLICY.json'),'PHYSICAL_REBOOT_CURRENT_POLICY')
    policy=_first_side_reboot_read(policyref);gate=policy[plan['stage']]
    jobs=policy['current_work']['direction_low_adverse_work']['direction_path_work']['training_campaign']['jobs']
    scope_ref=DIRECTION_PATH_PHYSICAL_REBOOT_SCOPE;receipt_schema=DIRECTION_PATH_REBOOT_SCHEMA
    need(is_direction_path_training(plan)and plan['role']in TRAINING_ROLES and gate['plan']==binding
        and jobs[plan['role']]['plan']==binding and jobs[plan['role']]['stage']==plan['stage']
        and gate.get('physical_reboot_scope')==scope_ref and type(gate.get('physical_reboot'))is dict,
        'DIRECTION_PATH_PHYSICAL_REBOOT_QUALIFICATION_UNAVAILABLE')
    need(gate['status']=='ADMITTED_ONE_USE'and gate['execution_authorized']is True
        and all(type(gate[k])is int and gate[k]==v for k,v in{'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':1}.items()),
        'PHYSICAL_REBOOT_EXACT_ONE_USE_GATE')
    scope=_first_side_reboot_read(scope_ref);training_scope=_first_side_reboot_read(DIRECTION_PATH_TRAINING_SCOPE)
    need(scope['schema_version']=='gx1_direction_path_physical_reboot_source_scope_v1'
        and scope['source_preparation_authorized']is True and scope['physical_reboot_already_user_authorized']is False
        and all(scope[k]is False for k in('actual_reboot_or_training_authority_granted_by_this_scope',
            'execution_authorized','training_authorized','TEST_authorized'))
        and scope['training_scope']==DIRECTION_PATH_TRAINING_SCOPE and scope['data_scope']==DIRECTION_PATH_SCOPE
        and scope['model_function']==DIRECTION_PATH_MODEL_FUNCTION and scope['roles']==['initial','warm','cold','scientific']
        and scope['names']=={'initial':DIRECTION_PATH_NAMES['initial'],**DIRECTION_PATH_TRAINING_NAMES}
        and scope['receipt_schema']==DIRECTION_PATH_REBOOT_SCHEMA
        and all(type(v)is str and plan['source_owners'].get(k)==v for k,v in training_scope['immutable_math_owners'].items()),
        'DIRECTION_PATH_PHYSICAL_REBOOT_SOURCE_ONLY_SCOPE_UNCHANGED_NUMERICS')
    receiptref=_typed_ref(gate['physical_reboot']);receipt=_first_side_reboot_read(receiptref,sealed=True)
    need(receipt['schema_version']==receipt_schema and receipt['status']=='PASS_NEW_PHYSICAL_BOOT_QUALIFIED'
        and receipt['role']==plan['role']and receipt['plan']==binding and receipt['source_commit']==plan['source_commit']
        and receipt['source_qualification']==plan['source_qualification']and receipt['scope_authorization']==scope_ref
        and receipt['training_authority']is False,'PHYSICAL_REBOOT_EXACT_PLAN_SOURCE_ROLE')
    before,after=receipt['before'],receipt['after'];before_time=_first_side_reboot_boot(before);after_time=_first_side_reboot_boot(after)
    need(after['physical_windows_boot_id']>before['physical_windows_boot_id']and after_time>before_time
        and after['wsl_boot_id']!=before['wsl_boot_id'],'PHYSICAL_REBOOT_NEW_WINDOWS_AND_WSL_BOOT')
    pre,dispatch,post,proof=(_first_side_reboot_read(receipt[k],sealed=k!='postboot_proof')for k in('pre_inspection','dispatch','post_inspection','postboot_proof'))
    need(all(v['readiness_clearance']is True and type(v['unknowns'])is list and not v['unknowns']
        and v['initial_maintenance_pending_exception']is False for v in(pre,post)),
        'PHYSICAL_REBOOT_WHOLE_HOST_CLEARANCE')
    need(dispatch['command']==['shutdown.exe','/r','/t','0']and type(dispatch['physical_reboots_dispatched'])is int
        and dispatch['physical_reboots_dispatched']==1 and dispatch['force']is False and dispatch['retry_authorized']is False
        and type(dispatch['returncode'])is int and dispatch['returncode']==0 and dispatch['pre_inspection']==receipt['pre_inspection'],
        'PHYSICAL_REBOOT_ONE_NONFORCE_DISPATCH')
    intent=_first_side_reboot_read(dispatch['intent'],sealed=True)
    need(pre['boot']==before and post['boot']==after and dispatch['before']==before,'PHYSICAL_REBOOT_CHILD_BOOT_LINEAGE')
    need(all(v['role']==plan['role']and v['target_name']==plan['name']and v['source_commit']==plan['source_commit']
        and v['scope_authorization']==scope_ref and v['source_qualification']==plan['source_qualification']
        and v['helper_source']==pre['helper_source']and v['configuration']==pre['configuration']for v in(pre,post,intent,dispatch))
        and pre['helper_source']['path']==scope['private_helper_authorized']and pre['collector_source']==post['collector_source']
        and all(v['pre_inspection']==receipt['pre_inspection']and v['command']==dispatch['command']for v in(intent,dispatch)),
        'PHYSICAL_REBOOT_INTENT_AND_INSPECTION_LINEAGE')
    q=_first_side_reboot_read(plan['source_qualification']);helper=_typed_ref(q['private_operators']['physical_reboot_operator'])
    need(q['scope_authorization']==DIRECTION_PATH_TRAINING_SCOPE and q['source_commit']==plan['source_commit']
        and q['status']=='PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS'
        and q['source_owner_scopes'][DIRECTION_PATH_TRAINING_SCHEMA]==plan['source_owners']
        and pre['helper_source']==helper and helper['path']==scope['private_helper_authorized'],
        'DIRECTION_PATH_PHYSICAL_REBOOT_QUALIFIED_HELPER_SCOPE')
    configuration=_first_side_reboot_read(pre['configuration'])
    need(configuration['schema_version']=='gx1_direction_path_physical_reboot_configuration_v1'
        and configuration['physical_reboot_authorized']is True and configuration['scope_authorization']==scope_ref
        and configuration['role']==plan['role']and configuration['target_name']==plan['name']
        and configuration['source_commit']==plan['source_commit']and configuration['source_qualification']==plan['source_qualification']
        and configuration['helper_source']==helper,'DYNAMIC_EXPLICIT_ROOT_PHYSICAL_DISPATCH_CONFIGURATION')

    live=bound_metadata['live_runtime'];runtime=proof['runtime'];power=proof['power_proof']
    need(proof['windows_boot_utc']==after['windows_boot_utc']and set(runtime)==set(live)
        and all(runtime[k]==live[k]for k in runtime if k!='observed_utc')
        and type(live['physical_windows_boot_id'])is int and live['physical_windows_boot_id']==after['physical_windows_boot_id']
        and live['wsl_boot_id']==after['wsl_boot_id']and live['source_commit']==plan['source_commit']
        and runtime['cuda_initialized']is False and runtime['no_model_or_checkpoint_opened']is True
        and power['exact_power_verified_before_NN']is True and type(power['target_power_limit_w'])is int
        and power['target_power_limit_w']==200 and power['gpu_uuid']==live['gpu']['uuid'],'PHYSICAL_REBOOT_CURRENT_RUNTIME_AND_POSTBOOT_POWER')
    prior_refs=[]
    for other in TRAINING_ROLES:
        if other==plan['role']or other not in jobs:continue
        previous_gate=policy[jobs[other]['stage']]
        need(all(type(previous_gate[k])is int and 0<=previous_gate[k]<=1 for k in('claimed_invocations','completed_invocations')),
            'PHYSICAL_REBOOT_PRIOR_CLAIM_COUNTS')
        if previous_gate['claimed_invocations']or previous_gate['completed_invocations']:
            prior_refs.append(_typed_ref(previous_gate['physical_reboot']))
            previous=_first_side_reboot_read(prior_refs[-1],sealed=True);_first_side_reboot_boot(previous['after'])
            need(previous['schema_version']==receipt_schema and previous['status']=='PASS_NEW_PHYSICAL_BOOT_QUALIFIED'
                and previous['role']==other and previous['plan']==previous_gate['plan']==jobs[other]['plan']
                and after['physical_windows_boot_id']>previous['after']['physical_windows_boot_id'],'PHYSICAL_REBOOT_BOOT_NOT_REUSED')
    refs=[receiptref,scope_ref,*prior_refs]+_first_side_reboot_direct_refs(receipt)
    for value in(pre,dispatch,post,proof,intent,scope,configuration):refs.extend(_first_side_reboot_direct_refs(value))
    pair=gate['SOURCE_backup'];manifest=_first_side_reboot_read(pair['manifest']);physical=_first_side_reboot_read(pair['receipt'])
    source_plan=_typed_ref(physical['plan']);authority=_first_side_reboot_read(source_plan)
    backup_operator=_typed_ref(authority['backup_operator'])
    need(authority['schema_version']==scope['backup_authority_schema']
        and authority['execution_plan']==binding and authority['role']==plan['role']
        and authority['name']==authority['run_id']==plan['name']and authority['model_function']==DIRECTION_PATH_MODEL_FUNCTION
        and authority['source_commit']==plan['source_commit']and authority['source_qualification']==plan['source_qualification']
        and authority['scope_authorization']==DIRECTION_PATH_TRAINING_SCOPE and authority['physical_reboot_scope']==scope_ref
        and backup_operator==q['private_operators']['backup_operator']
        and backup_operator['path']==scope['private_backup_operator_authorized'],'DIRECTION_PATH_PHYSICAL_REBOOT_BACKUP_AUTHORITY')
    extra=[source_plan,binding,backup_operator,DIRECTION_PATH_TRAINING_SCOPE]
    need(physical['plan']==manifest['plan']==source_plan and physical['manifest_sha256']==pair['manifest']['sha256']
        and physical['label']==manifest['label']=='SOURCE'and physical['run_id']==manifest['run_id']==plan['name']
        and type(physical['members_verified'])is int and physical['members_verified']==len(manifest['files'])
        and all(physical[k]is True for k in('separate_mac_disk','F_FULLFSYNC','independent_member_readback')),
        'PHYSICAL_REBOOT_SOURCE_BACKUP')
    members={(v['path'],v['sha256'])for v in manifest['files']}
    need(all((v['path'],v['sha256'])in members for v in refs+extra),'PHYSICAL_REBOOT_ALL_DIRECT_SOURCE_DEPENDENCIES')
    return {'receipt':receiptref,'scope_authorization':scope_ref,'plan':binding,'physical_windows_boot_id':after['physical_windows_boot_id'],
        'windows_boot_utc':after['windows_boot_utc'],'wsl_boot_id':after['wsl_boot_id'],'one_job_only':True}


# PRICE_FACT_EXACT_METADATA_ROUTE: the old ABIs and consumed plans stay unchanged.
_before_price_fact_launch_facts=launch_facts
def launch_facts(path,sha256):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price
    if Path(path).name in {name+'_PLAN.json'for name in price.DATA_INITIAL_NAMES.values()}:
        return price.launch_facts(path,sha256)
    return _before_price_fact_launch_facts(path,sha256)


# Exact7250 WARM/COLD only. SCI/DEV remain outside the qualified guard.
_before_price_training_is_training=is_training
_before_price_training_facts=training_launch_facts
_before_price_training_io=training_physical_io
_before_price_training_require=require_training_execution


def is_training(plan):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price
    return price.is_price_training(plan)or price.is_price_scientific(plan)or _before_price_training_is_training(plan)


def training_launch_facts(path,sha256):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price
    plan=read_plan(path,sha256)
    if plan.get('schema_version')==price.TRAINING_SCHEMA and plan.get('model_function')==price.MODEL_FUNCTION:
        return price.training_launch_facts(path,sha256)
    return _before_price_training_facts(path,sha256)


def training_physical_io(plan):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price
    if plan.get('schema_version')==price.TRAINING_SCHEMA and plan.get('model_function')==price.MODEL_FUNCTION:
        return price.training_physical_io(plan)
    return _before_price_training_io(plan)


def require_training_execution(path,sha256,role,*,bound_metadata,**kwargs):
    from gx1.contracts import native_m5_price_fact_execution_v1 as price
    plan=read_plan(path,sha256)
    if plan.get('schema_version')==price.TRAINING_SCHEMA and plan.get('model_function')==price.MODEL_FUNCTION:
        return price.require_training_execution(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
    return _before_price_training_require(path,sha256,role,bound_metadata=bound_metadata,**kwargs)
