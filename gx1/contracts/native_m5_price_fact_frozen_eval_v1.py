"""Source-only contract for one frozen7250 June DEV readout.

Actual DATA/model/M/INITIAL/SCI references are supplied by the sealed source
scope at admission; this module contains no future campaign authorization.
"""
from pathlib import Path
import re

from gx1.contracts import native_m5_first_hit_opportunity_frozen_eval_v1 as base
from gx1.contracts import native_m5_price_fact_execution_v1 as price_execution

REPO=base.REPO
EVIDENCE=base.EVIDENCE
old_execution=base.old_execution
LOWER_NS,UPPER_NS,TRAIN_UPPER_NS=base.LOWER_NS,base.UPPER_NS,base.TRAIN_UPPER_NS
REGISTERED_ROWS=6024
BATCH_ROWS=96
NAME='M5_PRICE_FACT_FULL_DAY_FROZEN_DEV_20261210_001'
SCHEMA='gx1_native_m5_price_fact_full_day_frozen_dev_v1_plan'
MATCHED_NAME='M5_PRICE_FACT_AUX0_MATCHED_DEV_20261212_001'
MATCHED_SCHEMA='gx1_native_m5_price_fact_aux0_matched_dev_v1_plan'
MATCHED_PROFILE='native_m5_price_fact_aux0_matched_dev_cuda_v1'
MATCHED_CANDIDATE_NAME=price_execution.ABLATION_SCI_005_NAME
MATCHED_STORAGE_SCOPE='local_3090'
MATCHED_ARCHIVE_OPERATOR_PATH=EVIDENCE/'gx1_verified_local_archive_20261212_002.py'
MODEL_FUNCTION='native_m5_price_fact_full_day'
KIND=MODEL_FUNCTION+'_frozen_dev'
ROLE='frozen_dev'
PROFILE='native_m5_price_fact_full_day_frozen_dev_cuda_v1'
PREFIX='GX1_NATIVE_M5_PRICE_FACT_FROZEN_DEV'
WORKER='gx1/audit/native_m5_price_fact_frozen_eval_v1.py'
MODULE='gx1.audit.native_m5_price_fact_frozen_eval_v1'
INITIAL_NAME=price_execution.DATA_INITIAL_NAMES['initial']
SCI_NAME=price_execution.TRAINING_NAMES['scientific']
DATA_NAME=price_execution.DATA_INITIAL_NAMES['data']
SCOPE_PATH=EVIDENCE/(NAME+'_SOURCE_SCOPE.json')
INPUTS=base.DIRECTION_PATH_DEV_INPUTS|{'price_fact_task_contract','price_fact_target_certificate','price_fact_fit_statistics'}
PRICE_REPORT_NAMES={'model':'PRICE_FACT_METRICS_MODEL.json','own_INITIAL_F32':'PRICE_FACT_METRICS_INITIAL.json',
                    'frozen_TRAIN_F64':'PRICE_FACT_METRICS_TRAIN.json'}
OUTPUTS=base.DIRECTION_PATH_DEV_OUTPUTS+tuple(PRICE_REPORT_NAMES.values())
ABLATION_PARENT_INPUTS={
    'plan':'ablation_scientific_plan',
    'result':'ablation_scientific_result',
    'terminal':'ablation_scientific_terminal',
    'checkpoint':'ablation_checkpoint',
    'receipt':'ablation_checkpoint_receipt',
}
MATCHED_INPUTS=INPUTS|set(ABLATION_PARENT_INPUTS.values())
ABLATION_OUTPUT_DIR='ABLATION'
MATCHED_REPORT='MATCHED_JUNE_PRICE_COMPARISON.json'
_ABLATION_OUTPUTS=tuple(
    name for name in OUTPUTS
    if name not in ('CLAIM.json','RESULT.json','TERMINAL.json','DEV_JUNE_TARGETS.npz',
        'DEV_JUNE_TARGET_CERTIFICATE.json','INPUT_QUALIFICATION.json','INITIAL_REFERENCE_AUTHENTICATION.json')
)
MATCHED_OUTPUTS=OUTPUTS+(MATCHED_REPORT,)+tuple(f'{ABLATION_OUTPUT_DIR}/{name}' for name in _ABLATION_OUTPUTS)
STATE_KEYS=base.DIRECTION_PATH_DEV_STATE_KEYS
ZERO_WORK=base.ZERO_WORK
read_plan=base.read_plan
execution_profile=base.execution_profile
_seal=base._seal


def need(ok,reason):
    if not bool(ok):raise ValueError('PRICE_FACT_FROZEN_DEV_'+reason)


def is_matched(plan):
    return plan.get('name') == MATCHED_NAME


def schema_for(plan):
    return MATCHED_SCHEMA if is_matched(plan) else SCHEMA


def validate_matched_archive_scope(scope):
    need(type(scope)is dict and scope.get('storage_scope')==MATCHED_STORAGE_SCOPE,
         'MATCHED_LOCAL_ARCHIVE_STORAGE')
    operator=price_execution.typed_ref(scope.get('local_archive_operator'))
    need(operator['path']==str(MATCHED_ARCHIVE_OPERATOR_PATH),'MATCHED_LOCAL_ARCHIVE_OPERATOR')
    return operator


def source_scope(plan,value=None):
    need(type(plan)is dict and type(plan.get('inputs'))is dict,'SOURCE_SCOPE_PLAN_INPUTS')
    binding=old_execution._typed_ref(plan['inputs'].get('scope_authorization'))
    matched=is_matched(plan)
    name=MATCHED_NAME if matched else NAME
    scope_path=EVIDENCE/(MATCHED_NAME+'_SOURCE_SCOPE.json') if matched else SCOPE_PATH
    need(binding['path']==str(scope_path),'EXACT_SOURCE_SCOPE_PATH')
    scope=read_plan(binding['path'],binding['sha256'])if value is None else value
    need(type(scope)is dict and scope.get('run_name')==name and scope.get('schema')==schema_for(plan)
         and scope.get('model_function')==MODEL_FUNCTION and scope.get('role')==ROLE
         and scope.get('source_preparation_authorized')is True
         and all(scope.get(k)is False for k in('execution_authorized','training_authorized',
             'genuine_payload_reads_authorized','genuine_native_model_or_optimizer_work_authorized','TEST_authorized')),
         'SOURCE_ONLY_SCOPE')
    model=scope.get('model_contract_sha256')
    need(type(model)is str and re.fullmatch('[0-9a-f]{64}',model)
         and type(scope.get('global_TRAIN_M'))is int and scope['global_TRAIN_M']>0
         and type(scope.get('base_full_day_global_TRAIN_M'))is int
         and 0<scope['base_full_day_global_TRAIN_M']<scope['global_TRAIN_M'],'ACTUAL_DATA_MODEL_AND_M_REQUIRED')
    for group,name,keys in(('data',DATA_NAME,('result','terminal')),
                           ('own_INITIAL',INITIAL_NAME,('plan','result','terminal','prediction')),
                           ('scientific',SCI_NAME,('plan','result','terminal','checkpoint','receipt'))):
        packet=scope.get(group)
        need(type(packet)is dict and packet.get('name')==name,'ACTUAL_PARENT_SCOPE:'+group)
        for key in keys:old_execution._typed_ref(packet.get(key))
    base_data=scope.get('base_full_day_data')
    need(type(base_data)is dict,'ACTUAL_REUSED_BASE_DATA_SCOPE')
    for key in('plan','result','terminal'):old_execution._typed_ref(base_data.get(key))
    for group,name in(('data',DATA_NAME),('own_INITIAL',INITIAL_NAME),('scientific',SCI_NAME)):
        need(scope[group]['result']['path']==str(EVIDENCE/name/'RESULT.json')
             and scope[group]['terminal']['path']==str(EVIDENCE/name/'TERMINAL.json'),'EXACT_PARENT_RESULT_NAMESPACE:'+group)
    old_execution._typed_ref(scope.get('training_source_scope'))
    pairs=(('data_result','data','result'),('data_terminal','data','terminal'),
           ('initial_plan','own_INITIAL','plan'),('initial_result','own_INITIAL','result'),
           ('initial_terminal','own_INITIAL','terminal'),('initial_prediction','own_INITIAL','prediction'),
           ('parent_scientific_plan','scientific','plan'),('parent_scientific_result','scientific','result'),
           ('parent_scientific_terminal','scientific','terminal'),('checkpoint','scientific','checkpoint'),
           ('checkpoint_receipt','scientific','receipt'))
    need(all(plan['inputs'][key]==scope[group][field]for key,group,field in pairs),'EXACT_DYNAMIC_PARENT_BINDINGS')
    if matched:
        validate_matched_archive_scope(scope)
        candidate=scope.get('ablation_scientific')
        candidate_name=MATCHED_CANDIDATE_NAME
        root=EVIDENCE/candidate_name
        paths={'plan':EVIDENCE/(candidate_name+'_PLAN.json'),'result':root/'RESULT.json',
            'terminal':root/'TERMINAL.json','checkpoint':root/'FINAL003694.pt',
            'receipt':root/'FINAL003694_RECEIPT.json'}
        need(type(candidate)is dict and candidate.get('name')==candidate_name,'OWN_ABLATION_PARENT_SCOPE')
        candidate_scope=price_execution.typed_ref(candidate.get('training_source_scope'))
        need(candidate_scope['path']==str(price_execution.ABLATION_SCI_005_SCOPE_PATH),
             'EXACT_ABLATION_PARENT_SOURCE_SCOPE_PATH')
        for field,key in ABLATION_PARENT_INPUTS.items():
            ref=old_execution._typed_ref(candidate.get(field))
            need(ref['path']==str(paths[field]) and ref==plan['inputs'].get(key),
                'EXACT_ABLATION_PARENT_BINDING:'+field)
    return scope


def batch_geometry():
    return base.direction_path_dev_batch_geometry()


def role_limits(*, matched=False):
    value=base.direction_path_dev_role_limits()
    value.update(price_fact_projection_calls=2,initial_prediction_arrays_decoded=16,
                 target_arrays_readback=40,prediction_arrays_readback=16,score_calls=5)
    if matched:
        for key in ('model_constructions','model_restores','checkpoint_loads','NN_forwards','provider_packet_gathers',
                    'forward_rows','prediction_archive_writes','prediction_archive_readbacks',
                    'prediction_prepublication_validations','prediction_arrays_readback','native_projection_calls','score_calls'):
            value[key] *= 2
        value.update(calendar_rank_score_calls=2,gate_forward_observations=value['NN_forwards'])
    return value


def physical_io(plan):
    matched = is_matched(plan)
    name = MATCHED_NAME if matched else NAME
    root = EVIDENCE/name
    need(plan.get('name') == name and plan.get('output_root') == str(root), 'PRICE_FACT_DEV_ROOT')
    inputs = plan['inputs']
    counts = {inputs['feature_archive']['path']: 4, inputs['raw_tape']['path']: 3,
        inputs['initial_prediction']['path']: 3, inputs['checkpoint']['path']: 4,
        str(root/'DEV_JUNE_TARGETS.npz'): 3, str(root/'DEV_JUNE.npz'): 3}
    if matched:
        counts.update({inputs['ablation_checkpoint']['path']:4,
            str(root/ABLATION_OUTPUT_DIR/'DEV_JUNE.npz'):3})
    need(len(counts) == (8 if matched else 6), 'PRICE_FACT_DEV_DISTINCT_PAYLOADS')
    return {'per_path_open_counts': counts, 'total_payload_opens': sum(counts.values())}


def launch_facts(path, sha256):
    p = read_plan(path, sha256)
    matched = is_matched(p)
    name = MATCHED_NAME if matched else NAME
    root = EVIDENCE/name
    scope=source_scope(p)
    need(Path(path) == EVIDENCE/(name+'_PLAN.json')
        and p.get('name') == name and p.get('stage') == name.lower()
        and p.get('schema_version') == schema_for(p) and p.get('kind') == KIND
        and p.get('model_function') == MODEL_FUNCTION and p.get('role') == ROLE
        and p.get('profile') == (MATCHED_PROFILE if matched else PROFILE) and p.get('output_root') == str(root)
        and type(p.get('max_invocations')) is int and p['max_invocations'] == 1, 'PRICE_FACT_DEV_EXACT_IDENTITY')
    need(type(p.get('inputs')) is dict and set(p['inputs']) == (MATCHED_INPUTS if matched else INPUTS),
        'PRICE_FACT_DEV_EXACT_INPUTS')
    for binding in p['inputs'].values(): old_execution._typed_ref(binding)
    binary = {k for k, v in p['inputs'].items() if Path(v['path']).suffix != '.json'}
    archives={'feature_archive','raw_tape','initial_prediction'}
    checkpoints={'checkpoint','ablation_checkpoint'} if matched else {'checkpoint'}
    need(binary == archives|checkpoints
        and all(Path(p['inputs'][k]['path']).suffix == '.npz' for k in archives)
        and p['inputs']['checkpoint']['path'] == str(EVIDENCE/SCI_NAME/'FINAL003694.pt')
        and p['inputs']['initial_prediction']['path'] == str(EVIDENCE/INITIAL_NAME/'INITIAL_PREDICTIONS.npz')
        and p['inputs']['initial_plan']['path'] == str(EVIDENCE/(INITIAL_NAME+'_PLAN.json'))
        and p['inputs']['parent_scientific_plan']['path'] == str(EVIDENCE/(SCI_NAME+'_PLAN.json'))
        and p['inputs']['data_result'] == scope['data']['result'], 'PRICE_FACT_DEV_EXACT_OWN_LINEAGE_PATHS')
    owners = p.get('source_owners'); operator = old_execution._typed_ref(p.get('operator'))
    q = old_execution._typed_ref(p.get('source_qualification')); meta = p.get('metadata', {})
    need(type(owners) is dict and type(p.get('source_owner_count')) is int
        and len(owners) == p['source_owner_count']
        and operator == {'path': str(REPO/WORKER), 'sha256': owners.get(WORKER)}
        and Path(q['path']).parent == EVIDENCE and Path(q['path']).suffix == '.json', 'PRICE_FACT_DEV_SOURCE_OWNER_PACKET')
    if matched:
        need(q['path']==str(EVIDENCE/(MATCHED_NAME+'_SOURCE_QUALIFICATION.json')),
             'MATCHED_OWN_SOURCE_QUALIFICATION_PATH')
    need(meta.get('batch_geometry') == batch_geometry()
        and meta.get('rows') == 6024 and meta.get('lower_ns') == LOWER_NS
        and meta.get('upper_ns') == meta.get('observation_cutoff_ns') == UPPER_NS
        and meta.get('model_contract', {}).get('contract_sha256') == scope['model_contract_sha256']
        and meta.get('model_contract',{}).get('model_function')==MODEL_FUNCTION
        and meta.get('model_contract',{}).get('raw_scalar_outputs')==7250
        and meta.get('model_contract',{}).get('global_TRAIN_M')==scope['global_TRAIN_M']
        and type(meta.get('runtime')) is dict, 'PRICE_FACT_DEV_FROZEN_POPULATION_MODEL_RUNTIME')
    need(p.get('execution') == execution_profile('frozen')
        and p.get('limits') == role_limits(matched=matched) and all(type(v) is int for v in p['limits'].values())
        and p.get('output_names') == sorted(MATCHED_OUTPUTS if matched else OUTPUTS)
        and p.get('physical_io') == physical_io(p)
        and p.get('recipe') == old_execution.RECIPE, 'PRICE_FACT_DEV_EXACT_ENVELOPE')
    need(all(p.get(k) is False for k in ('training_authorized', 'scientific_fit_authorized',
        'bounded_optimizer_updates_authorized', 'TEST_authorized', 'run_authority', 'M1_used', 'GC_used',
        'TEST_read_allowed', 'Entry_Exit_broker_orders_spending_promotion_authority')), 'PRICE_FACT_DEV_ZERO_UPDATE_AUTHORITY')
    need(root.resolve() == root and not root.exists() and not root.is_symlink(), 'PRICE_FACT_DEV_FRESH_ROOT')
    return {'role': ROLE, 'execution': p['execution'], 'name': name, 'output_root': str(root)}


def environment_binding(path, sha256):
    env = {k: v for k, v in old_execution.environment_binding(path, sha256, 'initial',
        execution_profile('frozen')).items() if not (k == old_execution.PREFIX or k.startswith(old_execution.PREFIX+'_'))}
    env.update({PREFIX: 'true', PREFIX+'_ROLE': ROLE,
        PREFIX+'_PLAN_JSON': str(path), PREFIX+'_PLAN_SHA256': sha256})
    return env


def require_execution(path, sha256, *, bound_metadata, environ=None, argv=None,
        executable=None, cwd=None, trainer_check=None, power_check=None):
    import os, sys
    facts = launch_facts(path, sha256); plan = read_plan(path, sha256)
    args = sys.argv if argv is None else argv; preflight = args[-1:] == ['--preflight']
    expected_args = ['--plan-json', str(path), '--plan-sha256', sha256]+(['--preflight'] if preflight else [])
    need(Path(Path.cwd() if cwd is None else cwd) == REPO
        and Path(sys.executable if executable is None else executable).absolute() == REPO/'.venv/bin/python'
        and type(args) is list and len(args) == len(expected_args)+1
        and Path(args[0]) == REPO/WORKER and args[1:] == expected_args, 'PRICE_FACT_DEV_EXACT_CLI')
    b = bound_metadata
    need(type(b) is dict and b.get('plan') == {'path': str(path), 'sha256': sha256}
        and b.get('plan_value') == plan and b.get('preflight') is preflight
        and b.get('output_root') == facts['output_root'] and type(b.get('policy')) is dict
        and type(b.get('documents')) is dict and b.get('payload_guard', {}).get('physical_payload_opens') == {},
        'PRICE_FACT_DEV_METADATA_BEFORE_PAYLOAD')
    env = os.environ if environ is None else environ; expected = environment_binding(path, sha256)
    need(all(not k.startswith(PREFIX) or k in expected for k in env)
        and all(v in ('false', '') for k, v in env.items() if k.startswith('GX1_NATIVE_') and not k.startswith(PREFIX))
        and all(env.get(k) == v for k, v in expected.items()), 'PRICE_FACT_DEV_EXACT_PROTECTED_ENV')
    planned, live = plan['metadata']['runtime'], b.get('live_runtime')
    need(type(live) is dict and set(planned) == set(live)
        and all(planned[k] == live[k] for k in planned if k != 'observed_utc'), 'PRICE_FACT_DEV_LIVE_RUNTIME')
    proof = (trainer_check or old_execution.guards.require_guarded_cuda_trainer_execution)()
    power = (power_check or old_execution.guards._native_ta_accuracy_bias_evaluation_power_proof)(b)
    need(type(power) is dict and power.get('exact_power_verified_before_NN') is True
        and type(power.get('target_power_limit_w')) is int and power['target_power_limit_w'] == 200,
        'PRICE_FACT_DEV_ACTUAL_SIGNED_200W')
    return {**proof, 'plan': b['plan'], 'role': ROLE, 'preflight': preflight,
        'execution': facts['execution'], 'power_proof': power, 'actual_start_verified_before_NN': True,
        'training_authority_granted': False, 'optimizer_authority_granted': False,
        'scientific_fit_authority_granted': False, 'forward_limit': plan['limits']['NN_forwards'],
        'optimizer_update_limit': 0}
