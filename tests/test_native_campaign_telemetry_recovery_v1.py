"""CPU-only proof that a telemetry stop preserves failed LAST without hardware admission."""
import ast,copy,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import pytest
import importlib.util
_resource_spec=importlib.util.spec_from_file_location('gx1_resource_recovery_fixture',Path(__file__).with_name('test_native_campaign_resource_recovery_v1.py'))
_resource=importlib.util.module_from_spec(_resource_spec);_resource_spec.loader.exec_module(_resource)
stopped,typed=_resource.stopped,_resource.typed
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as r
from scripts import gx1_native_ta_campaign_ops as ops


@pytest.fixture
def telemetry(stopped):
    x=stopped
    x.plan.update(role='resume',starting_cursor=7388,campaign_binding=typed('original_campaign'))
    x.checked['state']['global_optimizer_updates']=8192;x.iv['counts']['optimizer_steps']=997
    x.raw=x.raw.replace('reason=power_draw','reason=telemetry_unavailable').replace(
        'GPU safety threshold breached: power_draw','CUDA telemetry became unavailable').replace('peak_power_draw_w=254.11','peak_power_draw_w=195.18')
    return x


def test_actual_shaped_telemetry_SIGTERM_preserves_failed_LAST_only(telemetry):
    x=telemetry;value=x.call()
    assert value['raw_stop_reason']=='telemetry_unavailable'and value['raw_failure_preserved']is True
    assert value['schema_version']=='gx1_campaign_verified_telemetry_stop_checkpoint_v1'
    assert value['status']=='FAILED_TELEMETRY_GUARD_WITH_RECOVERABLE_LAST'
    assert value['durable_cursor']==8192 and value['actual_optimizer_updates']==8385
    assert value['actual_segment_optimizer_updates']==997
    assert value['hardware_accepted']is value['telemetry_available_at_stop']is False
    assert value['future_fresh_preflight_required']is value['future_fresh_signed_preflight_required']is True
    assert value['recovery_scope']=='checkpoint_eligibility_only'
    assert x.result['status']=='FAILED_CONSUMED'and x.terminal['exit_code']==1


@pytest.mark.parametrize('fault',[
    'wrong_reason','wrong_message','wrong_pid','duplicate_stop','duplicate_fatal','zero_samples','missing_sensor',
    'nonfinite_sensor','power_breach','core','memorytemp','VRAM','CPUtemp','CPUwatts','lowRAM','lowcommit',
    'wrong_signal','wrong_bookend','firewall','TEST','old_checkpoint','full10_mutation','PT_mutation','future_cursor','terminal_phase'])
def test_telemetry_stop_does_not_reclassify_other_failure_or_unsafe_LAST(telemetry,fault):
    x=telemetry
    changes={'wrong_reason':('reason=telemetry_unavailable','reason=core_temperature'),
        'wrong_message':('CUDA telemetry became unavailable','GPU query failed but ignored'),
        'wrong_pid':('pid=123','pid=999'),'zero_samples':('telemetry_samples=551','telemetry_samples=0'),
        'missing_sensor':('peak_cpu_temp_c=46 ',''),'nonfinite_sensor':('peak_cpu_temp_c=46','peak_cpu_temp_c=nan'),
        'power_breach':('peak_power_draw_w=195.18','peak_power_draw_w=251'),
        'core':('peak_core_temp_c=62','peak_core_temp_c=75'),'memorytemp':('peak_memory_temp_c=70','peak_memory_temp_c=80'),
        'VRAM':('peak_memory_used_mib=10097','peak_memory_used_mib=12288'),
        'CPUtemp':('peak_cpu_temp_c=46','peak_cpu_temp_c=80'),'CPUwatts':('peak_cpu_package_power_w=39.798977','peak_cpu_package_power_w=125'),
        'lowRAM':('min_host_available_bytes=53247885312','min_host_available_bytes=1'),
        'lowcommit':('min_host_commit_headroom_bytes=46525399040','min_host_commit_headroom_bytes=1')}
    if fault in changes:x.raw=x.raw.replace(*changes[fault])
    elif fault=='duplicate_stop':x.raw+=x.raw.splitlines()[0]+'\n'
    elif fault=='duplicate_fatal':x.raw+=x.raw.splitlines()[1]+'\n'
    elif fault=='wrong_signal':x.result['error']='InterruptedError: CURRENT_TA_CAMPAIGN_SIGNAL_9'
    elif fault=='wrong_bookend':x.result['bookends']['sources']=False
    elif fault=='firewall':x.result['firewall_denied_attempts']=1
    elif fault=='TEST':x.iv['counts']['TEST_rows']=1
    elif fault=='old_checkpoint':x.iv['checkpoint_receipts'].append(typed('later_LAST'))
    elif fault=='full10_mutation':x.iv['checkpoint_IO_proofs'][0]['after']['rng_state']='0'*64
    elif fault=='PT_mutation':x.checkpoint_path.write_bytes(b'different checkpoint bytes')
    elif fault=='future_cursor':x.checked['state']['global_optimizer_updates']=8386
    elif fault=='terminal_phase':x.checked['state']['phase']='MAX_EPOCHS'
    with pytest.raises((ValueError,AssertionError)):x.call()


def test_telemetry_stop_does_not_relax_missing_terminal(telemetry,monkeypatch):
    original=r.read
    def read(binding):
        if binding['path'].endswith('/TERMINAL.json'):raise FileNotFoundError('no durable terminal')
        return original(binding)
    monkeypatch.setattr(r,'read',read)
    with pytest.raises(FileNotFoundError):telemetry.call()


def test_power_evidence_contract_remains_original(stopped):
    value=stopped.call()
    assert value['schema_version']=='gx1_campaign_verified_power_stop_checkpoint_v1'
    assert value['status']=='FAILED_POWER_GUARD_WITH_RECOVERABLE_LAST'and value['raw_stop_reason']=='power_draw'
    assert 'hardware_accepted'not in value and 'telemetry_available_at_stop'not in value


@pytest.mark.parametrize('fault',['wrong_plan','hardware_not_accepted','not_canonical_exit0','NN_created','CUDA_initialized','claim_created'])
def test_recovered_LAST_never_waives_fresh_plan_preflight(monkeypatch,fault):
    binding=typed('new008');preflight=typed('preflight008');guard=typed('guard008')
    x={'status':'PREFLIGHT_CURRENT_TA_CAMPAIGN_METADATA_ONLY','plan':binding,'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':False}
    value={'status':'PASS_METADATA_ONLY','canonical_outer_exit0':True,'preflight':x,'hardware_guard_log':guard,'stdio_log':typed('stdio'),'launch_log':typed('launch')}
    if fault=='wrong_plan':x['plan']=typed('old007')
    if fault=='not_canonical_exit0':value['canonical_outer_exit0']=False
    if fault=='NN_created':x['models']=1
    if fault=='CUDA_initialized':x['CUDA_initialized']=True
    if fault=='claim_created':x['CLAIM_created']=True
    monkeypatch.setattr(ops,'read',lambda b:value)
    monkeypatch.setattr(ops,'ref',lambda p:next(v for v in value.values()if isinstance(v,dict)and v.get('path')==p))
    monkeypatch.setattr(ops,'hardware',lambda p:{'accepted':fault!='hardware_not_accepted'})
    with pytest.raises(AssertionError):ops.require_preflight({'preflight':preflight},binding)


def test_actual_source_chain_preserves_Q3_and_legacy_power_projection():
    witness=r.read(r.TELEMETRY_RECOVERY_WITNESS);q3=r.read(witness['source_qualification'])
    legacy=r.operational_power_source_bridge()
    assert legacy==q3['source_compatibility_bridge']
    proof=r.operational_telemetry_source_bridge()
    assert proof['historical_power_bridge']==legacy and proof['numerical_engine_unchanged']is True
    assert set(proof['owners'])=={r.SELF,'scripts/gx1_native_ta_campaign_ops.py','scripts/gx1_guarded_trainer_exec.sh'}
    assert proof['owners'][r.SELF]['before_sha256']==q3['source_owners'][r.SELF]


def test_FINAL_pack_uses_authentic_Q3_source_not_current_or_497(monkeypatch,tmp_path):
    repo=tmp_path/'repo';repo.mkdir();root=tmp_path/'RUN';root.mkdir()
    logical=repo/'authority.py';logical.write_bytes(b'Q4current')
    old=tmp_path/'497.py';old.write_bytes(b'old497')
    q3=tmp_path/'Q3.py';q3.write_bytes(b'authenticQ3')
    oldref,q3ref=ops.ref(old),ops.ref(q3)
    w0,w1=typed('powerwitness'),typed('telemetrywitness')
    values={w0['path']:{'before_source':{'authority.py':oldref}},w1['path']:{'before_source':{'authority.py':q3ref}}}
    node=next(n for n in ast.walk(ast.parse(Path(ops.__file__).read_text()))if isinstance(n,ast.FunctionDef)and n.name=='add')
    files={};env={'Path':Path,'R':repo,'root':root,'r':SimpleNamespace(POWER_RECOVERY_WITNESS=w0,TELEMETRY_RECOVERY_WITNESS=w1),
        'ref':ops.ref,'read':lambda b:values[b['path']],'files':files,'binary':set(),'engine':None,'plan':None}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(ops.__file__),'exec'),env)
    env['add'](logical,expected_sha=q3ref['sha256'])
    assert files[str(logical)]==q3 and files[str(logical)].read_bytes()==b'authenticQ3'
    assert logical.read_bytes()==b'Q4current'
    with pytest.raises(AssertionError):env['add'](logical,expected_sha='0'*64)


def test_prepare_selects_exact_Q4_qualification():
    tree=ast.parse(Path(ops.__file__).read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='main')
    prepare=next(n for n in ast.walk(main)if isinstance(n,ast.If)and isinstance(n.test,ast.Compare)and ast.unparse(n.test)=="v.action == 'prepare'")
    text=ast.unparse(prepare)
    assert 'SOURCE_QUALIFICATION_004.json'in text and 'SOURCE_QUALIFICATION_003.json'not in text
