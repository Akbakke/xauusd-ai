"""Authentic failed-power-stop metadata and original-source archive regression."""
import ast,copy,hashlib,io,json,tarfile
from pathlib import Path
from types import SimpleNamespace
import pytest
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as r
from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
from scripts import gx1_native_ta_campaign_ops as ops


def typed(name):return {'path':'/test/'+name,'sha256':hashlib.sha256(name.encode()).hexdigest()}


@pytest.fixture
def stopped(monkeypatch,tmp_path):
    root=tmp_path/'RUNS'/'NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_EPOCH_20261129_003';root.mkdir(parents=True)
    plan_path=tmp_path/'producer.json';checkpoint_path=root/'UPDATE000256.pt';checkpoint_path.write_bytes(b'CPU metadata fixture, not a torch payload')
    checkpoint_ref=r.ref(checkpoint_path);cpref=typed('campaign_envelope')
    limits={'GPU_draw_stop_W':250,'GPU_core_stop_C':75,'GPU_memory_stop_C':80,'cuda_peak_reserved_bytes_max':12*1024**3,
        'CPU_stop_C':80,'CPU_package_stop_W':125,'host_min_available_bytes':8*1024**3,'host_min_commit_headroom_bytes':8*1024**3}
    plan={'run_id':root.name,'role':'epoch','campaign_id':r.CAMPAIGN,'qualification_only':False,'output_root':str(root),
        'execution':limits,'initial_score':typed('initialTRAIN'),'metadata':{'trajectory':{'sealed':'same'}},
        'campaign_binding':None,'starting_cursor':0}
    identity={'pid':123,'start_ticks':456,'boot_id':'test'};claim={'process_identity':identity}
    result={'status':'FAILED_CONSUMED','error':'InterruptedError: CURRENT_TA_CAMPAIGN_SIGNAL_15',
        'bookends':{k:True for k in('HEAD','boots','inputs','plan','policy','sources')},'firewall_denied_attempts':0,'test_data_used':False}
    terminal={'status':'FAILED_CONSUMED','exit_code':1,'remaining_invocations':0,'relaunch_allowed':False}
    proof={k:hashlib.sha256(k.encode()).hexdigest()for k in engine.qualified.FULL10}
    checked={'state':{'campaign_id':r.CAMPAIGN,'qualification_only':False,'phase':'TRAIN','global_optimizer_updates':256},
        'envelope':{'proof':proof},'checkpoint':checkpoint_ref}
    counts=dict.fromkeys(('normalization_fits','prior_fits','TEST_rows','GC_rows','M1_rows'),0);counts['optimizer_steps']=418
    iv={'checkpoint_receipts':[cpref],'checkpoint_IO_proofs':[{'receipt':cpref,'before':proof,'after':copy.deepcopy(proof)}],
        'counts':counts,'firewall_denied_attempts':0}
    guard=root.parent/('.'+root.name+'.guard.test.log')
    raw='2026-11-29T22:18:19Z event=stop reason=power_draw pid=123 stage=canonical\n'+\
        '2026-11-29T22:18:23Z event=fatal message=GPU safety threshold breached: power_draw telemetry_samples=551 '+\
        'peak_core_temp_c=62 peak_memory_temp_c=70 peak_power_draw_w=254.11 peak_memory_used_mib=10097 '+\
        'peak_cpu_temp_c=46 peak_cpu_package_power_w=39.798977 min_host_available_bytes=53247885312 min_host_commit_headroom_bytes=46525399040\n'
    x=SimpleNamespace(root=root,plan=plan,claim=claim,result=result,terminal=terminal,iv=iv,checked=checked,
        raw=raw,guard=guard,cpref=cpref,checkpoint_path=checkpoint_path,proof=proof)
    def save(path,value):
        path.write_text(json.dumps(value,sort_keys=True)+'\n');return r.ref(path)
    def call():
        planref=save(plan_path,x.plan);x.claim['plan']=planref
        claimref=save(root/'CLAIM.json',x.claim)
        x.result.update(plan=planref,claim=claimref);resultref=save(root/'RESULT.json',x.result)
        x.terminal.update(plan=planref,claim=claimref,result=resultref);termref=save(root/'TERMINAL.json',x.terminal)
        save(root/'CAMPAIGN_STATE_INVARIANTS.json',x.iv);guard.write_text(x.raw)
        checked['envelope'].update(execution_plan=planref,original_plan=x.plan['campaign_binding']or planref)
        return r.power_guard_checkpoint_evidence(planref,resultref,termref,r.ref(guard),x.cpref)
    monkeypatch.setattr(r.core,'future_cpu_parent_stopped',lambda value:None if value==identity else pytest.fail('wrong process'))
    monkeypatch.setattr(engine,'require_campaign_checkpoint_envelope',lambda *a,**k:checked)
    x.call=call
    return x


def test_actual_shaped_power_stop_is_failed_with_valid_last_not_success(stopped):
    x=stopped;v=x.call()
    assert v['raw_stop_or_fatal']is True and v['raw_failure_preserved']is True
    assert v['durable_cursor']==256 and v['actual_optimizer_updates']==418
    assert v['actual_segment_optimizer_updates']==418 and v['future_fresh_preflight_required']is True
    assert x.result['status']=='FAILED_CONSUMED'and x.terminal['exit_code']==1


def test_resume_global_cursor_uses_start_plus_segment_updates(stopped):
    x=stopped;x.plan.update(role='resume',starting_cursor=1024,campaign_binding=typed('original_campaign'))
    x.checked['state']['global_optimizer_updates']=1280
    result=x.call()
    assert result['actual_optimizer_updates']==1442 and result['actual_segment_optimizer_updates']==418
    assert result['durable_cursor']==1280


@pytest.mark.parametrize('fault',[
    'wrong_reason','wrong_pid','duplicate_stop','wrong_fatal','missing_sensor','core','VRAM','memorytemp','CPUtemp','CPUwatts','lowRAM','lowcommit','zero_samples',
    'not_power_breach','signal_not15','success','bookend','firewall','TEST','older_checkpoint','IOmutation','wrong_campaign','postterminal','future_cursor','PTcorrupt'])
def test_no_other_failure_or_unsafe_checkpoint_is_reclassified(stopped,fault):
    x=stopped
    if fault=='wrong_reason':x.raw=x.raw.replace('reason=power_draw','reason=core_temperature')
    elif fault=='wrong_pid':x.raw=x.raw.replace('pid=123','pid=999')
    elif fault=='duplicate_stop':x.raw=x.raw+x.raw.splitlines()[0]+'\n'
    elif fault=='wrong_fatal':x.raw=x.raw.replace('breached: power_draw','breached: unknown')
    elif fault=='missing_sensor':x.raw=x.raw.replace('peak_cpu_temp_c=46 ','')
    elif fault=='core':x.raw=x.raw.replace('peak_core_temp_c=62','peak_core_temp_c=75')
    elif fault=='VRAM':x.raw=x.raw.replace('peak_memory_used_mib=10097','peak_memory_used_mib=12288')
    elif fault=='memorytemp':x.raw=x.raw.replace('peak_memory_temp_c=70','peak_memory_temp_c=80')
    elif fault=='CPUtemp':x.raw=x.raw.replace('peak_cpu_temp_c=46','peak_cpu_temp_c=80')
    elif fault=='CPUwatts':x.raw=x.raw.replace('peak_cpu_package_power_w=39.798977','peak_cpu_package_power_w=125')
    elif fault=='lowRAM':x.raw=x.raw.replace('min_host_available_bytes=53247885312','min_host_available_bytes=1')
    elif fault=='lowcommit':x.raw=x.raw.replace('min_host_commit_headroom_bytes=46525399040','min_host_commit_headroom_bytes=1')
    elif fault=='zero_samples':x.raw=x.raw.replace('telemetry_samples=551','telemetry_samples=0')
    elif fault=='not_power_breach':x.raw=x.raw.replace('peak_power_draw_w=254.11','peak_power_draw_w=200')
    elif fault=='signal_not15':x.result['error']='InterruptedError: CURRENT_TA_CAMPAIGN_SIGNAL_14'
    elif fault=='success':x.result['status']='COMPLETE'
    elif fault=='bookend':x.result['bookends']['sources']=False
    elif fault=='firewall':x.result['firewall_denied_attempts']=1
    elif fault=='TEST':x.iv['counts']['TEST_rows']=1
    elif fault=='older_checkpoint':x.iv['checkpoint_receipts'].append(typed('newerLAST'))
    elif fault=='IOmutation':x.iv['checkpoint_IO_proofs'][0]['after']['rng_state']='0'*64
    elif fault=='wrong_campaign':x.plan['campaign_id']='old001'
    elif fault=='postterminal':x.checked['state']['phase']='EARLY_STOP'
    elif fault=='future_cursor':x.checked['state']['global_optimizer_updates']=419
    else:x.checkpoint_path.write_bytes(b'corrupt checkpoint')
    with pytest.raises(ValueError,match='POWER_RECOVERY_'):x.call()


def nested_pack_nodes():
    tree=ast.parse(Path(ops.__file__).read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='main')
    add=next(n for n in ast.walk(main)if isinstance(n,ast.FunctionDef)and n.name=='add')
    final=next(n for n in main.body if isinstance(n,ast.If)and ast.unparse(n.test)=="v.label == 'FINAL'")
    return add,final


def test_FINAL_archive_original_sources_and_required_guard_members(monkeypatch,tmp_path):
    repo=tmp_path/'repo';repo.mkdir();root=tmp_path/'RUN';root.mkdir();e=tmp_path/'E';e.mkdir()
    name='authority.py';logical=repo/name;logical.write_bytes(b'current new operational source')
    before=tmp_path/'before.py';before.write_bytes(b'authenticated original 497 source')
    before_ref=ops.ref(before);files={};guard=tmp_path/'raw.guard.log';guard.write_text('raw failed guard')
    stdio=tmp_path/'stdio.log';stdio.write_text('raw failed stdout');launch=tmp_path/'launch.log';launch.write_text('raw failed outer')
    evidence=e/'POWER_GUARD.json';evidence.write_text('{}')
    acceptance={k:ops.ref(v)for k,v in(('hardware_guard_log',guard),('stdio_log',stdio),('launch_log',launch),('resource_guard_checkpoint_evidence',evidence))}
    accept_ref=typed('accept');(e/'RUN_ADMITTED_POLICY.json').write_text('{}');(root/'RESULT.json').write_text('{}')
    pt=root/'UPDATE000256.pt';pt.write_bytes(b'fake tiny weight member, no torch decode')
    values={r.POWER_RECOVERY_WITNESS['path']:{'before_source':{name:before_ref}},accept_ref['path']:acceptance}
    env={'Path':Path,'R':repo,'root':root,'E':e,'r':SimpleNamespace(POWER_RECOVERY_WITNESS=r.POWER_RECOVERY_WITNESS),
        'ref':ops.ref,'read':lambda b:values[b['path']],'files':files,'binary':{'.pt','.npz'},'plan':{},
        'engine':SimpleNamespace(checkpoint_names=lambda p:['UPDATE000256.pt']),
        'v':SimpleNamespace(label='FINAL',run_id='RUN'),'g':{'acceptance':accept_ref}}
    add,final=nested_pack_nodes()
    exec(compile(ast.Module(body=[add],type_ignores=[]),str(ops.__file__),'exec'),env)
    env['add'](logical,expected_sha=before_ref['sha256'])
    assert files[str(logical)]==before
    exec(compile(ast.Module(body=[final],type_ignores=[]),str(ops.__file__),'exec'),env)
    required=[guard,stdio,launch,evidence,pt,e/'RUN_ADMITTED_POLICY.json']
    assert all(str(path)in files for path in required)
    memory=io.BytesIO()
    with tarfile.open(fileobj=memory,mode='w')as archive:
        for canonical,physical in files.items():archive.add(physical,arcname=canonical.lstrip('/'))
    with tarfile.open(fileobj=io.BytesIO(memory.getvalue()))as archive:
        assert archive.extractfile(str(logical).lstrip('/')).read()==before.read_bytes()
        assert all(archive.getmember(str(path).lstrip('/')).isfile()for path in required)
    assert logical.read_bytes()==b'current new operational source'


def test_new_source_bridge_preserves_all_unmodified_runtime_ast():
    proof=r.operational_power_source_bridge()
    assert set(proof['owners'])=={r.SELF,'scripts/gx1_native_ta_campaign_ops.py'}
    assert proof['numerical_engine_and_hardware_guards_unchanged']is True
    old=r.campaign_authority_projection()
    assert old['after']==r.read(r.POWER_RECOVERY_WITNESS)['before_source'][r.SELF]
    assert old['operational_recovery_projection']==proof
