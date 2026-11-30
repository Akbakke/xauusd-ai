"""Exact current-TA multi-epoch campaign authority; no numerical model changes."""
from pathlib import Path
import argparse,copy,hashlib,json,re,signal,subprocess,sys,time
from gx1.audit import native_future_state_m5_side_mean_full_resume_v1 as previous
o=previous.o;core=previous.core;cold=previous.cold;need=previous.need;read=o.read;ref=o.ref
REPO=previous.REPO
E=Path('/home/andre2/GX1_RUNS/GX1_NATIVE_TA_30EPOCH_PREPARATION_20261129_002')
DESIGN={'path':str(E/'SOURCE_DESIGN.json'),'sha256':'1c421e19e6d09a8580a27263580f87083b31d47063c96e7bf16925bf049eb8f5'}
SCHEMA='gx1_native_m5_technical_only_campaign_plan_v1'
FLAGS=('--v3-m5-technical-only-campaign-plan-json','--v3-m5-technical-only-campaign-plan-sha256')
GLOBAL_FLAGS=previous.GLOBAL_FLAGS
ROLES=('epoch','resume')
CAMPAIGN='NATIVE_V3_M5_TECHNICAL_ONLY_30EPOCH_20261129_002'
EARLY={'metric':'development_VAL_M5_certified_side_mean_BCE','mode':'min','patience':3,'min_delta':0.0001}
SELF='gx1/audit/native_future_state_m5_side_mean_campaign_v1.py'
POWER_RECOVERY_WITNESS={'path':'/home/andre2/GX1_RUNS/GX1_NATIVE_TA_POWER_RECOVERY_20261130_001/FAILED_WITNESS.json','sha256':'d11216c50af8435a94d48bd595860897fb39a3b0c7889b52c3f8202a30578276'}
TELEMETRY_RECOVERY_WITNESS={'path': '/home/andre2/GX1_RUNS/GX1_NATIVE_TA_TELEMETRY_RECOVERY_20261130_001/FAILED_WITNESS.json', 'sha256': '35a304b96568793deaea71da9587df0228966d239fbbb47f7b9f42bd015b5691'}

REPORTING_WITNESS={'path':'/home/andre2/GX1_RUNS/GX1_NATIVE_TA_ACCURACY_REPORTING_PREPARATION_20261130_001/PAUSE_WITNESS.json','sha256':'7745704cb337e62e55073a819e016bccd77fd9ed2a5d3fdcddfb555eb6e468b8'}
REPORTING_BLOCKS={'path':'/home/andre2/GX1_RUNS/GX1_NATIVE_TA_ACCURACY_REPORTING_PREPARATION_20261130_001/REPORTING_BLOCKS_002.json','sha256':'c0ac4213730505274e68bf413d57de1d6cd342b1b1841049d498f3f50e7d19ee'}


def canonical_json(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def source_compatibility_bridge(design=None,prior=None):
    design=read(DESIGN)if design is None else design
    prior=read(design['previous_source_qualification'])if prior is None else prior
    allowed=set(design['permitted_operational_source_changes'])
    need(allowed==set(design['operational_source_before']),'CAMPAIGN_OPERATIONAL_BEFORE_INVENTORY')
    result={}
    for name in sorted(allowed):
        before=design['operational_source_before'][name]
        need(ref(before['path'])==before and before['sha256']==prior['source_owners'][name],'CAMPAIGN_AUTHENTIC_OPERATIONAL_BEFORE')
        result[name]={'before_sha256':before['sha256'],'after_sha256':ref(REPO/name)['sha256']}
    return result


def campaign_authority_projection():
    """Prove every runtime/engine-binding function outside the three edits unchanged."""
    import ast
    design=read(DESIGN);before=design['operational_source_before'][SELF]
    need(ref(before['path'])==before,'CAMPAIGN_AUTHORITY_BEFORE')
    recovery=operational_power_source_bridge()
    snapshot=read(POWER_RECOVERY_WITNESS)['before_source'][SELF]
    need(ref(snapshot['path'])==snapshot,'CAMPAIGN_AUTHENTIC_Q2_SNAPSHOT')
    old=ast.parse(Path(before['path']).read_text());current=ast.parse(Path(snapshot['path']).read_text())
    changed={'source_qualification','require_validation_manifest','build_campaign_plan'}
    added={'source_compatibility_bridge','campaign_authority_projection','require_reused_gpu_qualification'}
    globals_changed={'E','DESIGN','ROLES','CAMPAIGN'}
    def key(node):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):return ('definition',node.name)
        if isinstance(node,ast.Assign):
            return ('assignment',tuple(ast.dump(t,include_attributes=False)for t in node.targets))
        return ('other',ast.dump(node,include_attributes=False))
    prior={key(n):n for n in old.body};now={key(n):n for n in current.body}
    need(set(now)-set(prior)=={('definition',name)for name in added}and set(prior)<=set(now),'CAMPAIGN_EXACT_ADDED_HELPERS')
    checked=0
    for token,node in prior.items():
        if isinstance(node,ast.FunctionDef)and node.name in changed:continue
        if isinstance(node,ast.Assign)and any(isinstance(t,ast.Name)and t.id in globals_changed for t in node.targets):continue
        need(ast.dump(node,include_attributes=False)==ast.dump(now[token],include_attributes=False),
            'CAMPAIGN_UNCHANGED_AUTHORITY_AST:'+str(token));checked+=1
    return {'schema_version':'gx1_fresh_campaign_authority_projection_v1','before':before,'after':snapshot,'operational_recovery_projection':recovery,
        'permitted_function_changes':sorted(changed),'added_helpers':sorted(added),
        'permitted_global_changes':sorted(globals_changed),'unchanged_AST_nodes':checked,
        'runtime_guard_claim_snapshot_backup_and_launch_AST_unchanged':True}



def operational_power_source_bridge():
    """Exact 497ccfa operational delta; no model, step, VAL or guard changes."""
    import ast
    witness=read(POWER_RECOVERY_WITNESS);prior=read(witness['original_source_qualification'])
    names={SELF,'scripts/gx1_native_ta_campaign_ops.py'}
    need(set(witness['before_source'])==names,'POWER_RECOVERY_SOURCE_SCOPE')
    owners={}
    # Historical Q2->Q3 proof uses authenticated Q3 bytes, never current bytes relabelled as old.
    telemetry=read(TELEMETRY_RECOVERY_WITNESS);q3=read(telemetry['source_qualification'])
    snapshots=telemetry['before_source']
    for name in names:
        need(ref(snapshots[name]['path'])==snapshots[name]and snapshots[name]['sha256']==q3['source_owners'][name],'POWER_RECOVERY_AUTHENTIC_Q3_SNAPSHOT')
    old=ast.parse(Path(witness['before_source'][SELF]['path']).read_text());current=ast.parse(Path(snapshots[SELF]['path']).read_text())
    changed={'source_qualification','require_checkpoint','build_campaign_plan','require_reused_gpu_qualification','campaign_authority_projection'}
    added={'operational_power_source_bridge','power_recovery_source_qualification','power_guard_checkpoint_evidence'}
    def key(node):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):return ('definition',node.name)
        if isinstance(node,ast.Assign):return ('assignment',tuple(ast.dump(t,include_attributes=False)for t in node.targets))
        return ('other',ast.dump(node,include_attributes=False))
    before={key(n):n for n in old.body};after={key(n):n for n in current.body}
    extra={('definition',n)for n in added}
    extra.add(next(key(n)for n in current.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='POWER_RECOVERY_WITNESS'for t in n.targets)))
    need(set(after)-set(before)==extra and set(before)<=set(after),'POWER_RECOVERY_EXACT_ADDED_METADATA')
    count=0
    for token,node in before.items():
        if isinstance(node,ast.FunctionDef)and node.name in changed:continue
        need(ast.dump(node,include_attributes=False)==ast.dump(after[token],include_attributes=False),'POWER_RECOVERY_UNCHANGED_AUTHORITY_AST:'+str(token));count+=1
    for name in sorted(names):
        before=witness['before_source'][name]
        need(ref(before['path'])==before and prior['source_owners'][name]==before['sha256'],'POWER_RECOVERY_AUTHENTIC_BEFORE')
        owners[name]={'before_sha256':before['sha256'],'after_sha256':snapshots[name]['sha256']}
    return {'schema_version':'gx1_campaign_power_operational_source_bridge_v1','recovery_witness':POWER_RECOVERY_WITNESS,
        'owners':owners,'permitted_authority_function_changes':sorted(changed),'added_metadata_helpers':sorted(added),
        'unchanged_authority_AST_nodes':count,'numerical_engine_and_hardware_guards_unchanged':True}


def power_recovery_source_qualification(binding):
    design=read(DESIGN);witness=read(POWER_RECOVERY_WITNESS);prior=read(witness['original_source_qualification']);q=read(binding)
    need(binding['path']==str(E/'SOURCE_QUALIFICATION_003.json')
        and q.get('schema_version')=='gx1_native_ta_campaign_operational_recovery_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN
        and q.get('recovery_witness')==POWER_RECOVERY_WITNESS
        and q.get('predecessor_source_qualification')==witness['original_source_qualification']
        and q.get('reused_GPU_proof')==design['previous_recovery'],'POWER_RECOVERY_SOURCE_QUALIFICATION')
    allowed=set(witness['before_source']);extra={'tests/test_native_campaign_resource_recovery_v1.py'};owners=q['source_owners']
    need(set(owners)==set(prior['source_owners'])|extra,'POWER_RECOVERY_EXACT_OWNER_INVENTORY')
    for name,digest in prior['source_owners'].items():
        if name not in allowed:need(owners[name]==digest,'POWER_RECOVERY_UNCHANGED_NUMERICAL_OWNER:'+name)
    for name,digest in owners.items():
        path=REPO/name
        need(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts
            and path.is_file()and not path.is_symlink()and path.resolve()==path and ref(path)['sha256']==digest,'POWER_RECOVERY_CURRENT_OWNER:'+name)
    need(q.get('source_compatibility_bridge')==operational_power_source_bridge(),'POWER_RECOVERY_EXACT_SOURCE_BRIDGE')
    tests=q.get('focused_tests',{});need(type(tests.get('passed'))is int and tests['passed']>0 and tests.get('failed')==0
        and tests.get('exit_code')==0,'POWER_RECOVERY_FOCUSED_TESTS')
    keys={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}
    need(set(q.get('forbidden_attempt_counts',{}))==keys and all(type(v)is int and v==0 for v in q['forbidden_attempt_counts'].values()),'POWER_RECOVERY_METADATA_ONLY')
    for b in tests.get('receipts',[]):need(ref(b['path'])==b,'POWER_RECOVERY_TEST_RECEIPT')
    need(q['development_VAL_manifest']==prior['development_VAL_manifest']==design['development_VAL']['manifest']
        and q['development_VAL_producer']==prior['development_VAL_producer']==design['development_VAL']['producer'],'POWER_RECOVERY_FROZEN_VAL_INPUTS')
    return design,q


def power_guard_checkpoint_evidence(plan_ref,result_ref,terminal_ref,guard_ref,checkpoint_ref):
    """Accept the failed producer's durable LAST, never call the stop a success."""
    import math
    plan=read(plan_ref);result=read(result_ref);terminal=read(terminal_ref);root=Path(plan['output_root'])
    need(plan['role']in('epoch','resume')and plan['campaign_id']==CAMPAIGN and plan['qualification_only']is False
        and result_ref==ref(root/'RESULT.json')and terminal_ref==ref(root/'TERMINAL.json')
        and result['plan']==terminal['plan']==plan_ref and result['claim']==terminal['claim']==ref(root/'CLAIM.json')
        and terminal['result']==result_ref and terminal['status']==result['status']=='FAILED_CONSUMED'
        and type(terminal['exit_code'])is int and terminal['exit_code']==1
        and terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False
        and result['error']=='InterruptedError: CURRENT_TA_CAMPAIGN_SIGNAL_15','POWER_RECOVERY_AUTHENTIC_FAILED_SIGTERM')
    claim=read(result['claim']);need(claim['plan']==plan_ref,'POWER_RECOVERY_CLAIM')
    core.future_cpu_parent_stopped(claim['process_identity'])
    need(set(result['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(v is True for v in result['bookends'].values())
        and type(result['firewall_denied_attempts'])is int and result['firewall_denied_attempts']==0
        and result['test_data_used']is False,'POWER_RECOVERY_CLEAN_BOOKENDS')
    path=Path(guard_ref['path']);need(path.parent==root.parent and path.name.startswith('.'+plan['run_id']+'.guard.')
        and ref(path)==guard_ref and not path.is_symlink(),'POWER_RECOVERY_AUTHENTIC_GUARD')
    lines=path.read_text().splitlines();stops=[x for x in lines if re.search(r'\bevent=stop\b',x)]
    fatals=[x for x in lines if re.search(r'\bevent=fatal\b',x)]
    need(len(stops)==len(fatals)==1,'POWER_RECOVERY_EXACT_POWER_STOP')
    reasons=re.findall(r'\breason=([A-Za-z0-9_]+)',stops[0]);need(len(reasons)==1,'POWER_RECOVERY_EXACT_POWER_STOP')
    reason=reasons[0];telemetry=reason=='telemetry_unavailable'
    message='CUDA telemetry became unavailable'if telemetry else'GPU safety threshold breached: power_draw'
    need(reason in('power_draw','telemetry_unavailable')and 'message='+message+' telemetry_samples='in fatals[0]
        and re.findall(r'\bpid=(\d+)\b',stops[0])==[str(claim['process_identity']['pid'])],'POWER_RECOVERY_EXACT_POWER_STOP')
    def value(name):
        values=re.findall(r'\b'+re.escape(name)+r'=(-?\d+(?:\.\d+)?)\b',fatals[0])
        need(len(values)==1 and math.isfinite(float(values[0])),'POWER_RECOVERY_REQUIRED_SENSOR:'+name)
        return float(values[0])
    limits=plan['execution'];actual={k:value(k)for k in('peak_core_temp_c','peak_memory_temp_c','peak_power_draw_w',
        'peak_memory_used_mib','peak_cpu_temp_c','peak_cpu_package_power_w','min_host_available_bytes','min_host_commit_headroom_bytes','telemetry_samples')}
    # These are historical observed samples, never a claim of current hardware readiness.
    draw_ok=(0<=actual['peak_power_draw_w']<=limits['GPU_draw_stop_W'])if telemetry else actual['peak_power_draw_w']>limits['GPU_draw_stop_W']
    need(actual['telemetry_samples']>0 and draw_ok
        and actual['peak_core_temp_c']<limits['GPU_core_stop_C']and actual['peak_memory_temp_c']<limits['GPU_memory_stop_C']
        and actual['peak_memory_used_mib']*1024**2<limits['cuda_peak_reserved_bytes_max']
        and actual['peak_cpu_temp_c']<limits['CPU_stop_C']and actual['peak_cpu_package_power_w']<limits['CPU_package_stop_W']
        and actual['min_host_available_bytes']>=limits['host_min_available_bytes']
        and actual['min_host_commit_headroom_bytes']>=limits['host_min_commit_headroom_bytes'],'POWER_RECOVERY_OTHER_BOUNDS_HEALTHY')
    from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
    checked=engine.require_campaign_checkpoint_envelope(checkpoint_ref,initial_score=plan['initial_score'],trajectory=plan['metadata']['trajectory'])
    iv_ref=ref(root/'CAMPAIGN_STATE_INVARIANTS.json');iv=read(iv_ref);state=checked['state']
    need(iv['checkpoint_receipts']and iv['checkpoint_receipts'][-1]==checkpoint_ref
        and checked['envelope']['execution_plan']==plan_ref and checked['envelope']['original_plan']==(plan['campaign_binding']or plan_ref)
        and state['campaign_id']==CAMPAIGN and state['qualification_only']is False and state['phase']not in('EARLY_STOP','MAX_EPOCHS')
        and type(iv['counts']['optimizer_steps'])is int and state['global_optimizer_updates']<=plan['starting_cursor']+iv['counts']['optimizer_steps']
        and iv['firewall_denied_attempts']==0,'POWER_RECOVERY_DURABLE_LAST_ONLY')
    need(ref(checked['checkpoint']['path'])==checked['checkpoint'],'POWER_RECOVERY_CHECKPOINT_PT_SHA')
    proofs=[v for v in iv['checkpoint_IO_proofs']if v['receipt']==checkpoint_ref]
    need(len(proofs)==1 and proofs[0]['before']==proofs[0]['after']==checked['envelope']['proof'],'POWER_RECOVERY_DURABLE_FULL10_IO')
    need(all(iv['counts'][k]==0 for k in('normalization_fits','prior_fits','TEST_rows','GC_rows','M1_rows')),'POWER_RECOVERY_FORBIDDEN_COUNTERS')
    evidence={'schema_version':'gx1_campaign_verified_power_stop_checkpoint_v1','status':'FAILED_POWER_GUARD_WITH_RECOVERABLE_LAST',
        'plan':plan_ref,'result':result_ref,'terminal':terminal_ref,'claim':result['claim'],'hardware_guard_log':guard_ref,
        'invariants':iv_ref,'checkpoint':checkpoint_ref,'durable_cursor':state['global_optimizer_updates'],
        'actual_optimizer_updates':plan['starting_cursor']+iv['counts']['optimizer_steps'],
        'actual_segment_optimizer_updates':iv['counts']['optimizer_steps'],'raw_stop_reason':'power_draw','raw_stop_or_fatal':True,
        'raw_failure_preserved':True,'other_observed_bounds_healthy':actual,'future_fresh_preflight_required':True}
    if telemetry:
        evidence.update(schema_version='gx1_campaign_verified_telemetry_stop_checkpoint_v1',status='FAILED_TELEMETRY_GUARD_WITH_RECOVERABLE_LAST',
            raw_stop_reason=reason,telemetry_available_at_stop=False,hardware_accepted=False,recovery_scope='checkpoint_eligibility_only',
            future_fresh_signed_preflight_required=True)
    return evidence


def operational_telemetry_source_bridge():
    """Exact Q3 operational source delta; immutable numerical owners remain Q3."""
    import ast
    witness=read(TELEMETRY_RECOVERY_WITNESS);prior=read(witness['source_qualification'])
    names={SELF,'scripts/gx1_native_ta_campaign_ops.py'};owners={}
    reporting=read(REPORTING_WITNESS);q4=read(reporting['source_qualification']);snapshots=reporting['before_source']
    for name in names|{'scripts/gx1_guarded_trainer_exec.sh'}:
        need(ref(snapshots[name]['path'])==snapshots[name]and snapshots[name]['sha256']==q4['source_owners'][name],'TELEMETRY_RECOVERY_AUTHENTIC_Q4_SNAPSHOT')
    changed={'operational_power_source_bridge','power_guard_checkpoint_evidence','source_qualification',
        'require_reused_gpu_qualification','require_checkpoint','build_campaign_plan'}
    added={'operational_telemetry_source_bridge','telemetry_recovery_source_qualification'}
    def nodes(path):
        result={}
        for n in ast.parse(Path(path).read_text()).body:
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):key=('definition',n.name)
            elif isinstance(n,ast.Assign):key=('assignment',tuple(ast.dump(t,include_attributes=False)for t in n.targets))
            else:key=('other',ast.dump(n,include_attributes=False))
            need(key not in result,'TELEMETRY_RECOVERY_DUPLICATE_SOURCE_NODE');result[key]=n
        return result
    before=witness['before_source'][SELF];old=nodes(before['path']);current=nodes(snapshots[SELF]['path'])
    extra={('definition',n)for n in added}
    extra.add(next(k for k,n in current.items()if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='TELEMETRY_RECOVERY_WITNESS'for t in n.targets)))
    need(set(current)-set(old)==extra and set(old)<=set(current),'TELEMETRY_RECOVERY_EXACT_ADDED_METADATA')
    count=0
    for k,n in old.items():
        if isinstance(n,ast.FunctionDef)and n.name in changed:continue
        need(ast.dump(n,include_attributes=False)==ast.dump(current[k],include_attributes=False),'TELEMETRY_RECOVERY_UNCHANGED_AUTHORITY_AST:'+str(k));count+=1
    for name in sorted(names):
        b=witness['before_source'][name]
        need(ref(b['path'])==b and prior['source_owners'][name]==b['sha256'],'TELEMETRY_RECOVERY_AUTHENTIC_Q3_SOURCE')
        owners[name]={'before_sha256':b['sha256'],'after_sha256':snapshots[name]['sha256']}
    wrapper='scripts/gx1_guarded_trainer_exec.sh';b=witness['before_source'][wrapper]
    need(ref(b['path'])==b and prior['source_owners'][wrapper]==b['sha256'],'TELEMETRY_RECOVERY_AUTHENTIC_WRAPPER_BEFORE')
    raw=Path(b['path']).read_bytes();lines=[line for line in raw.splitlines(keepends=True)if b'--host-resources'in line and b' 2>/dev/null'in line]
    need(len(lines)==1 and lines[0].count(b' 2>/dev/null')==1,'TELEMETRY_RECOVERY_EXACT_STDERR_PROJECTION')
    expected=raw.replace(lines[0],lines[0].replace(b' 2>/dev/null',b'',1),1)
    need(Path(snapshots[wrapper]['path']).read_bytes()==expected,'TELEMETRY_RECOVERY_WRAPPER_ONLY_STDERR_CHANGE')
    owners[wrapper]={'before_sha256':b['sha256'],'after_sha256':snapshots[wrapper]['sha256']}
    return {'schema_version':'gx1_campaign_telemetry_operational_source_bridge_v1','recovery_witness':TELEMETRY_RECOVERY_WITNESS,
        'owners':owners,'permitted_authority_function_changes':sorted(changed),'added_metadata_helpers':sorted(added),
        'unchanged_authority_AST_nodes':count,'numerical_engine_unchanged':True,'historical_power_bridge':operational_power_source_bridge()}


def telemetry_recovery_source_qualification(binding):
    design=read(DESIGN);witness=read(TELEMETRY_RECOVERY_WITNESS);prior=read(witness['source_qualification']);q=read(binding)
    need(binding['path']==str(E/'SOURCE_QUALIFICATION_004.json')
        and q.get('schema_version')=='gx1_native_ta_campaign_telemetry_recovery_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN
        and q.get('recovery_witness')==TELEMETRY_RECOVERY_WITNESS
        and q.get('predecessor_source_qualification')==witness['source_qualification']
        and q.get('reused_GPU_proof')==design['previous_recovery'],'TELEMETRY_RECOVERY_SOURCE_QUALIFICATION')
    allowed={SELF,'scripts/gx1_native_ta_campaign_ops.py','scripts/gx1_guarded_trainer_exec.sh','tests/test_gx1_capped_run_contract.py'}
    extra={'tests/test_native_campaign_telemetry_recovery_v1.py','tests/test_gx1_capped_run_contract.py'};owners=q['source_owners']
    need(set(owners)==set(prior['source_owners'])|extra,'TELEMETRY_RECOVERY_EXACT_OWNER_INVENTORY')
    for name,digest in prior['source_owners'].items():
        if name not in allowed:need(owners[name]==digest,'TELEMETRY_RECOVERY_UNCHANGED_NUMERICAL_OWNER:'+name)
    for name,digest in owners.items():
        path=REPO/name
        need(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts
            and path.is_file()and not path.is_symlink()and path.resolve()==path and ref(path)['sha256']==digest,'TELEMETRY_RECOVERY_CURRENT_OWNER:'+name)
    need(q.get('source_compatibility_bridge')==operational_telemetry_source_bridge(),'TELEMETRY_RECOVERY_EXACT_SOURCE_BRIDGE')
    tests=q.get('focused_tests',{});need(type(tests.get('passed'))is int and tests['passed']>0 and tests.get('failed')==0
        and tests.get('exit_code')==0,'TELEMETRY_RECOVERY_FOCUSED_TESTS')
    keys={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}
    need(set(q.get('forbidden_attempt_counts',{}))==keys and all(type(v)is int and v==0 for v in q['forbidden_attempt_counts'].values()),'TELEMETRY_RECOVERY_METADATA_ONLY')
    for b in tests.get('receipts',[]):need(ref(b['path'])==b,'TELEMETRY_RECOVERY_TEST_RECEIPT')
    need(q['development_VAL_manifest']==prior['development_VAL_manifest']==design['development_VAL']['manifest']
        and q['development_VAL_producer']==prior['development_VAL_producer']==design['development_VAL']['producer'],'TELEMETRY_RECOVERY_FROZEN_VAL_INPUTS')
    return design,q


def operational_reporting_source_bridge():
    """Exact reporting insertions and metadata dispatch; preserve the entire old engine."""
    import ast
    witness=read(REPORTING_WITNESS);prior=read(witness['source_qualification']);snapshots=witness['before_source']
    need(witness['schema_version']=='gx1_accuracy_reporting_controlled_pause_witness_v1'
        and witness['source_qualification']==ref(E/'SOURCE_QUALIFICATION_004.json')
        and set(snapshots)==set(prior['source_owners']),'REPORTING_AUTHENTIC_Q4_INVENTORY')
    for name,b in snapshots.items():
        need(ref(b['path'])==b and b['sha256']==prior['source_owners'][name],'REPORTING_AUTHENTIC_BEFORE:'+name)
    changed={'operational_telemetry_source_bridge','source_qualification','require_reused_gpu_qualification','require_checkpoint','build_campaign_plan'}
    added={'operational_reporting_source_bridge','reporting_source_qualification'}
    def nodes(path):
        result={}
        for n in ast.parse(Path(path).read_text()).body:
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):key=('definition',n.name)
            elif isinstance(n,ast.Assign):key=('assignment',tuple(ast.dump(t,include_attributes=False)for t in n.targets))
            else:key=('other',ast.dump(n,include_attributes=False))
            need(key not in result,'REPORTING_DUPLICATE_SOURCE_NODE');result[key]=n
        return result
    before=nodes(snapshots[SELF]['path']);after=nodes(REPO/SELF)
    extra={('definition',name)for name in added}
    for name in('REPORTING_WITNESS','REPORTING_BLOCKS'):
        extra.add(next(k for k,n in after.items()if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==name for t in n.targets)))
    need(set(after)-set(before)==extra and set(before)<=set(after),'REPORTING_EXACT_METADATA_ADDITIONS')
    count=0
    for key,n in before.items():
        if isinstance(n,ast.FunctionDef)and n.name in changed:continue
        need(ast.dump(n,include_attributes=False)==ast.dump(after[key],include_attributes=False),'REPORTING_UNCHANGED_AUTHORITY_AST:'+str(key));count+=1
    ops='scripts/gx1_native_ta_campaign_ops.py';raw=Path(snapshots[ops]['path']).read_bytes()
    edits=((b"SOURCE_QUALIFICATION_004.json",b"SOURCE_QUALIFICATION_005.json"),
        (b"getattr(r,'TELEMETRY_RECOVERY_WITNESS',None)):",b"getattr(r,'TELEMETRY_RECOVERY_WITNESS',None),getattr(r,'REPORTING_WITNESS',None)):"))
    for old,new in edits:
        need(raw.count(old)==1,'REPORTING_EXACT_OPS_FRAGMENT');raw=raw.replace(old,new,1)
    need((REPO/ops).read_bytes()==raw,'REPORTING_OPS_ONLY_QUALIFIER_AND_BACKUP_ALIAS')
    engine='gx1/audit/native_future_state_m5_side_mean_campaign_engine_v1.py'
    descriptor=read(REPORTING_BLOCKS);raw=(REPO/engine).read_bytes()
    need(descriptor['schema_version']=='gx1_exact_campaign_validation_reporting_blocks_v1'
        and descriptor['projection_byte_exact']is True and descriptor['engine_before_sha256']==snapshots[engine]['sha256']
        and descriptor['engine_after_sha256']==hashlib.sha256(raw).hexdigest()
        and len(descriptor['blocks'])==3,'REPORTING_EXACT_ENGINE_DESCRIPTOR')
    need(raw.count(b'# BEGIN GX1 CONDITIONAL SIDE VAL METRICS 20261130')==raw.count(b'# END GX1 CONDITIONAL SIDE VAL METRICS 20261130')==3,'REPORTING_EXACT_THREE_BLOCKS')
    for index,block in enumerate(descriptor['blocks'],1):
        text=block['text'].encode()
        need(block['index']==index and hashlib.sha256(text).hexdigest()==block['sha256']and raw.count(text)==1,'REPORTING_AUTHENTIC_LITERAL_BLOCK')
        raw=raw.replace(text,b'',1)
    need(raw==Path(snapshots[engine]['path']).read_bytes(),'REPORTING_ENGINE_REVERSE_BYTE_EXACT')
    fixture='tests/test_native_m5_side_mean_campaign_engine_v1.py';raw=Path(snapshots[fixture]['path']).read_bytes()
    edits=((b"truth={'side_up':np.zeros((3,5),np.bool_)}",b"truth={'side_up':np.zeros((3,5),np.bool_),'activity':np.ones((3,5),np.bool_)}"),
        (b"lambda *a,**k:{'side':known}",b"lambda *a,**k:{'side':known,'activity':np.ones((3,5),np.bool_)}"),
        (b"return {'side_logits':logit},None,None",b"return {'side_logits':logit,'activity_logits':logit},None,None"))
    for old,new in edits:
        need(raw.count(old)==1,'REPORTING_EXACT_FIXTURE_FRAGMENT');raw=raw.replace(old,new,1)
    need((REPO/fixture).read_bytes()==raw,'REPORTING_FIXTURE_ONLY_ACTUAL_ACTIVITY_SHAPE')
    historical=operational_telemetry_source_bridge()
    need(historical==prior['source_compatibility_bridge'],'REPORTING_IMMUTABLE_Q4_BRIDGE')
    owners={name:{'before_sha256':snapshots[name]['sha256'],'after_sha256':ref(REPO/name)['sha256']}for name in sorted({SELF,ops,engine,fixture})}
    return {'schema_version':'gx1_campaign_reporting_source_bridge_v1','reporting_witness':REPORTING_WITNESS,
        'reporting_blocks':REPORTING_BLOCKS,'owners':owners,'permitted_authority_function_changes':sorted(changed),
        'added_metadata_helpers':sorted(added),'unchanged_authority_AST_nodes':count,'engine_reporting_blocks':3,
        'engine_reverse_projection_byte_exact':True,'fixture_replacements':3,'historical_telemetry_bridge':historical,
        'ONLINE_function_unchanged':True,'BCE_and_early_stopping_unchanged':True,
        'training_restore_checkpoint_state_and_forward_counts_unchanged':True}


def reporting_source_qualification(binding):
    design=read(DESIGN);witness=read(REPORTING_WITNESS);prior=read(witness['source_qualification']);q=read(binding)
    need(binding['path']==str(E/'SOURCE_QUALIFICATION_005.json')
        and q.get('schema_version')=='gx1_native_ta_campaign_reporting_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN
        and q.get('reporting_witness')==REPORTING_WITNESS and q.get('reporting_blocks')==REPORTING_BLOCKS
        and q.get('predecessor_source_qualification')==witness['source_qualification']
        and q.get('reused_GPU_proof')==design['previous_recovery'],'REPORTING_SOURCE_QUALIFICATION')
    allowed={SELF,'scripts/gx1_native_ta_campaign_ops.py','gx1/audit/native_future_state_m5_side_mean_campaign_engine_v1.py',
        'tests/test_native_m5_side_mean_campaign_engine_v1.py'}
    extra={'tests/test_native_m5_campaign_validation_metrics_v1.py','tests/test_native_campaign_reporting_source_v1.py'}
    owners=q['source_owners'];need(set(owners)==set(prior['source_owners'])|extra,'REPORTING_EXACT_OWNER_INVENTORY')
    for name,digest in prior['source_owners'].items():
        if name not in allowed:need(owners[name]==digest,'REPORTING_UNCHANGED_OWNER:'+name)
    for name,digest in owners.items():
        path=REPO/name
        need(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts
            and path.is_file()and not path.is_symlink()and path.resolve()==path and ref(path)['sha256']==digest,'REPORTING_CURRENT_OWNER:'+name)
    need(q.get('source_compatibility_bridge')==operational_reporting_source_bridge(),'REPORTING_EXACT_SOURCE_BRIDGE')
    tests=q.get('focused_tests',{});need(type(tests.get('passed'))is int and tests['passed']>0 and tests.get('failed')==0
        and tests.get('exit_code')==0 and tests.get('receipts'),'REPORTING_FOCUSED_TESTS')
    keys={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}
    need(set(q.get('forbidden_attempt_counts',{}))==keys and all(type(v)is int and v==0 for v in q['forbidden_attempt_counts'].values()),'REPORTING_METADATA_ONLY')
    for b in tests['receipts']:need(ref(b['path'])==b,'REPORTING_TEST_RECEIPT')
    need(q['development_VAL_manifest']==prior['development_VAL_manifest']==design['development_VAL']['manifest']
        and q['development_VAL_producer']==prior['development_VAL_producer']==design['development_VAL']['producer'],'REPORTING_FROZEN_VAL_INPUTS')
    return design,q


def source_qualification(binding):
    if binding['path']==str(E/'SOURCE_QUALIFICATION_005.json'):return reporting_source_qualification(binding)
    if binding['path']==str(E/'SOURCE_QUALIFICATION_004.json'):return telemetry_recovery_source_qualification(binding)
    if binding['path']==str(E/'SOURCE_QUALIFICATION_003.json'):return power_recovery_source_qualification(binding)
    design=read(DESIGN);q=read(binding);prior=read(design['previous_source_qualification'])
    need(binding['path']==str(E/'SOURCE_QUALIFICATION.json')and q.get('schema_version')=='gx1_native_ta_campaign_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN
        and q.get('predecessor_source_qualification')==design['previous_source_qualification']
        and q.get('reused_GPU_proof')==design['previous_recovery']
        and design['campaign_id']==CAMPAIGN,'CAMPAIGN_SOURCE_QUALIFICATION')
    tests=q.get('focused_tests',{})
    need(type(tests.get('passed'))is int and tests['passed']>0 and tests.get('failed')==0 and tests.get('exit_code')==0,'CAMPAIGN_SOURCE_TESTS')
    owners=q.get('source_owners',{});allowed=set(design['permitted_operational_source_changes'])
    need(type(owners)is dict and set(owners)==set(prior['source_owners'])|set(design['new_source_owners'])
        and set(design['unchanged_numerical_owners'])<=set(owners),'CAMPAIGN_SOURCE_INVENTORY')
    for name,h in prior['source_owners'].items():
        if name not in allowed:need(owners.get(name)==h,'CAMPAIGN_PRIOR_NONOPERATIONAL_OWNER:'+name)
    for name,h in design['unchanged_numerical_owners'].items():need(owners[name]==h,'CAMPAIGN_UNCHANGED_NUMERICAL_OWNER:'+name)
    for name,h in owners.items():
        p=REPO/name
        need(type(name)is str and not Path(name).is_absolute()and '..'not in Path(name).parts
            and p.is_file()and not p.is_symlink()and p.resolve()==p and ref(p)['sha256']==h,'CAMPAIGN_CURRENT_SOURCE:'+name)
    need(q.get('source_compatibility_bridge')==source_compatibility_bridge(design,prior),'CAMPAIGN_EXACT_OPERATIONAL_BRIDGE')
    need(q.get('authority_projection')==campaign_authority_projection(),'CAMPAIGN_EXACT_AUTHORITY_PROJECTION')
    from gx1.contracts import gx1_capped_execution_v1 as guard
    original_design=read(design['reused_input_design'])
    bridge=guard.native_v3_m5_side_mean_campaign_guard_source_bridge({n:b['sha256']for n,b in original_design['source_before'].items()})
    need(q.get('guard_bridge')==bridge,'CAMPAIGN_EXACT_GUARD_BRIDGE')
    projection=read(design['maintenance_source_projection'])
    need(q.get('maintenance_source_projection')==design['maintenance_source_projection']
        and projection['status']=='PASS_EXACT_FOUR_LITERAL_FRAGMENTS_ONLY'
        and projection['installer_reverse_projection_equals_original']is True
        and projection['setup_OOBE_active_reboot_stop_preserved']is True
        and projection['signed_wire_schema_payload_fields_CPU_GPU_RAM_CBS_WU_cert_ports_task_unchanged']is True
        and projection['worker_identity_observations_preserved']is True,'CAMPAIGN_MAINTENANCE_SOURCE_PROJECTION')
    counters=q.get('forbidden_attempt_counts',{})
    expected={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions'}
    need(set(counters)==expected and all(type(x)is int and x==0 for x in counters.values()),'CAMPAIGN_METADATA_ZERO_FORBIDDEN')
    for b in tests.get('receipts',[]):read(b)if Path(b['path']).suffix=='.json'else need(ref(b['path'])==b,'CAMPAIGN_TEST_RECEIPT')
    need(q['development_VAL_producer']==design['development_VAL']['producer']==prior['development_VAL_producer']
        and q['development_VAL_manifest']==design['development_VAL']['manifest']==prior['development_VAL_manifest'],
        'CAMPAIGN_REUSED_VAL_INPUT_BINDINGS')
    materialized=read(q['development_VAL_producer']);v=materialized.get('report',{})
    need(materialized.get('status')=='COMPLETE'and materialized.get('error')is None
        and v.get('status')=='PASS_ACTUAL_CPU_DEVELOPMENT_VAL_MATERIALIZATION'and v.get('rows')==34934
        and v.get('manifest')==q['development_VAL_manifest']and v.get('independent_numpy_truth_checks')is True
        and v.get('frozen_normalization')==design['development_VAL']['TRAIN_frozen_normalization']
        and v.get('frozen_prior')==design['development_VAL']['TRAIN_frozen_prior'],'CAMPAIGN_ACTUAL_VAL_INPUT_QUALIFICATION')
    zero=('CUDA_initializations','GC_read_attempts','M1_read_attempts','PT_checkpoint_decodes','TEST_read_attempts','model_constructions',
        'network_attempts','normalization_fits','optimizer_constructions','prior_fits','unbound_payload_read_attempts')
    need(all(type(materialized['counts'].get(k))is int and materialized['counts'][k]==0 for k in zero),'CAMPAIGN_VAL_NO_FORBIDDEN')
    return design,q


def require_validation_manifest(binding):
    v=read(binding);d=read(DESIGN)
    need(binding==d['development_VAL']['manifest']and v.get('source_design')==d['reused_input_design']
        and v.get('status')=='COMPLETE_DEVELOPMENT_VAL_MATERIALIZATION'and type(v.get('rows'))is int and v['rows']==34934
        and v.get('issue_start_inclusive')=='2026-01-01'and v.get('issue_end_exclusive')=='2026-07-01','CAMPAIGN_EXACT_DEVELOPMENT_VAL')
    for key in('feature_archive','target_arrays','truth_review','normalization','prior'):
        b=v[key];need(type(b)is dict and set(b)=={'path','sha256'}and ref(b['path'])==b,'CAMPAIGN_VAL_AUTHENTIC_INPUT:'+key)
    need(v['normalization']==d['development_VAL']['TRAIN_frozen_normalization']and v['prior']==d['development_VAL']['TRAIN_frozen_prior']
        and v['feature_archive']==d['development_VAL']['feature_archive'],'CAMPAIGN_VAL_TRAIN_FROZEN_REFERENCES')
    return v


def require_reused_gpu_qualification(binding,source_qualification_ref,design,q):
    value=read(binding);previous_proof=read(design['previous_recovery']);old_design=read(design['reused_input_design'])
    reporting=q.get('schema_version')=='gx1_native_ta_campaign_reporting_source_qualification_v1'
    telemetry=q.get('schema_version')=='gx1_native_ta_campaign_telemetry_recovery_source_qualification_v1'
    recovery=telemetry or q.get('schema_version')=='gx1_native_ta_campaign_operational_recovery_source_qualification_v1'
    expected_name='QUALIFICATION_ACCEPTANCE_005.json'if reporting else'QUALIFICATION_ACCEPTANCE_004.json'if telemetry else'QUALIFICATION_ACCEPTANCE_003.json'if recovery else'QUALIFICATION_ACCEPTANCE.json'
    expected_status='PASS_SOURCE_COMPATIBLE_REPORTING_ONLY'if reporting else'PASS_SOURCE_COMPATIBLE_OPERATIONAL_RECOVERY'if recovery else'PASS_SOURCE_COMPATIBLE_FRESH_CAMPAIGN'
    need(binding['path']==str(E/expected_name)and value.get('status')==expected_status
        and value.get('source_design')==DESIGN and value.get('source_qualification')==source_qualification_ref
        and value.get('reused_GPU_proof')==design['previous_recovery']and value.get('campaign_id')==CAMPAIGN
        and (reporting or value.get('numerical_owners_unchanged')is True),'CAMPAIGN_FRESH_SOURCE_COMPATIBILITY_REQUIRED')
    if reporting:need(value.get('reporting_witness')==REPORTING_WITNESS and value.get('trajectory_unchanged')is True
        and value.get('ONLINE_function_unchanged')is True and value.get('BCE_and_early_stopping_unchanged')is True,'REPORTING_UNCHANGED_NUMERICAL_BEHAVIOR')
    need(previous_proof.get('status')=='PASS_CURRENT_TA_CAMPAIGN_RECOVERY'
        and previous_proof.get('source_qualification')==design['previous_source_qualification']
        and previous_proof.get('all10_cold_next_batch_equal')is True
        and previous_proof.get('campaign_control_state_equal')is True
        and design['model_contract']==old_design['model_contract']
        and q['reused_GPU_proof']==design['previous_recovery'],'CAMPAIGN_REUSED_NUMERICAL_GPU_IDENTITY')
    if recovery:need(value.get('recovery_witness')==(TELEMETRY_RECOVERY_WITNESS if telemetry else POWER_RECOVERY_WITNESS)and value.get('trajectory_unchanged')is True,'POWER_RECOVERY_UNCHANGED_TRAJECTORY')
    return value

def require_checkpoint(binding,*,production):
    """Authenticate JSON envelope and producer before any PT decode or model IO."""
    receipt=read(binding)
    need(receipt.get('schema_version')=='gx1_native_m5_campaign_checkpoint_receipt_v1','CAMPAIGN_CHECKPOINT_RECEIPT_SCHEMA')
    # The engine owns this envelope; never infer state from filenames or discover checkpoints.
    generic=read(receipt['generic_receipt']);capsule=read(receipt['campaign_state'])
    from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
    base=read(read(DESIGN)['parent_MAIN_plan'])
    expected_contract=read(ref(E/('CAMPAIGN_CONTRACT.json'if production else'QUALIFICATION_CAMPAIGN_CONTRACT.json')))
    checked=engine.require_campaign_checkpoint_envelope(binding,initial_score=base['initial_score'],trajectory=expected_contract['trajectory'])
    state=engine.require_capsule(capsule)
    checkpoint=generic['checkpoint'];need(ref(checkpoint['path'])==checkpoint,'CAMPAIGN_CHECKPOINT_BYTES')
    need(state['campaign_id']==CAMPAIGN and receipt['campaign_state_sha256']==capsule['contract_sha256']
        and receipt['proof']==generic['proof']and receipt['checkpoint']==checkpoint
        and receipt['phase']==state['phase'],'CAMPAIGN_CHECKPOINT_CAMPAIGN')
    root=Path(checkpoint['path']).parent
    need(root.parent==Path('/home/andre2/GX1_RUNS')and root.name.startswith('NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_')
        and binding['path'].startswith(str(root)+'/'),'CAMPAIGN_CHECKPOINT_PRODUCER_ROOT')
    claim=read(ref(root/'CLAIM.json'));producer=read(claim['plan'])
    need(producer['output_root']==str(root)and producer['campaign']['campaign_id']==CAMPAIGN
        and producer['model_contract']==read(DESIGN)['model_contract']
        and receipt['execution_plan']==claim['plan']and receipt['original_plan']==(producer['campaign_binding']or claim['plan'])
        and producer['metadata']['trajectory']==expected_contract['trajectory'],'CAMPAIGN_CHECKPOINT_PRODUCER')
    core.future_cpu_parent_stopped(claim['process_identity'])
    result=read(ref(root/'RESULT.json'));terminal=read(ref(root/'TERMINAL.json'))
    need(terminal['plan']==result['plan']==claim['plan']and terminal['result']==ref(root/'RESULT.json')
        and terminal.get('remaining_invocations')==0 and terminal.get('relaunch_allowed')is False,'CAMPAIGN_CHECKPOINT_STOPPED_TERMINAL')
    need(set(result.get('bookends',{}))=={'HEAD','boots','inputs','plan','policy','sources'}
        and all(v is True for v in result['bookends'].values())and type(result.get('firewall_denied_attempts'))is int
        and result['firewall_denied_attempts']==0 and result.get('test_data_used')is False,'CAMPAIGN_PARENT_CLEAN_BOOKENDS')
    policy=read(ref(o.POLICY));gate=policy.get(producer['stage'],{})
    need(gate.get('plan')==claim['plan']and type(gate.get('remaining_invocations'))is int and gate['remaining_invocations']==0
        and all(gate.get(k)is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed')),
        'CAMPAIGN_PARENT_EXACT_CLOSED_GATE')
    allowed_sources=(ref(E/'SOURCE_QUALIFICATION.json'),ref(E/'SOURCE_QUALIFICATION_003.json'),ref(E/'SOURCE_QUALIFICATION_004.json'),ref(E/'SOURCE_QUALIFICATION_005.json'))
    need(producer.get('source_qualification')in allowed_sources
        and producer.get('source_owners')==read(producer['source_qualification'])['source_owners'],'CAMPAIGN_PARENT_CURRENT_SOURCE_QUALIFICATION')
    acceptance=read(gate['acceptance'])
    need(acceptance['plan']==claim['plan']and acceptance['claim']==ref(root/'CLAIM.json')
        and acceptance['result']==ref(root/'RESULT.json')and acceptance['terminal']==ref(root/'TERMINAL.json')
        ,'CAMPAIGN_PARENT_ACCEPTANCE')
    if acceptance['hardware']['stop_or_fatal']is True:
        evidence=read(acceptance['resource_guard_checkpoint_evidence'])
        need(production and evidence==power_guard_checkpoint_evidence(claim['plan'],ref(root/'RESULT.json'),ref(root/'TERMINAL.json'),
            acceptance['hardware_guard_log'],binding),'POWER_RECOVERY_PARENT_EVIDENCE')
    else:need(acceptance['hardware']['stop_or_fatal']is False,'CAMPAIGN_PARENT_ACCEPTANCE')
    if producer['role']=='qualification_interrupted':
        signal_ref=ref(E/(producer['run_id']+'_ROOT_SIGTERM.json'));sent=read(signal_ref)
        need(gate['status']=='CLOSED_CONSUMED_EXPECTED_INTERRUPTED'and acceptance['status']=='EXPECTED_INTERRUPTED'
            and terminal['status']==result['status']=='FAILED_CONSUMED'and terminal['exit_code']==1
            and acceptance['hardware']['child_exit_code']==1 and sent['actual_pidfd_SIGTERM']is True
            and sent['claim']==ref(root/'CLAIM.json'),'CAMPAIGN_PARENT_ACTUAL_QUAL_INTERRUPTION')
    elif terminal['status']=='FAILED_CONSUMED':
        need(production and gate['status']=='CLOSED_CONSUMED_FAILED_INTERRUPTED'
            and acceptance['status']=='FAILED_STOPPED_RECOVERABLE_CHECKPOINT','CAMPAIGN_PARENT_ACCEPTED_FAILED_PRODUCER')
    else:
        need(gate['status']=='CLOSED_CONSUMED_COMPLETE'and acceptance['status']=='PASS'
            and terminal['status']=='COMPLETE'and terminal['exit_code']==0 and result['error']is None
            and acceptance['hardware']['accepted']is True,'CAMPAIGN_PARENT_SUCCESSFUL_SEGMENT')
    required=[binding,receipt['generic_receipt'],receipt['campaign_state'],checkpoint,
        claim['plan'],ref(root/'CLAIM.json'),ref(root/'RESULT.json'),ref(root/'TERMINAL.json'),gate['acceptance']]
    if acceptance['hardware']['stop_or_fatal']is True:required.extend([acceptance['resource_guard_checkpoint_evidence'],acceptance['hardware_guard_log']])
    backup=cold.require_backup(gate['final_backup'],required,producer['source_owners'])
    need(backup['run_id']==producer['run_id']and backup['label']=='FINAL','CAMPAIGN_PARENT_SEPARATE_FINAL_BACKUP')
    if production:
        need(producer['role']in('epoch','resume')and producer.get('qualification_only')is False
            and capsule.get('qualification_only')is False,'CAMPAIGN_NEVER_TECHNICAL_INITIALIZER')
        need(capsule.get('phase')not in('EARLY_STOP','MAX_EPOCHS'),'CAMPAIGN_ALREADY_TERMINAL')
        require_registry_parent(policy,binding,receipt['original_plan'])
    else:need(producer.get('qualification_only')is True,'CAMPAIGN_QUAL_PARENT_ONLY')
    need(state['global_optimizer_updates']==receipt['locator']['cursor'],'CAMPAIGN_CHECKPOINT_CURSOR')
    need(generic['proof']['scores']==core.state_sha({'INITIAL':producer['initial_score'],'campaign_state':capsule}),'CAMPAIGN_CHECKPOINT_CONTROL_PROOF')
    return receipt,state,producer


def segment_bounds(role,parent_state=None):
    need(role in ROLES,'CAMPAIGN_ROLE')
    if role.startswith('qualification_'):
        start=0 if role!='qualification_cold'else 1;end=1 if role=='qualification_interrupted'else 2
        return start,end,'BASELINE_VAL_PENDING'if role=='qualification_reference'else'TRAIN'
    start=0 if parent_state is None else parent_state['global_optimizer_updates']
    need(type(start)is int and 0<=start<=30*3694,'CAMPAIGN_GLOBAL_CURSOR')
    phase='BASELINE_VAL_PENDING'if parent_state is None else parent_state['phase']
    if parent_state is not None:
        need(parent_state.get('phase')not in('EARLY_STOP','MAX_EPOCHS'),'CAMPAIGN_TERMINAL_STATE')
        if parent_state['phase']=='VAL_PENDING':
            need(start>0 and start%3694==0,'CAMPAIGN_PENDING_EPOCH_BOUNDARY')
            return start,start,parent_state['phase']
    need(start<30*3694,'CAMPAIGN_MAX_EPOCHS_TRAIN_CLOSED')
    return start,((start//3694)+1)*3694,phase


def campaign_registry(policy):
    registry=policy.get(read(DESIGN)['stage'],{}).get('campaign_registry')
    if registry is None:return None
    need(type(registry)is dict,'CAMPAIGN_REGISTRY_SCHEMA')
    for k in('origin_plan','latest_segment','latest_checkpoint'):
        b=registry.get(k)
        need(type(b)is dict and set(b)=={'path','sha256'}and type(b['path'])is str and Path(b['path']).is_absolute()
            and type(b['sha256'])is str and re.fullmatch('[0-9a-f]{64}',b['sha256'])is not None,'CAMPAIGN_REGISTRY_TYPED_BINDING')
    for k in('completed_epochs','global_optimizer_updates','last_sequence'):
        need(type(registry.get(k))is int,'CAMPAIGN_REGISTRY_TYPED_COUNTER')
    need(0<=registry['completed_epochs']<=30 and 0<=registry['global_optimizer_updates']<=110820
        and 1<=registry['last_sequence']<=999 and registry.get('phase')in('TRAIN','VAL_PENDING','EPOCH_COMPLETE','EARLY_STOP','MAX_EPOCHS'),
        'CAMPAIGN_REGISTRY_LIMITS')
    return registry


def require_registry_parent(policy,parent_ref,producer_origin):
    registry=campaign_registry(policy)
    need(registry is not None and registry['latest_checkpoint']==parent_ref and registry['origin_plan']==producer_origin
        and registry['phase']not in('EARLY_STOP','MAX_EPOCHS'),'CAMPAIGN_ONLY_CURRENT_NONTERMINAL_LAST')


def require_unique_factory(policy,run_id,*,claimed=False):
    """A new segment ID never grants another factory start for this campaign."""
    need(campaign_registry(policy)is None,'CAMPAIGN_FACTORY_ALREADY_INITIALIZED')
    for name,gate in policy.items():
        if not(name.startswith('native_v3_m5_technical_only_campaign_epoch_')and type(gate)is dict and gate.get('role')=='epoch'):continue
        producer=read(gate['plan'])
        if producer.get('campaign',{}).get('campaign_id')!=CAMPAIGN:continue
        path=Path(producer['output_root'])/'CLAIM.json'
        if not path.exists():continue
        need(claimed and producer['run_id']==run_id,'CAMPAIGN_FACTORY_ALREADY_CLAIMED')
        claim=read(ref(path))
        need(claim['plan']==gate['plan']and claim['process_identity']==core.future_cpu_process_identity(),'CAMPAIGN_ONLY_OWN_LIVE_FACTORY_CLAIM')


def build_campaign_plan(role,runtime,source_qualification_ref,validation_manifest,*,run_id,parent_checkpoint=None,qualification_reference=None,_claimed=False):
    design,q=source_qualification(source_qualification_ref);v=require_validation_manifest(validation_manifest)
    need(validation_manifest==q['development_VAL_manifest'],'CAMPAIGN_QUALIFIED_VAL_BINDING')
    need(type(role)is str and role in ROLES and type(run_id)is str,'CAMPAIGN_TYPED_ROLE')
    token={'epoch':'EPOCH','resume':'RESUME','qualification_reference':'QUAL_REFERENCE','qualification_interrupted':'QUAL_INTERRUPTED','qualification_cold':'QUAL_COLD'}[role]
    need(re.fullmatch('NATIVE_V3_M5_TECHNICAL_ONLY_CAMPAIGN_'+token+r'_20261129_[0-9]{3}',run_id)is not None,'CAMPAIGN_EXACT_RUN_ID')
    production=role in('epoch','resume');state=parent=None
    if role=='epoch':require_unique_factory(read(ref(o.POLICY)),run_id,claimed=_claimed)
    if parent_checkpoint is not None:_,state,parent=require_checkpoint(parent_checkpoint,production=production)
    need((parent_checkpoint is None)==(role in('epoch','qualification_reference')),'CAMPAIGN_EXPLICIT_PARENT')
    if role=='qualification_interrupted':need(state['global_optimizer_updates']==0,'CAMPAIGN_SHARED_QUAL_INITIAL')
    if role=='qualification_cold':need(state['global_optimizer_updates']==1,'CAMPAIGN_QUAL_COLD_C1')
    start,end,phase=segment_bounds(role,state)
    base=read(design['parent_MAIN_plan']);plan=copy.deepcopy(base)
    inputs=plan['inputs'];inputs.update(development_VAL_manifest=validation_manifest,development_VAL_targets=v['target_arrays'],development_VAL_truth_review=v['truth_review'])
    if parent_checkpoint is not None:
        receipt=read(parent_checkpoint);inputs['campaign_checkpoint_receipt']=parent_checkpoint
        inputs['checkpoint_receipt']=receipt['generic_receipt'];inputs['checkpoint']=receipt['checkpoint']
        inputs['campaign_state']=receipt['campaign_state']
    qualification=None
    if production:
        reporting=q.get('schema_version')=='gx1_native_ta_campaign_reporting_source_qualification_v1'
        telemetry=q.get('schema_version')=='gx1_native_ta_campaign_telemetry_recovery_source_qualification_v1'
        recovery=telemetry or q.get('schema_version')=='gx1_native_ta_campaign_operational_recovery_source_qualification_v1'
        qa=ref(E/('QUALIFICATION_ACCEPTANCE_005.json'if reporting else'QUALIFICATION_ACCEPTANCE_004.json'if telemetry else'QUALIFICATION_ACCEPTANCE_003.json'if recovery else'QUALIFICATION_ACCEPTANCE.json'));require_reused_gpu_qualification(qa,source_qualification_ref,design,q)
        qualification=qa;inputs['campaign_qualification']=qa
    execution=copy.deepcopy(design['execution'])
    if not production:execution.update(outer_seconds=1800,internal_seconds=1770)
    from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
    reporting=q.get('schema_version')=='gx1_native_ta_campaign_reporting_source_qualification_v1'
    telemetry=q.get('schema_version')=='gx1_native_ta_campaign_telemetry_recovery_source_qualification_v1'
    recovery=telemetry or q.get('schema_version')=='gx1_native_ta_campaign_operational_recovery_source_qualification_v1'
    campaign_binding=ref(E/('CAMPAIGN_CONTRACT_005.json'if reporting else'CAMPAIGN_CONTRACT_004.json'if telemetry else'CAMPAIGN_CONTRACT_003.json'if recovery else'CAMPAIGN_CONTRACT.json'if production else'QUALIFICATION_CAMPAIGN_CONTRACT.json'))
    contract=read(campaign_binding)
    if reporting:
        need(contract['trajectory']==read(ref(E/'CAMPAIGN_CONTRACT.json'))['trajectory'],'REPORTING_EXACT_ORIGINAL_TRAJECTORY')
        inputs['reporting_witness']=REPORTING_WITNESS;inputs['reporting_blocks']=REPORTING_BLOCKS
        inputs['reporting_predecessor_source_qualification']=read(REPORTING_WITNESS)['source_qualification']
    if recovery:
        need(contract['trajectory']==read(ref(E/'CAMPAIGN_CONTRACT.json'))['trajectory'],'POWER_RECOVERY_EXACT_ORIGINAL_TRAJECTORY')
        recovery_witness=TELEMETRY_RECOVERY_WITNESS if telemetry else POWER_RECOVERY_WITNESS
        inputs['operational_recovery_witness']=recovery_witness
        inputs['operational_predecessor_source_qualification']=read(recovery_witness)['source_qualification'if telemetry else'original_source_qualification']
    need(contract['source_design']==DESIGN and contract['source_qualification']==source_qualification_ref
        and contract['qualification_only']is(not production)and contract['validation_manifest']==validation_manifest,'CAMPAIGN_LOGICAL_CONTRACT')
    plan.update(schema_version=SCHEMA,run_id=run_id,stage=run_id.lower(),role=role,lane='campaign',
        output_root=str(Path('/home/andre2/GX1_RUNS')/run_id),source_design=DESIGN,source_qualification=source_qualification_ref,
        source_owners=q['source_owners'],source_commit=runtime['source_commit'],metadata={'runtime':runtime,'target_contract':base['metadata']['target_contract'],'trajectory':contract['trajectory']},
        campaign={'campaign_id':CAMPAIGN,'max_epochs':30,'batches_per_epoch':3694,'TRAIN_rows':354550,'TEST_read_allowed':False,
            'early_stopping':copy.deepcopy(EARLY),'development_VAL':{'start_inclusive':'2026-01-01','end_exclusive':'2026-07-01','rows':34934,'manifest':validation_manifest}},
        starting_cursor=start,ending_cursor=end,resume_phase=phase,execution=execution,
        qualification_only=not production,technical_weights_never_MAIN_initializer=not production,
        parent_campaign_checkpoint=parent_checkpoint,qualification_reference=qualification_reference,
        campaign_qualification=qualification,validation_manifest=validation_manifest,
        canonical_schedule=base['schedule'],initial_score=base['initial_score'],initial_reference=base['initial_reference'],
        initial_state=base['inputs']['technical_only_full_train_own_INITIAL_STATE'],
        parent_MAIN_plan=design['parent_MAIN_plan'],campaign_id=CAMPAIGN,campaign_contract=copy.deepcopy(engine.CONTRACT),
        campaign_binding=read(parent_checkpoint)['original_plan']if parent_checkpoint else None,
        qualification_VAL_rows=16,schedule=contract['trajectory']['schedule'])
    inputs['validation_manifest']=validation_manifest
    inputs['campaign_contract']=campaign_binding
    plan['metadata_input_roles']=sorted(k for k,b in inputs.items()if Path(b['path']).suffix=='.json')
    plan['payload_stat']={k:{'size':Path(inputs[k]['path']).stat().st_size,'mtime_ns':Path(inputs[k]['path']).stat().st_mtime_ns}for k in('feature_archive','target_arrays','development_VAL_targets')+ (('checkpoint',)if 'checkpoint'in inputs else())}
    # Limits bind permissions; actual engine counters are additionally checked at completion.
    plan['limits']=engine.operation_limits(plan)
    plan['execution_profile']='gx1_v3_m5_technical_only_campaign_trainer20g_v1'
    plan['scope']={'TRAIN_rows':354550,'development_VAL_context_rows':plan['limits']['development_VAL_context_rows'],
        'development_VAL_forward_rows':plan['limits']['development_VAL_forward_rows'],'TEST_rows':0,'GC_consumed':False,
        'M1_consumed':False,'external_macro_fields_consumed':0,'native_XAU_D1_technical_fields':4,'max_epochs':30,
        'batches_per_epoch':3694,'segment_optimizer_steps':end-start,'evaluation_population':'development_VAL',
        'qualification_only':not production,'factory_start_never_technical_initializer':True,
        'full_current_epoch_duration_proven':False,'economic_edge_proven':False}
    plan['checkpoint_names']=engine.checkpoint_names(plan)
    plan.pop('checkpoint_cursors',None)
    return plan


def gate_campaign(binding,admitted=False):
    need(type(admitted)is bool,'CAMPAIGN_TYPED_ADMISSION');p=read(binding);production=p['role']in('epoch','resume')
    return {'status':'ADMITTED_EXACT_CURRENT_TA_CAMPAIGN'if admitted else'PREPARED_CLOSED_NOT_ADMITTED',
        'plan':binding,'role':p['role'],'source_design':DESIGN,'source_qualification':p['source_qualification'],
        'execution_authorized':admitted,'training_authorized':admitted,'optimizer_authorized':admitted and p['ending_cursor']>p['starting_cursor'],
        'main_fit_authorized':admitted and production and p['ending_cursor']>p['starting_cursor'],
        'development_VAL_authorized':admitted and production,'remaining_invocations':int(admitted),'relaunch_allowed':False,
        'test_authorized':False,'spending_authorized':False}


def require_current_ta_campaign_metadata(*,plan_path,plan_sha256,admitted=False,_claimed=False):
    need(type(admitted)is bool and type(_claimed)is bool,'CAMPAIGN_TYPED_INSPECTION')
    path=Path(plan_path);binding={'path':str(path),'sha256':plan_sha256};plan=read(binding)
    need(Path.cwd()==REPO and path.parent==REPO/'configs/research'and path.name==plan['run_id']+'.json'
        and path.resolve()==path and not path.is_symlink()and plan['stage']==plan['run_id'].lower()
        and plan['output_root']==str(Path('/home/andre2/GX1_RUNS')/plan['run_id']),'CAMPAIGN_CANONICAL_PATHS')
    root=Path(plan['output_root']);need(not root.is_symlink(),'CAMPAIGN_NO_ROOT_SYMLINK')
    if _claimed:
        need(admitted and root.is_dir(),'CAMPAIGN_CLAIMED_ROOT');claim=read(ref(root/'CLAIM.json'))
        need(claim['plan']==binding and claim['process_identity']==core.future_cpu_process_identity(),'CAMPAIGN_OWN_LIVE_CLAIM')
    else:need(not root.exists(),'CAMPAIGN_FRESH_ROOT')
    rebuilt=build_campaign_plan(plan['role'],plan['metadata']['runtime'],plan['source_qualification'],plan['validation_manifest'],
        run_id=plan['run_id'],parent_checkpoint=plan['parent_campaign_checkpoint'],qualification_reference=plan['qualification_reference'],_claimed=_claimed)
    need(plan==rebuilt and subprocess.check_output(['git','branch','--show-current'],text=True,cwd=REPO).strip()=='work/gx1-current','CAMPAIGN_CANONICAL_PLAN')
    policy_ref=ref(o.POLICY);policy=read(policy_ref);production=plan['role']in('epoch','resume')
    selected=read(DESIGN)['stage'];work=policy.get('current_work',{})
    need(work.get('active_stage')==work.get('current_research_id')==selected,'CAMPAIGN_ACTIVE_SELECTION')
    expected={k:admitted and(i<3 or i<5 and production)for i,k in enumerate(GLOBAL_FLAGS)}
    need(all(policy.get(k)is v for k,v in expected.items()),'CAMPAIGN_GLOBAL_FLAGS')
    for name,g in policy.items():
        if not(name.startswith('native_')and name!=plan['stage']and type(g)is dict):continue
        need(all(k not in g or g[k]is False for k in('execution_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','relaunch_allowed'))
            and('remaining_invocations'not in g or type(g['remaining_invocations'])is int and g['remaining_invocations']==0),'CAMPAIGN_OTHER_ROUTES_CLOSED')
        for lane in g.get('lane_gates',g.get('phase_gates',{})).values():
            need(type(lane)is dict and type(lane.get('remaining_invocations'))is int and lane['remaining_invocations']==0
                and all(lane.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed')),'CAMPAIGN_OTHER_LANES_CLOSED')
    gate=policy.get(plan['stage'],{});expected_gate=gate_campaign(binding,admitted)
    need(type(gate.get('remaining_invocations'))is int and all(gate.get(k)is v if type(v)is bool else gate.get(k)==v for k,v in expected_gate.items()),'CAMPAIGN_EXACT_ONE_USE_GATE')
    snap=E/(plan['run_id']+'_ADMITTED_POLICY.json')
    if admitted:
        need(ref(snap)==policy_ref or ref(snap)['sha256']==policy_ref['sha256'],'CAMPAIGN_SNAPSHOT_FIRST')
        proof=read(gate['preflight']);preflight=proof['preflight']
        need(proof.get('status')=='PASS_METADATA_ONLY'and proof.get('canonical_outer_exit0')is True
            and preflight.get('status')=='PREFLIGHT_CURRENT_TA_CAMPAIGN_METADATA_ONLY'and preflight.get('plan')==binding
            and all(type(preflight.get(k))is int and preflight[k]==0 for k in('models','optimizers','payloads_decoded'))
            and preflight.get('CUDA_initialized')is preflight.get('CLAIM_created')is False,'CAMPAIGN_EXACT_PREFLIGHT')
        for k in('hardware_guard_log','stdio_log','launch_log'):need(ref(proof[k]['path'])==proof[k],'CAMPAIGN_PREFLIGHT_LOG')
        need(proof['hardware']['accepted']is True and proof['hardware']['stop_or_fatal']is False and proof['hardware']['child_exit_code']==0,'CAMPAIGN_PREFLIGHT_HARDWARE')
        required=[binding,DESIGN,plan['source_qualification'],gate['preflight']]+[plan['inputs'][k]for k in plan['metadata_input_roles']]
        backup=cold.require_backup(gate['source_backup'],required,plan['source_owners'])
        need(backup['run_id']==plan['run_id']and backup['label']=='SOURCE','CAMPAIGN_SOURCE_BACKUP')
    else:need(not snap.exists(),'CAMPAIGN_PREFLIGHT_NO_SNAPSHOT')
    for k in plan['metadata_input_roles']:read(plan['inputs'][k])
    for k,s in plan['payload_stat'].items():
        p=Path(plan['inputs'][k]['path']);st=p.stat()
        need(p.resolve()==p and not p.is_symlink()and {'size':st.st_size,'mtime_ns':st.st_mtime_ns}==s,'CAMPAIGN_PAYLOAD_STAT')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(plan['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':plan,'output_root':plan['output_root'],'preflight':not admitted,'policy':policy_ref,'live_runtime':live,'role':plan['role']}


def bookends(plan,binding,policy,live):
    checks={};errors={}
    predicates={'plan':lambda:ref(binding['path'])==binding,'policy':lambda:ref(o.POLICY)==policy,
        'HEAD':lambda:subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==plan['source_commit'],
        'sources':lambda:all(ref(REPO/n)['sha256']==h for n,h in plan['source_owners'].items()),
        'inputs':lambda:all(ref(b['path'])==b for b in plan['inputs'].values()),
        'boots':lambda:core.physical_windows_boot_id()==live['physical_windows_boot_id']and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==live['wsl_boot_id']}
    for k,f in predicates.items():
        try:checks[k]=bool(f())
        except BaseException as exc:checks[k]=False;errors[k]=type(exc).__name__+':'+str(exc)[:1200]
    return checks,errors


def run(plan_path,plan_sha256):
    from gx1.contracts.gx1_capped_execution_v1 import require_native_v3_m5_side_mean_campaign_execution
    from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
    execution=require_native_v3_m5_side_mean_campaign_execution(plan_sha256=plan_sha256)
    observed=require_current_ta_campaign_metadata(plan_path=plan_path,plan_sha256=plan_sha256,admitted=True)
    p=observed['plan_value'];binding=observed['plan'];live=observed['live_runtime'];policy=observed['policy'];root=Path(p['output_root']);root.mkdir(exist_ok=False)
    claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'run_id':p['run_id'],'role':p['role'],'policy_at_claim':policy,
        'execution':execution,'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False})
    began=time.monotonic();report=error=None
    def stop(sig,*_):raise InterruptedError('CURRENT_TA_CAMPAIGN_SIGNAL_'+str(sig))
    handlers={s:signal.getsignal(s)for s in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    for s in handlers:signal.signal(s,stop)
    signal.setitimer(signal.ITIMER_REAL,p['execution']['internal_seconds'])
    try:
        allowed={str(Path(b['path']).resolve())for b in p['inputs'].values()if Path(b['path']).suffix in('.npz','.pt')}
        # Output payloads are finite explicit names supplied by the segment engine.
        allowed.update(str(root/n)for n in engine.checkpoint_names(p))
        sys.addaudithook(lambda event,args:o.development_io_audit(allowed,event,args))
        for b in p['inputs'].values():need(ref(b['path'])==b,'CAMPAIGN_BEFORE_INPUT_SHA')
        from gx1.audit import native_future_state_technical_only_development_val_v1 as validation
        def validator(plan,plan_ref,runtime,path):
            current=require_current_ta_campaign_metadata(plan_path=plan_ref['path'],plan_sha256=plan_ref['sha256'],admitted=True,_claimed=True)
            core.future_cuda_runtime_matches(runtime,current['live_runtime'])
            need(current['plan_value']==plan and str(path)==plan['output_root'],'CAMPAIGN_LIVE_ENGINE_BINDING')
        def checkpoint_event(locator,envelope,state):
            if p['role']=='qualification_interrupted'and locator['cursor']==1:
                o.development_publish(root,'INTERRUPTION_READY.json',{'plan':binding,'claim':claim,'checkpoint':envelope,'locator':locator,'process_identity':core.future_cpu_process_identity()})
                while True:time.sleep(2)
        report=engine.run_segment(p,binding,live,root=root,validation_owner=validation,
            parent_checkpoint=p['inputs'].get('checkpoint'),parent_receipt=p['parent_campaign_checkpoint'],
            binding_validator=validator,checkpoint_event=checkpoint_event)
        need(core.common.firewall_state()['denied_attempts']==0,'CAMPAIGN_ZERO_FIREWALL_DENIALS')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);checks,observations=bookends(p,binding,policy,live);denied=None
        try:denied=core.common.firewall_state()['denied_attempts'];need(denied==0,'CAMPAIGN_ZERO_FIREWALL_DENIALS')
        except BaseException as exc:error=error or type(exc).__name__+':'+str(exc)[:1200]
        error=error or(None if all(checks.values())else'CAMPAIGN_BOOKEND_FAILED')
        result=o.development_publish(root,'RESULT.json',{'status':'COMPLETE_CURRENT_TA_CAMPAIGN_SEGMENT'if error is None else'FAILED_CONSUMED',
            'plan':binding,'claim':claim,'report':report,'error':error,'bookends':checks,'bookend_errors':observations,
            'elapsed_seconds':time.monotonic()-began,'test_data_used':False,'firewall_denied_attempts':denied,'technical_weights_never_MAIN_initializer':p['qualification_only']})
        terminal=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,
            'plan':binding,'claim':claim,'result':result,'remaining_invocations':0,'relaunch_allowed':False})
        for s,h in handlers.items():signal.signal(s,h)
    if error:raise RuntimeError(error)
    return {'result':result,'terminal':terminal}


def main():
    p=argparse.ArgumentParser();p.add_argument(FLAGS[0],required=True);p.add_argument(FLAGS[1],required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    path=a.v3_m5_technical_only_campaign_plan_json;sha=a.v3_m5_technical_only_campaign_plan_sha256
    need(sys.argv[1:]==[FLAGS[0],path,FLAGS[1],sha]+(['--preflight']if a.preflight else[]),'CAMPAIGN_EXACT_CLI')
    if a.preflight:
        from gx1.contracts.gx1_capped_execution_v1 import require_native_v3_m5_side_mean_campaign_execution
        require_native_v3_m5_side_mean_campaign_execution(plan_sha256=sha)
        v=require_current_ta_campaign_metadata(plan_path=path,plan_sha256=sha,admitted=False)
        print(json.dumps({'status':'PREFLIGHT_CURRENT_TA_CAMPAIGN_METADATA_ONLY','plan':v['plan'],'policy':v['policy'],'role':v['role'],
            'models':0,'optimizers':0,'payloads_decoded':0,'CUDA_initialized':False,'CLAIM_created':False}))
    else:print(json.dumps(run(path,sha),sort_keys=True))


if __name__=='__main__':main()
