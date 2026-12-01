"""Exact one-use OOF prefix preparation and qualified F1/F2 campaign authority.

Numerical data/model/step/restore/scoring remain in their existing owners. This
module owns source, ancestry, metadata, admission and immutable lifecycle only.
"""
from pathlib import Path
import argparse,copy,json,re,signal,subprocess,sys,time
import numpy as np
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall
if __name__ == '__main__': install_native_m5_direction_io_firewall()
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as campaign
from gx1.audit import native_future_state_m5_side_mean_campaign_engine_v1 as engine
core=campaign.core; o=campaign.o; cold=campaign.cold; train=engine.train
need=campaign.need; read=o.read; ref=o.ref; REPO=campaign.REPO
RUNS=Path('/home/andre2/GX1_RUNS')
E=RUNS/'GX1_NATIVE_TA_OOF_PREFIX_PREPARATION_20261201_001'
DESIGN={'path':str(E/'SOURCE_DESIGN.json'),'sha256':'1a4391df60196de5230d3ef9beccf2eeaf8ff8aec821a2bd58cb42baec0d749a'}
F2_DESIGN={'path':str(E/'F2_SOURCE_DESIGN.json'),'sha256':'b75709e9f5c81c55720fcf6c002744399867b39b66231d6d92cc8b1ee0f11ce9'}
F2_PREVIOUS_QUALIFICATION={'path':str(E/'SOURCE_QUALIFICATION_002.json'),'sha256':'d189eb62b126ca187eecf23449d4f544463c85715203085a334e24a43dba4288'}
GEN4_DESIGN={'path':str(E/'GEN4_SOURCE_DESIGN.json'),'sha256':'64067a2b505557c361da2c4b11a379a51b2b3760689d680634a9f82f9c0b732d'}
GEN4_PREVIOUS_QUALIFICATION={'path':str(E/'SOURCE_QUALIFICATION_003.json'),'sha256':'7254dbe801d8bb34e5c4dc3385f847f9281d1644af582b0510a717ab70b43dec'}
F1_KINDS=('data','initial','warm','cold','c1','c2','o1','o2')
KINDS=F1_KINDS+('meta','readout')
GLOBAL_FLAGS=campaign.GLOBAL_FLAGS
FLAGS=('--oof-plan-json','--oof-plan-sha256')
COMPLETE='COMPLETE_NATIVE_TA_OOF_PREFIX'
PREFLIGHT='PREFLIGHT_NATIVE_TA_OOF_PREFIX_METADATA_ONLY'
ZERO_TRAPS={'CUDA_initializations','Module_constructions','NPZ_payload_decodes','PT_checkpoint_decodes','model_constructions','optimizer_constructions','calibration_fits'}
GUARDS={'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','scripts/gx1_guarded_trainer_exec.sh'}
NUMERIC={'gx1/audit/native_future_state_training_v1.py','gx1/audit/native_future_state_step_observer_v1.py','gx1/audit/qualify_native_m5_full_gc_direction_v1.py'}
NEW_OWNERS={'gx1/audit/native_future_state_oof_prefix_data_v1.py','tests/test_native_future_state_oof_prefix_data_v1.py',
 'gx1/audit/native_future_state_oof_prefix_mechanics_v1.py','tests/test_native_future_state_oof_prefix_mechanics_v1.py',
 'gx1/models/native_chronological_oof_profile_v1.py','tests/test_native_chronological_oof_profile_v1.py',
 'gx1/audit/native_future_state_oof_campaign_v1.py','tests/test_native_future_state_oof_campaign_v1.py',
 'gx1/audit/native_future_state_oof_campaign_runtime_v1.py','tests/test_native_future_state_oof_campaign_runtime_v1.py',
 'tests/test_native_oof_campaign_execution_guard_v1.py'}
PARENT_KINDS={'initial':('data',),'warm':('initial',),'cold':('warm',),'c1':('cold',),'c2':('c1',),'o1':('c2',),'o2':('o1',),'readout':('o2',)}
AUTHORITY_FLAGS=('execution_authorized','evaluation_authorized','training_authorized','optimizer_authorized','main_fit_authorized','development_VAL_authorized','normalization_fit_authorized','prior_fit_authorized','calibration_fit_authorized','relaunch_allowed')
PROOF_KEYS=('trajectory','position','model_state','optimizer_state','scheduler_state','rng_state','training','optimizer_parameter_names','steps','scores')
OLD_SOURCE_QUALIFICATION={'path':str(E/'SOURCE_QUALIFICATION.json'),'sha256':'f28b10dc6a925f6688c9997ee8a048c98bc81d635fbeffd0414cdd3575c1144e'}
ALLOCATOR_SOURCE_CAPTURE={'path':str(E/'ALLOCATOR_GENERATION_SOURCE_BEFORE.json'),'sha256':'a3ebac24f5d2e6a1e83717b13ee11e66254d5db6c79c68f41057373521940faa'}
ALLOCATOR_CHANGED_OWNERS={'gx1/audit/native_future_state_oof_campaign_runtime_v1.py','gx1/audit/native_future_state_oof_campaign_v1.py',
 'tests/test_native_future_state_oof_campaign_runtime_v1.py','tests/test_native_future_state_oof_campaign_v1.py'}
ALLOCATOR_PARENT_KINDS=('data','initial','warm')
ALLOCATOR_RUNTIME='gx1/audit/native_future_state_oof_campaign_runtime_v1.py'
ALLOCATOR_BLOCKS=(
 "  # BEGIN OOF ALLOCATOR BEFORE SCORE 20261201\n"
 "  allocator_before=train.release_phase_allocator_cache(model,optimizer,label='OOF_'+label+'_BEFORE_SCORE')\n"
 "  # END OOF ALLOCATOR BEFORE SCORE 20261201\n",
 "  # BEGIN OOF ALLOCATOR AFTER SCORE 20261201\n"
 "  allocator_after=train.release_phase_allocator_cache(model,optimizer,label='OOF_'+label+'_AFTER_SCORE')\n"
 "  report['allocator_boundaries']=[allocator_before,allocator_after]\n"
 "  # END OOF ALLOCATOR AFTER SCORE 20261201\n")


def _runtime():
    from gx1.audit import native_future_state_oof_campaign_runtime_v1 as runtime
    return runtime


def role(kind):
    need(type(kind)is str and kind in KINDS,'OOF_KIND')
    return 'producer'if kind=='data'else'calibration_fit'if kind=='meta'else'evaluation'if kind in('initial','readout')else'technical_fit'if kind in('warm','cold')else'scientific_fit'


def design_for_fold(fold_id='F1'):
    need(fold_id is None or type(fold_id)is str and fold_id in('F1','F2','F3','F4'),'OOF_QUALIFIED_FOLD_ONLY')
    return DESIGN if fold_id=='F1'else F2_DESIGN if fold_id=='F2'else GEN4_DESIGN


def run_prefixes(fold_id='F1'):
    design_for_fold(fold_id)
    if fold_id is None:return {'meta':'NATIVE_TA_OOF_META_FIT'}
    prefixes={k:'NATIVE_TA_OOF_'+fold_id+'_'+v for k,v in
        {'initial':'INITIAL','warm':'WARM','cold':'COLD','c1':'C_PASS1','c2':'C_PASS2','o1':'O_PASS1','o2':'O_PASS2'}.items()}
    if fold_id=='F1':prefixes['data']='NATIVE_TA_OOF_PREFIX_DATA'
    if fold_id in('F3','F4'):prefixes['readout']='NATIVE_TA_OOF_'+fold_id+'_READOUT'
    return prefixes


def _design_route(d,fold_id):
    if 'run_prefixes_by_fold'not in d:return d
    result=copy.deepcopy(d)
    result['run_prefixes']=run_prefixes(fold_id);result['fold_id']=fold_id
    if fold_id is not None:
        need(result['run_prefixes']==d['run_prefixes_by_fold'][fold_id],'OOF_GEN4_EXACT_FOLD_PREFIXES')
        result['expected_geometry']=d['expected_geometry_by_fold'][fold_id]
    return result


def execution(kind,fold_id='F1'):
    role(kind);design_for_fold(fold_id)
    need((kind=='meta'and fold_id is None)or(kind in run_prefixes(fold_id)and kind!='meta'),'OOF_EXACT_EXECUTION_ROUTE')
    from gx1.contracts.gx1_capped_execution_v1 import _native_ta_oof_execution
    return _native_ta_oof_execution(kind,fold_id)


def limits(plan):
    role(plan['kind']);return _runtime().limits(plan)


def global_flags(kind,admitted=False):
    need(type(admitted)is bool,'OOF_TYPED_ADMISSION');r=role(kind);result=dict.fromkeys(GLOBAL_FLAGS,False)
    if admitted and r in('technical_fit','scientific_fit'):
        for k in('training_enabled','native_training_enabled','native_launch_authorized'):result[k]=True
        result['full_epoch_training_allowed']=r=='scientific_fit'
    return result


def operational_source_bridge():
    from gx1.audit import native_future_state_oof_prefix_mechanics_v1 as mechanics
    from gx1.contracts.gx1_capped_execution_v1 import native_ta_oof_campaign_source_bridge
    d=read(DESIGN);b=d['before_source'];need(set(b)==GUARDS|NUMERIC,'OOF_EXACT_CHANGED_OWNERS')
    return {'numeric':mechanics.source_bridge({n:b[n]for n in NUMERIC}),
            'guards':native_ta_oof_campaign_source_bridge({n:b[n]['sha256']for n in GUARDS})}


def allocator_generation_bridge(source_owners):
    capture=read(ALLOCATOR_SOURCE_CAPTURE);old=read(OLD_SOURCE_QUALIFICATION)
    need(capture['old_source_qualification']==OLD_SOURCE_QUALIFICATION
        and capture['allowed_parent_kinds']==list(ALLOCATOR_PARENT_KINDS)
        and set(capture['before_source'])==ALLOCATOR_CHANGED_OWNERS,'OOF_ALLOCATOR_BOUND_CAPTURE')
    need(old['schema_version']=='gx1_native_ta_oof_source_qualification_v1'and old['status']=='PASS_SOURCE_ONLY'
        and old['source_design']==DESIGN and type(source_owners)is dict
        and len(source_owners)==len(old['source_owners'])==201
        and set(source_owners)==set(old['source_owners']),'OOF_ALLOCATOR_EXACT_201_INVENTORY')
    changed={n for n,h in source_owners.items()if h!=old['source_owners'][n]}
    need(changed==ALLOCATOR_CHANGED_OWNERS,'OOF_ALLOCATOR_EXACT_FOUR_DELTAS')
    for n,b in capture['before_source'].items():
        need(b['sha256']==old['source_owners'][n]and ref(b['path'])==b,'OOF_ALLOCATOR_AUTHENTIC_BEFORE:'+n)
    runtime=REPO/ALLOCATOR_RUNTIME;raw=runtime.read_bytes();projected=raw
    need(ref(runtime)['sha256']==source_owners[ALLOCATOR_RUNTIME],'OOF_ALLOCATOR_CURRENT_RUNTIME')
    for block in ALLOCATOR_BLOCKS:
        value=block.encode();need(projected.count(value)==1,'OOF_ALLOCATOR_EXACT_BOUNDARY_BLOCK')
        projected=projected.replace(value,b'',1)
    before=capture['before_source'][ALLOCATOR_RUNTIME]
    need(projected==Path(before['path']).read_bytes(),'OOF_ALLOCATOR_RUNTIME_ONLY_BOUNDARY_ADDITION')
    return {'schema_version':'gx1_native_ta_oof_allocator_generation_bridge_v1',
        'old_source_qualification':OLD_SOURCE_QUALIFICATION,'source_capture':ALLOCATOR_SOURCE_CAPTURE,
        'changed_owners':sorted(changed),'unchanged_owner_count':197,'allowed_parent_kinds':list(ALLOCATOR_PARENT_KINDS),
        'runtime_owner':ALLOCATOR_RUNTIME,'runtime_before_sha256':before['sha256'],
        'runtime_after_sha256':source_owners[ALLOCATOR_RUNTIME],'removed_exact_boundary_blocks':2,'runtime_reverse_byte_exact':True}


def parent_source_compatible(parent,qref,q):
    design=q['source_design']
    if design in(F2_DESIGN,GEN4_DESIGN):
        if parent.get('source_design')==design:
            need(parent.get('source_qualification')==qref and parent.get('source_owners')==q['source_owners'],'OOF_F2_PARENT_EXACT_CURRENT_SOURCE')
            return True
        old=read(OLD_SOURCE_QUALIFICATION)
        need(parent.get('kind')=='data'and parent.get('source_design')==DESIGN
            and parent.get('source_qualification')==OLD_SOURCE_QUALIFICATION
            and parent.get('source_owners')==old['source_owners'],'OOF_F2_ONLY_ORIGINAL_DATA_REUSE')
        return True
    need(design==DESIGN and parent.get('source_design')==DESIGN,'OOF_PARENT_SAME_DESIGN')
    if parent.get('source_qualification')==qref and parent.get('source_owners')==q['source_owners']:return True
    need(qref!=OLD_SOURCE_QUALIFICATION and parent.get('kind')in ALLOCATOR_PARENT_KINDS
        and parent.get('source_qualification')==OLD_SOURCE_QUALIFICATION
        and q.get('generation_previous_qualification')==OLD_SOURCE_QUALIFICATION
        and q.get('allocator_generation_bridge')==allocator_generation_bridge(q['source_owners'])
        and parent.get('source_owners')==read(OLD_SOURCE_QUALIFICATION)['source_owners'],'OOF_PARENT_EXACT_ALLOCATOR_COMPATIBILITY')
    return True


def f2_generation_bridge(source_owners):
    d=read(F2_DESIGN);old=read(F2_PREVIOUS_QUALIFICATION)
    changed_allowed={'gx1/audit/native_future_state_oof_campaign_v1.py',
        'gx1/audit/native_future_state_oof_campaign_runtime_v1.py',
        'tests/test_native_future_state_oof_campaign_v1.py',
        'tests/test_native_future_state_oof_campaign_runtime_v1.py',
        'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh',
        'tests/test_native_oof_campaign_execution_guard_v1.py'}
    need(old['status']=='PASS_SOURCE_ONLY'and old['source_design']==DESIGN
        and d['previous_source_qualification']==F2_PREVIOUS_QUALIFICATION
        and set(d['before_source'])==changed_allowed
        and type(source_owners)is dict and len(source_owners)==len(old['source_owners'])==201
        and set(source_owners)==set(old['source_owners']),'OOF_F2_EXACT_SOURCE_INVENTORY')
    changed={n for n,h in source_owners.items()if h!=old['source_owners'][n]}
    need(changed==changed_allowed,'OOF_F2_EXACT_SEVEN_DELTAS')
    for n,b in d['before_source'].items():
        need(b['sha256']==old['source_owners'][n]and ref(b['path'])==b,'OOF_F2_AUTHENTIC_BEFORE:'+n)
    return {'schema_version':'gx1_native_ta_oof_f2_source_generation_bridge_v1',
        'previous_source_qualification':F2_PREVIOUS_QUALIFICATION,'source_design':F2_DESIGN,
        'changed_owners':sorted(changed),'unchanged_owner_count':194,'before_source':d['before_source']}


def _f2_source_qualification(binding,q):
    d=read(F2_DESIGN);old_design=read(DESIGN);path=Path(binding['path'])
    need(path==E/'SOURCE_QUALIFICATION_003.json'and path.resolve()==path and not path.is_symlink()
        and q.get('schema_version')=='gx1_native_ta_oof_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==F2_DESIGN
        and q.get('previous_source_qualification')==F2_PREVIOUS_QUALIFICATION
        and d['fold_id']=='F2'and d['run_prefixes']==run_prefixes('F2')
        and d['expected_geometry']=={'fold_id':'F2','fit_rows':141460,'score_rows':70684,'batches_per_pass':1474,'tail_rows':52,'initial_forwards':553},
        'OOF_F2_BOUND_DESIGN')
    for k in('recipe','architecture','target_contract','procedure'):
        need(d[k]==old_design[k],'OOF_F2_UNCHANGED_NUMERIC_CONTRACT:'+k)
    need(q.get('generation_source_bridge')==f2_generation_bridge(q['source_owners']),'OOF_F2_SOURCE_GENERATION_BRIDGE')
    need(ref(d['source_scope']['path'])==d['source_scope']and ref(d['procedure']['path'])==d['procedure'],'OOF_F2_BOUND_SCOPE_PROCEDURE')
    for n,h in q['source_owners'].items():
        p=REPO/n;need(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts and p.resolve()==p
            and p.is_file()and not p.is_symlink()and ref(p)['sha256']==h,'OOF_F2_CURRENT_SOURCE:'+n)
    t=q['focused_tests'];need(type(t.get('passed'))is int and t['passed']>0 and t.get('failed')==0 and t.get('exit_code')==0 and t.get('receipts'),'OOF_F2_FOCUSED_TESTS')
    for b in t['receipts']:need(ref(b['path'])==b,'OOF_F2_TEST_RECEIPT')
    return d,q



def gen4_generation_bridge(source_owners):
    d=read(GEN4_DESIGN);old=read(GEN4_PREVIOUS_QUALIFICATION)
    allowed={'gx1/audit/native_future_state_oof_campaign_v1.py','gx1/audit/native_future_state_oof_campaign_runtime_v1.py',
        'tests/test_native_future_state_oof_campaign_v1.py','tests/test_native_future_state_oof_campaign_runtime_v1.py',
        'gx1/contracts/gx1_capped_execution_v1.py','scripts/gx1_capped_run.sh','tests/test_native_oof_campaign_execution_guard_v1.py'}
    need(old['status']=='PASS_SOURCE_ONLY'and old['source_design']==F2_DESIGN
        and d['previous_source_qualification']==GEN4_PREVIOUS_QUALIFICATION and set(d['before_source'])==allowed
        and type(source_owners)is dict and len(source_owners)==len(old['source_owners'])==201
        and set(source_owners)==set(old['source_owners']),'OOF_GEN4_EXACT_201_INVENTORY')
    changed={n for n,h in source_owners.items()if h!=old['source_owners'][n]}
    need(changed==allowed,'OOF_GEN4_EXACT_SEVEN_DELTAS')
    for n,b in d['before_source'].items():
        need(b['sha256']==old['source_owners'][n]and ref(b['path'])==b,'OOF_GEN4_AUTHENTIC_BEFORE:'+n)
    return {'schema_version':'gx1_native_ta_oof_gen4_source_generation_bridge_v1',
        'previous_source_qualification':GEN4_PREVIOUS_QUALIFICATION,'source_design':GEN4_DESIGN,
        'changed_owners':sorted(changed),'unchanged_owner_count':194,'before_source':d['before_source']}


def _gen4_source_qualification(binding,q):
    from gx1.models import native_chronological_oof_profile_v1 as profile
    d=read(GEN4_DESIGN);previous=read(F2_DESIGN);path=Path(binding['path'])
    need(path==E/'SOURCE_QUALIFICATION_004.json'and path.resolve()==path and not path.is_symlink()
        and q.get('schema_version')=='gx1_native_ta_oof_source_qualification_v1'and q.get('status')=='PASS_SOURCE_ONLY'
        and q.get('source_design')==GEN4_DESIGN and q.get('previous_source_qualification')==GEN4_PREVIOUS_QUALIFICATION
        and d['run_prefixes_by_fold']=={f:run_prefixes(f)for f in('F3','F4')}
        and d['meta_run_prefix']==run_prefixes(None)['meta']and d['meta_run_id']=='NATIVE_TA_OOF_META_FIT_20261201_001'
        and d['meta_model_contract']==profile.model_contract(),'OOF_GEN4_BOUND_DESIGN')
    for key in('recipe','architecture','target_contract','procedure'):
        need(d[key]==previous[key],'OOF_GEN4_UNCHANGED_NUMERIC_CONTRACT:'+key)
    need(q.get('generation_source_bridge')==gen4_generation_bridge(q['source_owners']),'OOF_GEN4_SOURCE_BRIDGE')
    for b in(d['source_scope'],d['procedure']):need(ref(b['path'])==b,'OOF_GEN4_BOUND_SCOPE_PROCEDURE')
    for n,h in q['source_owners'].items():
        p=REPO/n;need(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts
            and p.resolve()==p and p.is_file()and not p.is_symlink()and ref(p)['sha256']==h,'OOF_GEN4_CURRENT_SOURCE:'+n)
    t=q['focused_tests'];need(type(t.get('passed'))is int and t['passed']>0 and t.get('failed')==0 and t.get('exit_code')==0 and t.get('receipts'),'OOF_GEN4_FOCUSED_TESTS')
    for b in t['receipts']:need(ref(b['path'])==b,'OOF_GEN4_TEST_RECEIPT')
    return d,q


def source_qualification(binding):
    q=read(binding)
    if q.get('source_design')==GEN4_DESIGN:return _gen4_source_qualification(binding,q)
    if q.get('source_design')==F2_DESIGN:return _f2_source_qualification(binding,q)
    d=read(DESIGN);prior=read(d['previous_source_qualification'])
    path=Path(binding['path']);suffix=re.fullmatch(r'SOURCE_QUALIFICATION(?:_([0-9]{3}))?\.json',path.name)
    need(path.parent==E and path.resolve()==path and not path.is_symlink()and suffix is not None
        and(suffix.group(1)is None or int(suffix.group(1))>0)and q.get('schema_version')=='gx1_native_ta_oof_source_qualification_v1'
        and q.get('status')=='PASS_SOURCE_ONLY'and q.get('source_design')==DESIGN
        and q.get('previous_source_qualification')==d['previous_source_qualification'],'OOF_SOURCE_QUALIFICATION')
    need(len(prior['source_owners'])==190 and len(q['source_owners'])==201
        and set(q['source_owners'])==set(prior['source_owners'])|NEW_OWNERS,'OOF_EXACT_201_SOURCE_OWNERS')
    need(set(d['before_source'])==NUMERIC|GUARDS,'OOF_SIX_CHANGED_OWNERS')
    for n,h in prior['source_owners'].items():
        if n in d['before_source']:need(d['before_source'][n]['sha256']==h and ref(d['before_source'][n]['path'])==d['before_source'][n],'OOF_AUTHENTIC_BEFORE')
        else:need(q['source_owners'][n]==h,'OOF_UNCHANGED_SOURCE:'+n)
    for n,h in q['source_owners'].items():
        p=REPO/n;need(type(n)is str and not Path(n).is_absolute()and '..'not in Path(n).parts and p.resolve()==p and p.is_file()and not p.is_symlink()and ref(p)['sha256']==h,'OOF_CURRENT_SOURCE:'+n)
    need(q['operational_source_bridge']==operational_source_bridge(),'OOF_EXACT_SOURCE_BRIDGE')
    if path.name!='SOURCE_QUALIFICATION.json':
        need(q.get('generation_previous_qualification')==OLD_SOURCE_QUALIFICATION
            and q.get('allocator_generation_bridge')==allocator_generation_bridge(q['source_owners']),'OOF_CURRENT_ALLOCATOR_GENERATION_BRIDGE')
    t=q['focused_tests'];need(type(t.get('passed'))is int and t['passed']>0 and t.get('failed')==0 and t.get('exit_code')==0 and t.get('receipts'),'OOF_FOCUSED_TESTS')
    for b in t['receipts']:need(ref(b['path'])==b,'OOF_TEST_RECEIPT')
    return d,q


def _run_id(d,kind,name):
    role(kind);need(kind in d['run_prefixes'],'OOF_FOLD_KIND');prefix=d['run_prefixes'][kind]+'_'+d['run_date']+'_'
    name=prefix+('%03d'%d['first_sequence'])if name is None else name
    need(type(name)is str and re.fullmatch(re.escape(prefix)+r'[0-9]{3}',name)is not None and int(name[-3:])>=d['first_sequence']>0,'OOF_EXACT_RUN_ID')
    if kind=='meta':need(name==d['meta_run_id'],'OOF_EXACT_META_RUN_ID')
    return name


def run_name(kind, sequence=1,fold_id='F1'):
    d=_design_route(read(design_for_fold(fold_id)),fold_id);need(kind in d['run_prefixes'],'OOF_FOLD_KIND')
    need(type(sequence)is int and d['first_sequence']<=sequence<=999,'OOF_TYPED_SEQUENCE')
    return _run_id(d,kind,d['run_prefixes'][kind]+'_'+d['run_date']+'_'+('%03d'%sequence))


def fold_for_run_id(name):
    need(type(name)is str,'OOF_TYPED_RUN_ID')
    if name.startswith('NATIVE_TA_OOF_META_FIT_'):return None
    found=re.match(r'NATIVE_TA_OOF_(F[0-9]+)_',name)
    if found:
        need(found.group(1)in('F1','F2','F3','F4'),'OOF_QUALIFIED_FOLD_ONLY');return found.group(1)
    return 'F1'


def design_for_run_id(name):
    return design_for_fold(fold_for_run_id(name))


def kind_for_run_id(name):
    d=_design_route(read(design_for_run_id(name)),fold_for_run_id(name));need(type(name)is str,'OOF_TYPED_RUN_ID')
    matches=[k for k in d['run_prefixes'] if re.fullmatch(re.escape(d['run_prefixes'][k]+'_'+d['run_date']+'_')+r'[0-9]{3}',name)]
    need(len(matches)==1,'OOF_DECLARED_RUN_ID');_run_id(d,matches[0],name);return matches[0]


def _reject_completed_kind(kind, name,design_ref=None):
    design_ref=DESIGN if design_ref is None else design_ref
    policy=read(ref(o.POLICY));candidate=str(REPO/'configs/research'/(name+'.json'))
    for g in policy.values():
        if type(g)is dict and g.get('kind')==kind and g.get('source_design')==design_ref and g.get('status')=='CLOSED_CONSUMED_COMPLETE'and fold_for_run_id(Path(g['plan']['path']).stem)==fold_for_run_id(name):
            need(g.get('plan',{}).get('path')==candidate,'OOF_COMPLETED_KIND_REUSE_NOT_RETRAIN')


def _checkpoint_refs(binding):
    receipt=read(binding);need(type(receipt.get('checkpoint'))is dict and set(receipt['checkpoint'])=={'path','sha256'}
        and type(receipt.get('proof'))is dict and set(receipt['proof'])==set(PROOF_KEYS)
        and all(type(v)is str and re.fullmatch('[0-9a-f]{64}',v)is not None for v in receipt['proof'].values()),'OOF_CHECKPOINT_METADATA')
    return receipt


def _closed_parent(binding,allowed,qref,q):
    r=read(binding);p=read(r['plan']);root=Path(p['output_root']);kind=p['kind']
    need(kind in allowed and parent_source_compatible(p,qref,q)and binding==ref(root/'RESULT.json')
        and p['run_id']==root.name and root.parent==RUNS,'OOF_PARENT_SOURCE_KIND_ROOT')
    claimref=ref(root/'CLAIM.json');terminalref=ref(root/'TERMINAL.json');claim=read(claimref);terminal=read(terminalref)
    need(r['status']==COMPLETE and r['kind']==kind and r['error']is None
        and claim['plan']==r['plan']==terminal['plan']and r['claim']==terminal['claim']==claimref
        and terminal['result']==binding and terminal['status']=='COMPLETE'and type(terminal['exit_code'])is int and terminal['exit_code']==0
        and terminal['remaining_invocations']==0 and terminal['relaunch_allowed']is False
        and set(r['bookends'])=={'HEAD','boots','inputs','plan','policy','sources'}and all(x is True for x in r['bookends'].values())
        and type(r['firewall_denied_attempts'])is int and r['firewall_denied_attempts']==0 and r['test_data_used']is False
        and r.get('forbidden_attempts')=={}and r['counts']==p['limits']==r['report']['counts']
        and all(type(v)is int for v in r['counts'].values()),'OOF_PARENT_COMPLETE')
    core.future_cpu_parent_stopped(claim['process_identity'])
    policy=read(ref(o.POLICY));g=policy[p['stage']]
    need(g['status']=='CLOSED_CONSUMED_COMPLETE'and g['plan']==r['plan']and type(g['remaining_invocations'])is int and g['remaining_invocations']==0
        and all(k not in g or g[k]is False for k in AUTHORITY_FLAGS),'OOF_PARENT_CLOSED_GATE')
    a=read(g['acceptance']);need(a['status']=='PASS'and a['plan']==r['plan']and a['claim']==claimref and a['result']==binding and a['terminal']==terminalref
        and a['hardware']['accepted']is True and a['hardware']['stop_or_fatal']is False,'OOF_PARENT_ACCEPTED')
    refs={'plan':r['plan'],'claim':claimref,'result':binding,'terminal':terminalref,'acceptance':g['acceptance'],'physical_FINAL':g['final_backup']}
    required=[v for k,v in refs.items()if k!='physical_FINAL'];report=r['report']
    if kind=='data':
        from gx1.audit import native_future_state_oof_prefix_data_v1 as data
        need(set(report['folds'])=={'F1','F2','F3','F4'},'OOF_FOUR_PREFIXES')
        for f,b in report['folds'].items():
            checked=data.metadata(b);m=checked['manifest_value'];need(m['fold_id']==f,'OOF_PREFIX_IDENTITY')
            required.extend([b,m['normalization'],m['prior'],m['input_binding_ref']])
            for pop in('fit','score'):required.extend([m[pop]['certificate'],m[pop]['arrays']])
    elif kind in('meta','readout'):
        required.extend(report[k]for k in(('training_manifest','calibration_model','meta_seal')if kind=='meta'else('profile_report','prediction_context')))
    else:
        for key in('initial_reference','initial_score','initial_logits','postfit_score','postfit_logits','OOF_score','OOF_logits'):
            if key in report:required.append(report[key])
        for name,b in report['checkpoint_receipts'].items():
            receipt=_checkpoint_refs(b);need(Path(receipt['checkpoint']['path']).name==name,'OOF_CHECKPOINT_NAME')
            required.extend([b,receipt['checkpoint']])
    backup=cold.require_backup(g['final_backup'],required,p['source_owners'])
    need(backup['run_id']==p['run_id']and backup['label']=='FINAL','OOF_PARENT_PHYSICAL_FINAL')
    return {'plan':p,'plan_ref':r['plan'],'result':r,'result_ref':binding,'refs':refs}


def _ancestors(parent,kind,qref,q):
    if kind in('data','meta'):need(parent is None,'OOF_DATA_NO_PARENT');return {},None
    need(type(parent)is dict and set(parent)=={'path','sha256'},'OOF_REQUIRED_PARENT')
    checked=_closed_parent(parent,PARENT_KINDS[kind],qref,q);ancestors=dict(checked['plan'].get('ancestors',{}));ancestors[checked['plan']['kind']]=parent
    return ancestors,checked


def _fold_metadata(binding):
    from gx1.audit import native_future_state_oof_prefix_data_v1 as data
    return data.metadata(binding)


def _model_contract(metadata,d):
    from gx1.contracts.market_state_ta_integrated_model_v1 import native_future_state_model_contract
    m=metadata['manifest_value']
    return native_future_state_model_contract(m['input_binding'],architecture=d['architecture'],train_prior=metadata['prior'],
        target_contract=d['target_contract'],backbone_gradient_policy=None,training_objective='M5_side_mean')


def _trajectory(p,q):
    canonical=p['canonical_schedule'];order=p['batch_order'];kind=p['kind'];m=p['fold_metadata']['manifest_value']
    if kind in('warm','cold'):
        support=canonical['known_activity_by_batch'];flags=[support[i]>0 for i in order]
        schedule=train.seal({'schema_version':'gx1_native_ta_oof_technical_three_batch_schedule_v1',
            'rows':m['fit']['rows'],'passes':2,'batch_rows':96,'batches_per_pass':2,'logical_batches':3,
            'source_rows_sha256':m['fit']['source_rows_sha256'],'issue_ns_sha256':m['fit']['issue_ns_sha256'],
            'batch_source_rows_sha256':[canonical['batch_source_rows_sha256'][i]for i in order],
            'batch_issue_ns_sha256':[canonical['batch_issue_ns_sha256'][i]for i in order],
            'known_activity_by_batch':[support[i]for i in order],'update_flags':flags,'optimizer_updates':sum(flags),
            'skipped_batches':len(flags)-sum(flags),'shuffle':False,'drop_last':False,
            'technical_selected_batches_not_scientific_pass':True,'canonical_schedule_sha256':canonical['contract_sha256']})
    else:
        value={k:v for k,v in canonical.items()if k!='contract_sha256'}
        if order:
            flags=[canonical['known_activity_by_batch'][i]>0 for i in order]
            value.update(update_flags=flags,optimizer_updates=sum(flags),skipped_batches=len(flags)-sum(flags),shuffle=kind.startswith('o'))
        schedule=train.seal(value)
    return train.seal({'schema_version':'gx1_native_ta_oof_'+p.get('fold_id','F1').lower()+'_training_trajectory_v1','fold_manifest':p['fold_manifest'],
        'model_contract':p['model_contract'],'target_contract':p['metadata']['target_contract'],'architecture':p['architecture'],
        'recipe':p['recipe'],'schedule':schedule,'canonical_schedule':canonical,'batch_order':order,
        'runtime_compatibility':{k:p['metadata']['runtime'][k]for k in('library_versions','gpu')},
        'numeric_source_owners':{k:v for k,v in q['source_owners'].items()if k not in GUARDS},
        'initial_reference':p.get('initial_reference'),'training_objective':'M5_side_mean','qualification_only':kind in('initial','warm','cold')})



def historical_oof_producer(binding,fold_id,branch,procedure_ref):
    """Original closed raw-OOF provenance only; never an NN initializer."""
    from gx1.models import native_chronological_oof_profile_v1 as profile
    raw=read(binding);plan=read(raw['plan']);kind='c2'if branch=='C'else'o2'
    need(branch in('C','O')and plan['kind']==kind,'OOF_RAW_PRODUCER_BRANCH')
    original_q=read(plan['source_qualification'])
    closed=_closed_parent(binding,(kind,),plan['source_qualification'],original_q)
    checked=_fold_metadata(plan['fold_manifest']);m=checked['manifest_value'];report=raw['report']
    score=read(report['OOF_score']);receipt=_checkpoint_refs(report['last_checkpoint']);factory=read(report['initial_reference'])
    n=m['fit']['geometry']['schedule']['batches_per_pass']
    need(m['fold_id']==fold_id and plan['starting_cursor']==n and plan['ending_cursor']==2*n
        and receipt['logical_cursor']==receipt['optimizer_updates']==2*n
        and report['last_checkpoint']==report['checkpoint_receipts']['PASS2_COMPLETE.pt']
        and report['OOF_logits']==score['logits']and score['fold_manifest']==plan['fold_manifest']
        and score['population_role']=='SCORE'and score['initial']is False
        and score['rows']==m['score']['rows']and score['truth_sha256']==m['score']['truth_sha256']
        and score['issue_ns_sha256']==m['score']['issue_ns_sha256']and score['source_rows_sha256']==m['score']['source_rows_sha256']
        and score['prior_contract_sha256']==checked['prior']['contract_sha256']
        and score['model_contract_sha256']==plan['model_contract']['contract_sha256']
        and factory['fit_manifest']==plan['fold_manifest']and factory['initial_score']==report['initial_score']
        and factory['model_contract_sha256']==plan['model_contract']['contract_sha256'],'OOF_AUTHENTIC_RAW_ENDPOINT')
    proc=read(procedure_ref)
    need(plan['recipe']==proc['recipe']and plan['architecture']==proc['architecture']
        and plan['metadata']['target_contract']==proc['target_contract'],'OOF_RAW_FIXED_PROCEDURE')
    fitkeys=('lower_ns','upper_ns','rows','max_issue_ns','max_validity_ns','issue_ns_sha256','source_rows_sha256','all_TF_maturity_sha256')
    scorekeys=('lower_ns','upper_ns','rows','issue_ns_sha256','source_rows_sha256','target_start_ns_sha256',
        'side_mask_sha256','activity_mask_sha256','side_up_sha256','activity_sha256')
    desc={'fold_id':fold_id,'branch':branch,'procedure':procedure_ref,
        'fit':{k:m['fit'][k]for k in fitkeys},'score':{k:m['score'][k]for k in scorekeys},
        'normalization':m['normalization'],'prior':m['prior'],'input_binding':m['input_binding_ref'],
        'factory_INITIAL':report['initial_reference'],'checkpoint':receipt['checkpoint'],
        'producer_plan':raw['plan'],'result':binding,'terminal':closed['refs']['terminal'],
        'acceptance':closed['refs']['acceptance'],'physical_FINAL':closed['refs']['physical_FINAL'],
        'source_qualification':plan['source_qualification'],'raw_archive':report['OOF_logits'],
        'logit_sha256':score['output_sha256'],'meta_seal':plan.get('meta_seal')}
    profile._producer(desc)
    return {'descriptor':desc,'closed':closed,'fold_metadata':checked,'score':score}


def canonical_meta_training_manifest():
    from gx1.models import native_chronological_oof_profile_v1 as profile
    d=read(GEN4_DESIGN);pairs=[]
    need(d['meta_model_contract']==profile.model_contract()and set(d['meta_producers'])=={'F1','F2'},'OOF_EXACT_META_METHOD')
    for fold in('F1','F2'):
        capacity=read(d['meta_capacity_reviews'][fold])
        need(capacity['both_branches_capacity_pass']is True,'OOF_META_REQUIRES_CAPACITY_'+fold)
        need(set(d['meta_producers'][fold])=={'C','O'},'OOF_EXACT_PAIRED_META_PRODUCERS')
        producers={branch:historical_oof_producer(d['meta_producers'][fold][branch],fold,branch,d['procedure'])for branch in('C','O')}
        pairs.append(profile.make_pair(control=producers['C']['descriptor'],candidate=producers['O']['descriptor']))
    return profile.make_training_manifest(procedure_ref=d['procedure'],pairs=pairs)


def _metadata_inputs_for_producer(prefix,producer):
    desc=producer['descriptor'];m=producer['fold_metadata']['manifest_value'];report=producer['closed']['result']['report']
    values={k:v for k,v in producer['closed']['refs'].items()}
    values.update(fold_manifest=producer['closed']['plan']['fold_manifest'],normalization=m['normalization'],prior=m['prior'],
        input_binding=m['input_binding_ref'],factory_INITIAL=desc['factory_INITIAL'],checkpoint_receipt=report['last_checkpoint'],
        OOF_score=report['OOF_score'],raw_archive=desc['raw_archive'],score_targets=m['score']['arrays'],
        score_certificate=m['score']['certificate'],producer_source_qualification=desc['source_qualification'])
    return {prefix+'_'+k:v for k,v in values.items()}


def build_meta_metadata(plan,d,q):
    manifest_ref=ref(E/'OOF_TRAINING_MANIFEST.json');manifest=read(manifest_ref)
    need(manifest==canonical_meta_training_manifest(),'OOF_CANONICAL_META_TRAINING_MANIFEST')
    # No feature cache, FIT arrays or PT input is admitted to this CPU route.
    keep={k:v for k,v in plan['inputs'].items()if k in('source_scope','source_design','source_qualification','procedure','generation_previous_qualification')or k.startswith('fold_generation_before_')}
    keep['training_manifest']=manifest_ref
    for fold in('F1','F2'):
        keep[fold+'_capacity_review']=d['meta_capacity_reviews'][fold]
        for branch in('C','O'):
            producer=historical_oof_producer(d['meta_producers'][fold][branch],fold,branch,d['procedure'])
            keep.update(_metadata_inputs_for_producer(fold+'_'+branch,producer))
    plan.update(inputs=keep,training_manifest=manifest_ref,meta_model_contract=d['meta_model_contract'],
        calibration_fit_authorized=True)
    return plan


def _closed_meta(d,qref,q):
    policy=read(ref(o.POLICY));gate=policy[d['meta_run_id'].lower()]
    need(gate['kind']=='meta'and gate['status']=='CLOSED_CONSUMED_COMPLETE','OOF_META_COMPLETE_BEFORE_LATER_PRODUCER')
    acceptance=read(gate['acceptance']);closed=_closed_parent(acceptance['result'],('meta',),qref,q)
    plan=closed['plan'];report=closed['result']['report'];seal=read(report['meta_seal']);model=read(report['calibration_model'])
    from gx1.models import native_chronological_oof_profile_v1 as profile
    profile._parameters(model)
    need(plan['run_id']==d['meta_run_id']and plan['training_manifest']==report['training_manifest']
        and read(report['training_manifest'])==canonical_meta_training_manifest()
        and seal['schema_version']=='gx1_native_ta_oof_meta_seal_v1'
        and seal['training_manifest']==report['training_manifest']and seal['calibration_model']==report['calibration_model']
        and seal['calibration_model_sha256']==model['model_sha256']and seal['source_plan']==closed['plan_ref']
        and seal['parameter_count']==35 and model['fit']['status']=='CONVERGED_OOF_META_TRAIN_ONLY'
        and seal['fit_fold_ids']==['F1','F2']and seal['later_fold_ids']==['F3','F4'],'OOF_AUTHENTIC_SEALED_META')
    return closed


def build_readout_metadata(plan,d,q,previous):
    need(previous is not None and previous['plan']['kind']=='o2','OOF_READOUT_OWN_O2_PARENT')
    fold=plan['fold_id'];need(fold in('F3','F4')and previous['plan']['fold_id']==fold,'OOF_READOUT_OWN_LATER_FOLD')
    c2=previous['plan']['ancestors']['c2'];o2=previous['result_ref']
    producers={b:historical_oof_producer(r,fold,b,d['procedure'])for b,r in(('C',c2),('O',o2))}
    from gx1.models import native_chronological_oof_profile_v1 as profile
    pair=profile.make_pair(control=producers['C']['descriptor'],candidate=producers['O']['descriptor'])
    need(pair['control']['meta_seal']==pair['candidate']['meta_seal']==plan['meta_seal'],'OOF_READOUT_SAME_PREBOUND_META')
    model=read(plan['inputs']['meta_model'])
    context=profile.make_prediction_context(training_manifest_ref=plan['inputs']['meta_training_manifest'],
        meta_seal_ref=plan['meta_seal'],calibration_model_sha256=model['model_sha256'],pair=pair)
    keep={k:v for k,v in plan['inputs'].items()if k in('source_scope','source_design','source_qualification','procedure','generation_previous_qualification')
        or k.startswith(('meta_','fold_generation_before_'))}
    for branch,producer in producers.items():keep.update(_metadata_inputs_for_producer(fold+'_'+branch,producer))
    plan.update(inputs=keep,prediction_pair=pair,prediction_context=context,
        fold_manifest=producers['O']['closed']['plan']['fold_manifest'],fold_metadata=producers['O']['fold_metadata'])
    return plan


def build_plan(runtime,source_qualification_ref,kind,run_id=None,parent=None):
    role(kind);d,q=source_qualification(source_qualification_ref);design_ref=q['source_design']
    fold_id=fold_for_run_id(run_id)if design_ref==GEN4_DESIGN and run_id is not None else None if kind=='meta'else'F1'if design_ref==DESIGN else d['fold_id']
    d=_design_route(d,fold_id)
    need(design_ref==design_for_fold(fold_id)and kind in d['run_prefixes'],'OOF_EXACT_FOLD_KIND_DESIGN')
    name=_run_id(d,kind,run_id);_reject_completed_kind(kind,name,design_ref)
    if fold_id in('F2','F3','F4')and kind=='initial':need(parent==d['inputs']['data_result'],'OOF_F2_EXACT_REUSED_DATA_RESULT')
    inputs=copy.deepcopy(d['inputs']);ancestors,previous=_ancestors(parent,kind,source_qualification_ref,q)
    inputs.update(source_scope=d['source_scope'],source_design=design_ref,source_qualification=source_qualification_ref)
    if design_ref in(F2_DESIGN,GEN4_DESIGN):
        inputs['generation_previous_qualification']=F2_PREVIOUS_QUALIFICATION if design_ref==F2_DESIGN else GEN4_PREVIOUS_QUALIFICATION
        for i,b in enumerate(d['before_source'].values()):inputs['fold_generation_before_'+str(i)]=b
    if 'allocator_generation_bridge'in q:
        inputs.update(generation_previous_qualification=OLD_SOURCE_QUALIFICATION,allocator_generation_capture=ALLOCATOR_SOURCE_CAPTURE)
        for i,b in enumerate(read(ALLOCATOR_SOURCE_CAPTURE)['before_source'].values()):inputs['allocator_generation_before_'+str(i)]=b
    p={'schema_version':'gx1_native_ta_oof_campaign_plan_v1','run_id':name,'stage':name.lower(),'kind':kind,'role':role(kind),
       'output_root':str(RUNS/name),'source_design':design_ref,'source_qualification':source_qualification_ref,
       'source_owners':q['source_owners'],'source_commit':runtime['source_commit'],'inputs':inputs,
       'metadata':{'runtime':copy.deepcopy(runtime),'target_contract':copy.deepcopy(d['target_contract'])},
       'recipe':copy.deepcopy(d['recipe']),'architecture':copy.deepcopy(d['architecture']),
       'training_objective':'M5_side_mean','backbone_gradient_policy':None,'parent':parent,'ancestors':ancestors,
       'execution':execution(kind,fold_id),'starting_cursor':0,'ending_cursor':0,'batch_order':[],
       'TEST_read_allowed':False,'calibration_fit_authorized':False,'F2_auto_scaling':False}
    if design_ref in(F2_DESIGN,GEN4_DESIGN):p['fold_id']=fold_id
    if design_ref==GEN4_DESIGN and kind=='meta':
        p=build_meta_metadata(p,d,q)
    elif design_ref==GEN4_DESIGN:
        sealed=_closed_meta(d,source_qualification_ref,q)
        p['meta_seal']=sealed['result']['report']['meta_seal']
        inputs.update(meta_seal=p['meta_seal'],meta_model=sealed['result']['report']['calibration_model'],
            meta_training_manifest=sealed['result']['report']['training_manifest'])
        for key,b in sealed['refs'].items():inputs['meta_'+key]=b
    if kind=='readout':
        p=build_readout_metadata(p,d,q,previous)
    elif previous is not None:
        for key,b in previous['refs'].items():inputs['parent_'+key]=b
        for key,b in ancestors.items():inputs['ancestor_'+key+'_result']=b
        if kind=='initial':fold_manifest=previous['result']['report']['folds'][fold_id]
        else:fold_manifest=previous['plan']['fold_manifest']
        metadata=_fold_metadata(fold_manifest);m=metadata['manifest_value'];need(m['fold_id']==fold_id,'OOF_EXACT_PLANNED_FOLD')
        p.update(fold_manifest=fold_manifest,fold_metadata=metadata,canonical_schedule=m['fit']['geometry']['schedule'],model_contract=_model_contract(metadata,d))
        inputs.update(fold_manifest=fold_manifest,normalization=m['normalization'],prior=m['prior'],input_binding_ref=m['input_binding_ref'],
                      fit_arrays=m['fit']['arrays'],fit_certificate=m['fit']['certificate'])
        if kind in('c2','o2'):inputs.update(score_arrays=m['score']['arrays'],score_certificate=m['score']['certificate'])
        n=p['canonical_schedule']['batches_per_pass']
        expected={'fold_id':'F1','fit_rows':70579,'score_rows':70881,'batches_per_pass':736,'tail_rows':19,'initial_forwards':276}if fold_id=='F1'else d['expected_geometry']
        actual={'fold_id':m['fold_id'],'fit_rows':m['fit']['rows'],'score_rows':m['score']['rows'],'batches_per_pass':n,
            'tail_rows':m['fit']['geometry']['tail_rows'],'initial_forwards':(m['fit']['rows']+255)//256}
        need(actual==expected,'OOF_QUALIFIED_FOLD_GEOMETRY')
        if kind!='initial':
            initial_parent=_closed_parent(ancestors['initial'],('initial',),source_qualification_ref,q)
            initial=initial_parent['result']['report'];p.update(initial_reference=initial['initial_reference'],initial_score=initial['initial_score'])
            inputs.update(initial_reference=p['initial_reference'],initial_score=p['initial_score'])
            factory=read(p['initial_reference']);need(factory['fit_manifest']==fold_manifest and factory['model_contract_sha256']==p['model_contract']['contract_sha256']and factory['initial_score']==p['initial_score'],'OOF_OWN_INITIAL_REFERENCE')
        if kind in('warm','cold'):p.update(batch_order=[0,n-1,0],ending_cursor=3)
        elif kind in('c1','c2','o1','o2'):
            base=list(range(n))
            if kind.startswith('o'):base=np.random.Generator(np.random.PCG64(20261130)).permutation(n).astype(np.int64).tolist()
            p.update(batch_order=base*2,starting_cursor=0 if kind in('c1','o1')else n,ending_cursor=n if kind in('c1','o1')else 2*n)
        if kind=='cold':p['starting_cursor']=2
        need(all(p['canonical_schedule']['known_activity_by_batch'][i]>0 for i in p['batch_order'][p['starting_cursor']:p['ending_cursor']]),'OOF_ACTUAL_PLANNED_BATCH_SUPPORT')
        if kind in('cold','c2','o2'):
            previous_plan=previous['plan'];report=previous['result']['report']
            if kind=='cold':
                restore=report['checkpoint_receipts']['CURSOR002.pt'];inputs['reference_receipt']=report['checkpoint_receipts']['CURSOR003.pt']
            else:restore=report['last_checkpoint']
            receipt=_checkpoint_refs(restore)
            p['original_plan']=previous_plan.get('original_plan')or previous['plan_ref'];inputs['original_plan']=p['original_plan']
            need(receipt['original_plan']==p['original_plan']and receipt['logical_cursor']==p['starting_cursor'],'OOF_AUTHENTIC_RESTORE_CURSOR')
            inputs.update(restore_receipt=restore,restore_checkpoint=receipt['checkpoint'])
            p['trajectory']=copy.deepcopy(previous_plan['trajectory'])
            need(previous_plan['batch_order']==p['batch_order']and previous_plan['model_contract']==p['model_contract'],'OOF_IDENTICAL_RESTORED_FUNCTION')
        else:p['trajectory']=_trajectory(p,q)
    inputs=p['inputs']
    for k,b in inputs.items():
        need(type(b)is dict and set(b)=={'path','sha256'},'OOF_TYPED_INPUT:'+k)
        f=Path(b['path']);need(f.is_absolute()and f.resolve()==f and f.is_file()and not f.is_symlink(),'OOF_CANONICAL_INPUT:'+k)
        if f.suffix not in('.npz','.pt'):need(ref(f)==b,'OOF_METADATA_INPUT_SHA:'+k)
    p['metadata_input_roles']=sorted(k for k,b in inputs.items()if Path(b['path']).suffix not in('.npz','.pt'))
    p['payload_stat']={k:{'size':Path(b['path']).stat().st_size,'mtime_ns':Path(b['path']).stat().st_mtime_ns}for k,b in inputs.items()if k not in p['metadata_input_roles']}
    p['limits']=limits(p);p['archive_names']=_runtime().archive_names(p)
    return p


def gate_plan(binding,kind,admitted=False,fold_id='F1'):
    need(type(admitted)is bool,'OOF_TYPED_GATE');design_ref=design_for_fold(fold_id)
    need(kind in run_prefixes(fold_id),'OOF_EXACT_GATE_ROUTE');r=role(kind);fit=r in('technical_fit','scientific_fit')
    return {'status':'ADMITTED_EXACT_NATIVE_TA_OOF_PREFIX'if admitted else'PREPARED_CLOSED_NOT_ADMITTED',
        'kind':kind,'role':r,'plan':binding,'source_design':design_ref,'execution_authorized':admitted,
        'evaluation_authorized':admitted,'training_authorized':admitted and fit,'optimizer_authorized':admitted and fit,
        'main_fit_authorized':admitted and r=='scientific_fit','development_VAL_authorized':False,
        'normalization_fit_authorized':admitted and kind=='data','prior_fit_authorized':admitted and kind=='data',
        'calibration_fit_authorized':admitted and kind=='meta','test_authorized':False,'spending_authorized':False,
        'remaining_invocations':int(admitted),'relaunch_allowed':False}


def inspect(*,plan_path,plan_sha256,admitted=False):
    need(type(admitted)is bool,'OOF_TYPED_INSPECTION');path=Path(plan_path);binding={'path':str(path),'sha256':plan_sha256};p=read(binding);kind=p['kind'];fold_id=fold_for_run_id(p['run_id']);d=_design_route(read(p['source_design']),fold_id);need(p['source_design']==design_for_fold(fold_id),'OOF_RUN_DESIGN_IDENTITY');name=_run_id(d,kind,p['run_id']);root=Path(p['output_root'])
    need(Path.cwd()==REPO and path==REPO/'configs/research'/(name+'.json')and path.resolve()==path and not path.is_symlink()
        and root==RUNS/name and not root.exists()and not root.is_symlink(),'OOF_FRESH_CANONICAL_PATHS')
    need(p==build_plan(p['metadata']['runtime'],p['source_qualification'],kind,run_id=name,parent=p['parent']),'OOF_CANONICAL_PLAN')
    need(subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='work/gx1-current'
        and subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==p['source_commit'],'OOF_BRANCH_HEAD')
    policy_ref=ref(o.POLICY);policy=read(policy_ref);work=policy['current_work']
    need(work['active_stage']==work['current_research_id']==d['stage']and all(policy.get(k)is v for k,v in global_flags(kind,admitted).items()),'OOF_EXACT_GLOBAL_FLAGS_SELECTION')
    for n,g in policy.items():
        if not(n.startswith('native_')and n!=p['stage']and type(g)is dict):continue
        need(all(k not in g or g[k]is False for k in AUTHORITY_FLAGS)
            and('remaining_invocations'not in g or type(g['remaining_invocations'])is int and g['remaining_invocations']==0),'OOF_OTHER_ROUTES_CLOSED')
        for lane in g.get('lane_gates',g.get('phase_gates',{})).values():need(type(lane)is dict and lane.get('remaining_invocations')==0 and all(lane.get(k)is False for k in('execution_authorized','training_authorized','relaunch_allowed')),'OOF_OTHER_LANES_CLOSED')
    g=policy[p['stage']];expected=gate_plan(binding,kind,admitted,fold_id)
    need(type(g.get('remaining_invocations'))is int and all((g.get(k)is v)if type(v)is bool else g.get(k)==v for k,v in expected.items()),'OOF_EXACT_ONE_USE_GATE')
    proofref=g['actual_metadata_proof'];need(proofref['path']==str(E/(name+'_ACTUAL_METADATA_PROOF.json')),'OOF_METADATA_PROOF_PATH');proof=read(proofref);z=proof['forbidden_attempt_counts']
    need(proof['status']=='PASS_ACTUAL_BUILDER_METADATA_ONLY'and proof['kind']==kind and proof['run_id']==name and proof['plan_sha256']==plan_sha256
        and set(z)==ZERO_TRAPS and all(type(v)is int and v==0 for v in z.values())
        and all(proof[k]is False for k in('plan_published','ROOT_created','CLAIM_created')),'OOF_ACTUAL_METADATA_PROOF')
    snap=E/(name+'_ADMITTED_POLICY.json')
    if admitted:
        need(ref(snap)['sha256']==policy_ref['sha256'],'OOF_SNAPSHOT_CONTENTS_FIRST')
        proof=read(g['preflight']);x=proof['preflight']
        need(proof['status']=='PASS_METADATA_ONLY'and proof['canonical_outer_exit0']is True and x['status']==PREFLIGHT
            and x['kind']==kind and x['role']==role(kind)and x['plan']==binding
            and all(type(x[k])is int and x[k]==0 for k in('models','optimizers','payloads_decoded','normalization_fits','prior_fits','calibration_fits'))
            and x['CUDA_initialized']is x['CLAIM_created']is False and proof['hardware']['accepted']is True
            and proof['hardware']['stop_or_fatal']is False and proof['hardware']['child_exit_code']==0,'OOF_FRESH_PREFLIGHT')
        for k in('hardware_guard_log','stdio_log','launch_log'):need(ref(proof[k]['path'])==proof[k],'OOF_PREFLIGHT_LOG')
        required=[binding,DESIGN,p['source_qualification'],proofref,g['preflight']]+[p['inputs'][k]for k in p['metadata_input_roles']]
        backup=cold.require_backup(g['source_backup'],required,p['source_owners']);need(backup['run_id']==name and backup['label']=='SOURCE','OOF_PHYSICAL_SOURCE')
    else:need(not snap.exists(),'OOF_NO_PREMATURE_SNAPSHOT')
    for k in p['metadata_input_roles']:need(ref(p['inputs'][k]['path'])==p['inputs'][k],'OOF_CURRENT_METADATA')
    for k,value in p['payload_stat'].items():
        f=Path(p['inputs'][k]['path']);st=f.stat();need(f.resolve()==f and not f.is_symlink()and {'size':st.st_size,'mtime_ns':st.st_mtime_ns}==value,'OOF_PAYLOAD_STAT')
    live=core.collect_future_cuda_runtime_metadata();core.future_cuda_runtime_matches(p['metadata']['runtime'],live)
    return {'plan':binding,'plan_value':p,'output_root':str(root),'policy':policy_ref,'live_runtime':live,'preflight':not admitted,'role':role(kind)}


def run(plan_path,plan_sha256):
    from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_oof_campaign_execution
    from contextlib import ExitStack
    from unittest.mock import patch
    import torch
    from gx1.models import native_frozen_logit_calibration_v1 as calibration
    from gx1.contracts import market_state_native_m5_feature_inputs_v1 as features
    from gx1.contracts import market_state_ta_integrated_objective_v1 as objective
    execution_proof=require_native_ta_oof_campaign_execution(plan_sha256=plan_sha256)
    seen=inspect(plan_path=plan_path,plan_sha256=plan_sha256,admitted=True);p=seen['plan_value'];binding=seen['plan'];root=Path(p['output_root']);root.mkdir(exist_ok=False)
    claim=o.development_publish(root,'CLAIM.json',{'plan':binding,'policy_at_claim':seen['policy'],'execution':execution_proof,
        'process_identity':core.future_cpu_process_identity(),'remaining_invocations':0,'relaunch_allowed':False})
    began=time.monotonic();report=error=None;counts=dict.fromkeys(p['limits'],0);forbidden={};handlers={s:signal.getsignal(s)for s in(signal.SIGALRM,signal.SIGTERM,signal.SIGINT)}
    def stop(sig,*_):raise InterruptedError('OOF_SIGNAL_'+str(sig))
    def deny(name):
        def f(*a,**kw):forbidden[name]=forbidden.get(name,0)+1;raise RuntimeError('OOF_FORBIDDEN_'+name)
        return f
    for s in handlers:signal.signal(s,stop)
    signal.setitimer(signal.ITIMER_REAL,p['execution']['internal_seconds'])
    try:
        allowed={str(Path(b['path']).resolve())for b in p['inputs'].values()if Path(b['path']).suffix in('.npz','.pt')}
        allowed.update(str(root/name)for name in p['archive_names'])
        sys.addaudithook(lambda event,args:o.development_io_audit(allowed,event,args))
        for b in p['inputs'].values():need(ref(b['path'])==b,'OOF_BEFORE_INPUT_SHA')
        targets=[(calibration,'fit_model','calibration_fit')]
        if p['kind']!='data':targets.extend([(features,'fit_native_m5_feature_normalization','normalization_fit'),(objective,'fit_native_future_state_train_prior','prior_fit')])
        if p['kind']in('data','initial','meta','readout'):
            targets.extend([(torch.optim.AdamW,'step','optimizer_step'),(torch.optim.Optimizer,'step','optimizer_step'),
                (torch.Tensor,'backward','backward'),(torch.autograd,'backward','backward'),(torch.autograd,'grad','autograd')])
        if p['kind']in('data','meta','readout'):targets.extend([(torch.cuda,'init','CUDA'),(torch.cuda,'_lazy_init','CUDA'),(torch.nn.Module,'__init__','model'),(torch.optim.Optimizer,'__init__','optimizer'),(torch,'load','PT')])
        with ExitStack()as stack:
            for owner,name,label in targets:stack.enter_context(patch.object(owner,name,deny(label)))
            if p['kind']=='data':
                from gx1.audit import native_future_state_oof_prefix_data_v1 as data
                report=data.materialize(p,root,counts)
            elif p['kind']=='meta':report=_runtime().run_meta(p,binding,root,counts)
            elif p['kind']=='readout':report=_runtime().run_readout(p,binding,root,counts)
            else:report=_runtime().run_nn(p,binding,root,seen['live_runtime'],counts)
        need(counts==p['limits']and all(type(v)is int for v in counts.values())and not forbidden,'OOF_EXACT_COMPLETE_COUNTS')
        need(core.common.firewall_state()['denied_attempts']==0,'OOF_ZERO_FIREWALL')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc)[:2400]
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);checks,observations=campaign.bookends(p,binding,seen['policy'],seen['live_runtime']);denied=install_native_m5_direction_io_firewall()['denied_attempts']
        error=error or(None if all(checks.values())and denied==0 else'OOF_BOOKEND_OR_FIREWALL')
        result=o.development_publish(root,'RESULT.json',{'status':COMPLETE if error is None else'FAILED_CONSUMED','kind':p['kind'],'plan':binding,'claim':claim,'report':report,'counts':counts,
            'error':error,'bookends':checks,'bookend_errors':observations,'elapsed_seconds':time.monotonic()-began,'test_data_used':False,'firewall_denied_attempts':denied,'forbidden_attempts':forbidden})
        terminal=o.development_publish(root,'TERMINAL.json',{'status':'COMPLETE'if error is None else'FAILED_CONSUMED','exit_code':0 if error is None else 1,'plan':binding,'claim':claim,'result':result,'remaining_invocations':0,'relaunch_allowed':False})
        for s,h in handlers.items():signal.signal(s,h)
    if error:raise RuntimeError(error)
    return {'result':result,'terminal':terminal}


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False);parser.add_argument(FLAGS[0],required=True);parser.add_argument(FLAGS[1],required=True);parser.add_argument('--preflight',action='store_true');a=parser.parse_args()
    path=a.oof_plan_json;digest=a.oof_plan_sha256
    need(sys.argv[1:]==[FLAGS[0],path,FLAGS[1],digest]+(['--preflight']if a.preflight else[]),'OOF_EXACT_CLI')
    if a.preflight:
        from gx1.contracts.gx1_capped_execution_v1 import require_native_ta_oof_campaign_execution
        proof=require_native_ta_oof_campaign_execution(plan_sha256=digest)
        print(json.dumps({'status':PREFLIGHT,'kind':proof['kind'],'role':role(proof['kind']),'plan':{'path':path,'sha256':digest},
            'models':0,'optimizers':0,'payloads_decoded':0,'normalization_fits':0,'prior_fits':0,'calibration_fits':0,'CUDA_initialized':False,'CLAIM_created':False}));return
    print(json.dumps(run(path,digest)))

if __name__=='__main__':main()
