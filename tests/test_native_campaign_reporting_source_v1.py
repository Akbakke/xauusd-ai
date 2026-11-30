"""Metadata-only exact Q4->Q5 reporting qualification; no model or payload IO."""
import ast,copy,json
from pathlib import Path
from types import SimpleNamespace
import pytest
from gx1.audit import native_future_state_m5_side_mean_campaign_v1 as r
from scripts import gx1_native_ta_campaign_ops as ops


def publish(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,sort_keys=True)+'\n');return r.ref(path)


@pytest.fixture
def projected(tmp_path,monkeypatch):
    names=(r.SELF,'scripts/gx1_native_ta_campaign_ops.py',
        'gx1/audit/native_future_state_m5_side_mean_campaign_engine_v1.py','tests/test_native_m5_side_mean_campaign_engine_v1.py')
    repo=tmp_path/'repo';source=r.REPO
    for name in names:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((source/name).read_bytes())
    monkeypatch.setattr(r,'REPO',repo)
    return SimpleNamespace(repo=repo,names=names)


def test_actual_reporting_source_projects_to_authenticated_Q4_bytes(projected):
    proof=r.operational_reporting_source_bridge();q4=r.read(r.read(r.REPORTING_WITNESS)['source_qualification'])
    assert proof['historical_telemetry_bridge']==q4['source_compatibility_bridge']
    assert proof['engine_reporting_blocks']==3 and proof['engine_reverse_projection_byte_exact']is True
    assert proof['ONLINE_function_unchanged']is proof['BCE_and_early_stopping_unchanged']is True
    assert proof['training_restore_checkpoint_state_and_forward_counts_unchanged']is True
    assert set(proof['owners'])==set(projected.names)
    assert all(value['before_sha256']==q4['source_owners'][name]for name,value in proof['owners'].items())


@pytest.mark.parametrize('fault',['runtime_body','new_helper','ops_extra','engine_original','engine_marker','fixture_extra'])
def test_exact_projection_rejects_changes_outside_approved_blocks(projected,monkeypatch,tmp_path,fault):
    if fault=='runtime_body':
        p=projected.repo/r.SELF;text=p.read_text();assert '\ndef run('in text;text=text.replace('\ndef run(','\ndef forbidden_run(',1);p.write_text(text)
    elif fault=='new_helper':
        with(projected.repo/r.SELF).open('a')as f:f.write('\ndef extra_unqualified_helper():\n    return True\n')
    elif fault=='ops_extra':
        with(projected.repo/projected.names[1]).open('a')as f:f.write('\nraise RuntimeError("unqualified dispatch")\n')
    elif fault.startswith('engine_'):
        p=projected.repo/projected.names[2];raw=p.read_bytes()
        if fault=='engine_original':raw=raw.replace(b'def evaluate_validation(',b'def forbidden_validation(',1)
        else:raw=raw.replace(b'# BEGIN GX1 CONDITIONAL SIDE VAL METRICS 20261130',b'# UNQUALIFIED REPORTING',1)
        p.write_bytes(raw)
        # Even an attacker-adjusted after hash cannot hide original-body changes.
        descriptor=r.read(r.REPORTING_BLOCKS);descriptor['engine_after_sha256']=r.ref(p)['sha256']
        monkeypatch.setattr(r,'REPORTING_BLOCKS',publish(tmp_path/'descriptor.json',descriptor))
    else:
        with(projected.repo/projected.names[3]).open('a')as f:f.write('\n# additional fixture change\n')
    with pytest.raises((ValueError,AssertionError)):r.operational_reporting_source_bridge()


@pytest.fixture
def qualified(tmp_path,monkeypatch):
    e=tmp_path/'e';repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(r,'E',e);monkeypatch.setattr(r,'REPO',repo)
    names=[r.SELF,'scripts/gx1_native_ta_campaign_ops.py','gx1/audit/native_future_state_m5_side_mean_campaign_engine_v1.py',
        'tests/test_native_m5_side_mean_campaign_engine_v1.py','gx1/models/unchanged.py']
    extra=['tests/test_native_m5_campaign_validation_metrics_v1.py','tests/test_native_campaign_reporting_source_v1.py']
    for name in names+extra:
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# '+name+'\n')
    owners={name:r.ref(repo/name)['sha256']for name in names+extra}
    val=publish(e/'val.json',{});producer=publish(e/'producer.json',{});gpu=publish(e/'GPU.json',{})
    design={'previous_recovery':gpu,'development_VAL':{'manifest':val,'producer':producer}}
    monkeypatch.setattr(r,'DESIGN',publish(e/'design.json',design))
    prior={'source_owners':{name:owners[name]for name in names},'development_VAL_manifest':val,'development_VAL_producer':producer}
    prior_ref=publish(e/'SOURCE_QUALIFICATION_004.json',prior)
    witness=publish(e/'witness.json',{'source_qualification':prior_ref});blocks=publish(e/'blocks.json',{})
    monkeypatch.setattr(r,'REPORTING_WITNESS',witness);monkeypatch.setattr(r,'REPORTING_BLOCKS',blocks)
    bridge={'strict_independently_tested_projection':True};monkeypatch.setattr(r,'operational_reporting_source_bridge',lambda:bridge)
    receipt=publish(e/'tests.json',{'passed':1})
    q={'schema_version':'gx1_native_ta_campaign_reporting_source_qualification_v1','status':'PASS_SOURCE_ONLY',
        'source_design':r.DESIGN,'reporting_witness':witness,'reporting_blocks':blocks,'predecessor_source_qualification':prior_ref,
        'reused_GPU_proof':gpu,'source_owners':owners,'source_compatibility_bridge':bridge,
        'focused_tests':{'passed':1,'failed':0,'exit_code':0,'receipts':[receipt]},
        'forbidden_attempt_counts':dict.fromkeys(('CUDA_initializations','Module_constructions','NPZ_payload_decodes',
            'PT_checkpoint_decodes','model_constructions','optimizer_constructions'),0),
        'development_VAL_manifest':val,'development_VAL_producer':producer}
    return SimpleNamespace(e=e,repo=repo,q=q,design=design,publish=lambda:publish(e/'SOURCE_QUALIFICATION_005.json',q))


def test_Q5_exact_inventory_and_metadata_only_dispatch(qualified):
    x=qualified;binding=x.publish();assert r.source_qualification(binding)==(x.design,x.q)


@pytest.mark.parametrize('fault',['missing_test','unknown_owner','wrong_owner_hash','changed_nonreporting_owner','wrong_predecessor',
    'wrong_descriptor','wrong_bridge','forbidden_PT','forbidden_CUDA','bool_counter','failed_test','no_receipts','VAL_changed'])
def test_Q5_rejects_unqualified_inputs_or_fabricated_metadata_proof(qualified,fault):
    x=qualified;q=x.q
    if fault=='missing_test':q['source_owners'].pop('tests/test_native_m5_campaign_validation_metrics_v1.py')
    elif fault=='unknown_owner':q['source_owners']['unapproved.py']='0'*64
    elif fault=='wrong_owner_hash':q['source_owners'][r.SELF]='0'*64
    elif fault=='changed_nonreporting_owner':q['source_owners']['gx1/models/unchanged.py']='0'*64
    elif fault=='wrong_predecessor':q['predecessor_source_qualification']=q['reused_GPU_proof']
    elif fault=='wrong_descriptor':q['reporting_blocks']=q['reused_GPU_proof']
    elif fault=='wrong_bridge':q['source_compatibility_bridge']={}
    elif fault=='forbidden_PT':q['forbidden_attempt_counts']['PT_checkpoint_decodes']=1
    elif fault=='forbidden_CUDA':q['forbidden_attempt_counts']['CUDA_initializations']=1
    elif fault=='bool_counter':q['forbidden_attempt_counts']['CUDA_initializations']=False
    elif fault=='failed_test':q['focused_tests']['failed']=1
    elif fault=='no_receipts':q['focused_tests']['receipts']=[]
    else:q['development_VAL_manifest']=q['development_VAL_producer']
    with pytest.raises((ValueError,AssertionError)):r.reporting_source_qualification(x.publish())


def test_prepare_selects_exact_Q5_qualification():
    tree=ast.parse(Path(ops.__file__).read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='main')
    prepare=next(n for n in ast.walk(main)if isinstance(n,ast.If)and isinstance(n.test,ast.Compare)and ast.unparse(n.test)=="v.action == 'prepare'")
    text=ast.unparse(prepare)
    assert 'SOURCE_QUALIFICATION_005.json'in text and 'SOURCE_QUALIFICATION_004.json'not in text


def test_FINAL_pack_uses_authentic_Q4_source_before_reporting(monkeypatch,tmp_path):
    repo=tmp_path/'repo';repo.mkdir();root=tmp_path/'RUN';root.mkdir();logical=repo/'authority.py';logical.write_bytes(b'Q5current')
    old=tmp_path/'Q4.py';old.write_bytes(b'authenticQ4');oldref=ops.ref(old);w={'path':'reporting','sha256':'0'*64}
    node=next(n for n in ast.walk(ast.parse(Path(ops.__file__).read_text()))if isinstance(n,ast.FunctionDef)and n.name=='add')
    files={};env={'Path':Path,'R':repo,'root':root,'r':SimpleNamespace(POWER_RECOVERY_WITNESS={'path':'power'},REPORTING_WITNESS=w),
        'ref':ops.ref,'read':lambda b:{'before_source':{'authority.py':oldref}if b==w else{}},'files':files,'binary':set(),'engine':None,'plan':None}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(ops.__file__),'exec'),env);env['add'](logical,expected_sha=oldref['sha256'])
    assert files[str(logical)]==old and logical.read_bytes()==b'Q5current'
    with pytest.raises(AssertionError):env['add'](logical,expected_sha='0'*64)

