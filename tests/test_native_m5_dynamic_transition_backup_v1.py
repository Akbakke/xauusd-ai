"""Synthetic metadata adapter gates only; no pack, Mac, archives or real payloads."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

SOURCE=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/gx1_dynamic_state_transition_backup_20261208_001.py')
spec=importlib.util.spec_from_file_location('gx1_dynamic_backup_test_owner',SOURCE)
owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)


def ref(path):return {'path':str(path),'sha256':'a'*64}


def generic_member(path,digest,label,generated,*a,**k):
    owner.typed({'path':path,'sha256':digest})
    p=Path(path)
    if p.suffix in('.npz','.pt','.npy','.parquet'):
        owner.need(label=='FINAL'and generated.get(path)==digest,'GENERIC_GENERATED_ONLY')
    else:owner.need(not str(p).startswith('/home/andre2/GX1_DATA/'),'GENERIC_NO_DATA_PATH')


@pytest.mark.parametrize('kernel',['pack','mac'])
def test_same_exact_SOURCE_exception_for_both_kernels(kernel):
    validate=owner.scoped_member_validator(generic_member)
    validate(owner.MANIFEST['path'],owner.MANIFEST['sha256'],'SOURCE',{})
    for path,digest,label in[(owner.MANIFEST['path'],'b'*64,'SOURCE'),
            (owner.MANIFEST['path'].replace('MANIFEST.json','OTHER.json'),owner.MANIFEST['sha256'],'SOURCE'),
            (owner.MANIFEST['path'],owner.MANIFEST['sha256'],'FINAL')]:
        with pytest.raises(ValueError):validate(path,digest,label,{})
    with pytest.raises(ValueError):validate('/home/andre2/GX1_DATA/../outside.json','a'*64,'SOURCE',{})
    with pytest.raises(ValueError):validate(str(owner.E/'FOREIGN.npz'),'a'*64,'SOURCE',{})


def test_physical_source_rejects_symlink_and_parent_digest_before_import(tmp_path):
    p=tmp_path/'x.py';p.write_text('raise AssertionError("must_not_import")')
    link=tmp_path/'link.py';link.symlink_to(p)
    with pytest.raises(ValueError,match='PHYSICAL_REGULAR_FILE'):owner.physical(link)
    with pytest.raises(ValueError,match='FROZEN_PARENT_SHA'):owner.bind_parent(p)


def case():
    name=owner.NAMES['data'];epref=ref(owner.E/(name+'_PLAN.json'));bpref=ref(owner.E/(name+'_BACKUP_PLAN.json'))
    policyref=ref(owner.R/'NEXT_RUN_POLICY.json');qref=ref(owner.E/'SOURCE_Q.json')
    raw=ref(owner.E/'OLD_RAW.npz');base=ref(owner.E/'OLD_JOINT.npz');recipe=ref(owner.E/'OLD_INITIAL_PLAN.json')
    parent={'manifest':ref(owner.E/'PARENT_MANIFEST.json'),'receipt':ref(owner.E/'PARENT_RECEIPT.json')}
    ep={'schema_version':owner.SCHEMA,'name':name,'stage':name.lower(),'role':'data','model_function':owner.MODEL,'kind':owner.MODEL,
        'source_commit':'h','source_qualification':qref,'output_root':str(owner.E/name),'max_invocations':1,
        'output_names':sorted(owner.OUTPUTS['data']),'source_owners':{owner.WORKER:'a'*64},'source_owner_count':1,
        'operator':ref(owner.R/owner.WORKER),'inputs':{'scope_authorization':owner.SCOPE,'native_manifest':owner.MANIFEST,
            'raw_tape':raw,'target_arrays':base,'recipe_reference':recipe},'existing_input_physical_backup':{'parents':parent},
        **dict.fromkeys(('training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','M1_used','GC_used','TEST_read_allowed'),False)}
    authority={'schema_version':owner.AUTHORITY_SCHEMA,'run_id':name,'name':name,'role':'data','model_function':owner.MODEL,
        'source_commit':'h','source_qualification':qref,'scope_authorization':owner.SCOPE,'physical_backup_scope':owner.OPS,
        'backup_operator':ref(owner.SELF),'backup_parent':owner.PARENT,'backup_cores':owner.CORES,'execution_plan':epref}
    scope={'source_preparation_authorized':True,'model_function':owner.MODEL,
        **dict.fromkeys(('execution_authorized','training_authorized','heavy_payload_authorized','TEST_authorized'),False)}
    ops={'parent_scope':owner.SCOPE,'private_operator_path':str(owner.SELF),'backup_authority_schema':owner.AUTHORITY_SCHEMA,
        'execution_schema':owner.SCHEMA,'SOURCE_manifest_exception':owner.MANIFEST,'frozen_parent':owner.PARENT,
        'roles':list(owner.NAMES),'names':owner.NAMES,'model_function':owner.MODEL,'source_preparation_authorized':True,
        **dict.fromkeys(('actual_pack_or_mac_execution_authorized_by_this_document','training_authorized','TEST_authorized'),False)}
    q={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','scope_authorization':owner.SCOPE,'source_commit':'h',
        'operator':ep['operator'],'source_owner_scopes':{owner.SCHEMA:ep['source_owners']}}
    gate={'plan':epref,'source_qualification':qref,'status':'PREPARED_NOT_ADMITTED',
        **dict.fromkeys(('execution_authorized','training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized','relaunch_authorized'),False),
        'max_invocations':1,'claimed_invocations':0,'completed_invocations':0,'remaining_invocations':0}
    node={'scope_authorization':owner.SCOPE,'source_qualification':qref,'jobs':{'data':{'stage':ep['stage'],'plan':epref}}}
    policy={**dict.fromkeys(owner.FLAGS,False),'current_work':{'direction_low_adverse_work':{'dynamic_state_transition_work':node}},ep['stage']:gate}
    parentmanifest={'plan':recipe,'files':[raw,base,recipe]};parentreceipt={'manifest_sha256':parent['manifest']['sha256'],'plan':recipe,
        'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,'members_verified':3}
    docs={bpref['path']:authority,epref['path']:ep,owner.SCOPE['path']:scope,owner.OPS['path']:ops,
        qref['path']:q,policyref['path']:policy,parent['manifest']['path']:parentmanifest,parent['receipt']['path']:parentreceipt}
    read=lambda r:docs[r['path']]
    required=[bpref,policyref,*owner.source_refs(authority,read),owner.MANIFEST]
    unique={v['path']:v for v in required};conf={'run_id':name,'label':'SOURCE','plan':bpref,'files':list(unique.values()),'completion':None}
    confref=ref(owner.E/(name+'_SOURCE_CONFIGURATION.json'))
    return conf,confref,read,docs,ep,authority


def test_exact_SOURCE_closure_reuses_parents_and_no_payload():
    conf,binding,read,docs,ep,authority=case()
    core=SimpleNamespace(validate_member_path=owner.scoped_member_validator(generic_member))
    plan,_,completion,wanted,generated=owner.configuration(conf,binding,read,core,'a'*64)
    assert plan==authority and completion is None and generated=={}
    assert wanted[owner.MANIFEST['path']]==owner.MANIFEST['sha256']
    assert all(Path(p).suffix not in('.npz','.pt')for p in wanted)
    assert str(owner.R/owner.WORKER)in wanted
    assert owner.PARENT['path']in wanted and owner.OPS['path']in wanted
    assert ep['existing_input_physical_backup']['parents']['manifest']['path']in wanted


@pytest.mark.parametrize('fault',['schema','role','model','native_path','native_hash','SOURCE_payload','missing_owner','missing_parent','training'])
def test_wrong_authority_or_missing_closure_fails_closed(fault):
    conf,binding,read,docs,ep,authority=case()
    if fault=='schema':ep['schema_version']='old_joint_schema'
    elif fault=='role':ep['role']='scientific'
    elif fault=='model':ep['model_function']='native_m5_joint_state_path'
    elif fault=='native_path':ep['inputs']['native_manifest']=ref('/home/andre2/GX1_DATA/OTHER.json')
    elif fault=='native_hash':ep['inputs']['native_manifest']={**owner.MANIFEST,'sha256':'b'*64}
    elif fault=='SOURCE_payload':conf['files'].append(ep['inputs']['raw_tape'])
    elif fault=='missing_owner':conf['files']=[v for v in conf['files']if v['path']!=str(owner.R/owner.WORKER)]
    elif fault=='missing_parent':conf['files']=[v for v in conf['files']if v['path']!=ep['existing_input_physical_backup']['parents']['receipt']['path']]
    elif fault=='training':ep['training_authorized']=True
    core=SimpleNamespace(validate_member_path=owner.scoped_member_validator(generic_member))
    with pytest.raises(ValueError):owner.configuration(conf,binding,read,core,'a'*64)
