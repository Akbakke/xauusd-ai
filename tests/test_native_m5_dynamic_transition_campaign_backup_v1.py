"""Exact metadata gates only; no packs, archives, model, optimizer or real payloads."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

SOURCE=Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/gx1_dynamic_state_transition_campaign_backup_20261209_001.py')
spec=importlib.util.spec_from_file_location('gx1_dynamic_campaign_backup_test_owner',SOURCE)
owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)


def ref(path):return {'path':str(path),'sha256':'a'*64}


def generic(path,digest,label,generated,*args,**kwargs):
    owner.typed({'path':path,'sha256':digest});p=Path(path)
    if p.suffix in('.npz','.pt','.npy','.parquet'):
        owner.need(label=='FINAL'and generated.get(path)==digest,'GENERIC_GENERATED_ONLY')
    else:owner.need(not str(p).startswith('/home/andre2/GX1_DATA/'),'GENERIC_NO_DATA_PATH')


@pytest.fixture
def campaign(monkeypatch):
    model={'model_function':owner.MODEL,'synthetic_metadata_fixture':True}
    digest=hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    model['contract_sha256']=digest;monkeypatch.setattr(owner,'MODEL_SHA',digest)
    docs={};plans={};results={};bindings={};resultrefs={};terminalrefs={};claimrefs={}
    common={k:ref(owner.E/('PARENT_'+k+('.npz'if k in('feature_archive','target_arrays','dynamic_target_arrays')else'.json')))
        for k in('feature_archive','target_arrays','dynamic_target_arrays','recipe_reference','data_result','data_terminal','data_qualification')}
    common.update(native_manifest=owner.MANIFEST,normalization=ref(owner.E/'NORMALIZATION.json'))
    factory={'initial_only':True,'authority':'INITIAL_ONLY_NOT_SCIENCE_INITIALIZER','model_contract':model,
        'outside':{'frozen':'unchanged'},'optimizer_parameter_names':['synthetic_parameter']}
    for role,name in owner.NAMES.items():
        binding=ref(owner.E/(name+'_PLAN.json'));bindings[role]=binding
        root=owner.E/name;resultrefs[role]=ref(root/'RESULT.json');terminalrefs[role]=ref(root/'TERMINAL.json');claimrefs[role]=ref(root/'CLAIM.json')
        inputs=copy.deepcopy(common);inputs['scope_authorization']=owner.scope(role)
        if role!='initial':inputs.update(data_scope_authorization=owner.DATA_SCOPE,initial_plan=bindings['initial'],
            initial_result=resultrefs['initial'],initial_terminal=terminalrefs['initial'],initial_prediction=ref(owner.E/owner.NAMES['initial']/'INITIAL_PREDICTIONS.npz'))
        for parent in(('warm',)if role=='cold'else('warm','cold')if role=='scientific'else()):
            inputs.update({parent+'_plan':bindings[parent],parent+'_result':resultrefs[parent],parent+'_terminal':terminalrefs[parent]})
        if role=='cold':inputs['warm_checkpoint']=ref(owner.E/owner.NAMES['warm']/'CURSOR001.pt')
        counts={'optimizer_updates':{'initial':0,'warm':2,'cold':1,'scientific':3694}[role],
            'NN_forwards':{'initial':3694,'warm':3,'cold':1,'scientific':7388}[role],
            'forward_rows':{'initial':354550,'warm':214,'cold':22,'scientific':709100}[role],
            'model_fits':int(role=='scientific')}
        qref=ref(owner.E/('INITIAL_Q.json'if role=='initial'else'TRAINING_Q.json'))
        ep={'schema_version':owner.schema(role),'name':name,'stage':name.lower(),'role':role,'kind':owner.MODEL,
            'model_function':owner.MODEL,'output_root':str(root),'source_commit':'sourceHEAD','source_qualification':qref,
            'max_invocations':1,'output_names':sorted(owner.OUTPUTS[role]),'operator':ref(owner.R/owner.WORKER),
            'source_owners':{owner.WORKER:'a'*64},'source_owner_count':1,'inputs':inputs,'limits':counts,
            'metadata':{'model_contract':model,'physical_reboot_dependencies':[ref(owner.E/'ACTUAL_REBOOT_RECEIPT.json'),ref(owner.E/'ACTUAL_BOOT_INSPECTION.json')]},
            'training_authorized':role!='initial','bounded_optimizer_updates_authorized':role in('warm','cold'),
            'scientific_fit_authorized':role=='scientific',**dict.fromkeys(('TEST_authorized','M1_used','GC_used','TEST_read_allowed'),False)}
        docs[qref['path']]={'status':'PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS','source_commit':ep['source_commit'],
            'scope_authorization':owner.scope(role),'operator':ep['operator'],'source_owner_scopes':{owner.schema(role):ep['source_owners']}}
        result={'schema_version':owner.schema(role)+'_result','complete':True,'role':role,'plan':binding,'claim':claimrefs[role],
            'factory':factory,'counts':counts,'training_performed':role!='initial','scope_authorization':owner.scope(role),'SCORE_rows':0,
            'payload_guard':{'denied_attempts':0},'direction_io_firewall':{'denied_attempts':0},
            **dict.fromkeys(('source_unchanged','policy_unchanged','all_input_bookends','plan_unchanged','source_qualification_unchanged'),True),
            **dict.fromkeys(('old_weights_loaded','test_data_used','generalization_proven','economic_edge_proven'),False)}
        if role=='initial':result.update(initial_checkpoint=ref(root/'INITIAL.pt'),readout={
            'actual_device_70_outputs_match_factory_exactly':True,'state_RNG_modes_preserved':True,'all_raw_published_arrays_finite':True,
            'prediction':{'arrays':inputs.get('initial_prediction',ref(root/'INITIAL_PREDICTIONS.npz'))}})
        else:
            slots={}
            for label in owner.LABELS[role]:
                receiptref=ref(root/(label+'_RECEIPT.json'));checkpoint=ref(root/(label+'.pt'))
                doc={'plan':bindings['warm']if role=='cold'else binding,'checkpoint':checkpoint,'proof':dict.fromkeys(owner.PROOF_KEYS,'b'*64),
                    'cursor':1 if label=='CURSOR001'else 2 if role in('warm','cold')else int(label[-6:]),'outside':factory['outside'],
                    'cursor_semantics':'complete_consecutive_TRAIN_prefix'if role=='scientific'else'selected_qualification_batch_count_not_scientific_TRAIN_prefix',
                    'selected_canonical_batches':[]if role=='scientific'else[0,3693],'parent_process':{'pid':1 if role=='warm'else 2}}
                slots[label]={'checkpoint':checkpoint,'receipt':receiptref,'receipt_document':doc};docs[receiptref['path']]=doc
            result['checkpoints']=slots
            if role=='warm':result['gradient_contact']={'all_direct_gradients_finite':True,'outside_support_direct_gradients_zero':True,
                'parameter_gradient_witness':{'encoder_data_gradient_L2':1.}}
            if role=='cold':result.update(cold_parity={'fresh_process':True,'full10_bitexact':True,'outside_bitexact':True},
                restored_full10_proof=copy.deepcopy(results['warm']['checkpoints']['CURSOR001']['receipt_document']['proof']))
            if role=='scientific':result.update(one_epoch_completed=True,TRAIN_FINAL={'prediction':{'arrays':ref(root/'TRAIN_FINAL.npz')}})
        terminal={'status':'COMPLETE','exit_code':0,'plan':binding,'claim':claimrefs[role],'result':resultrefs[role],
            'source_unchanged':True,'test_data_used':False}
        docs[binding['path']]=ep;docs[resultrefs[role]['path']]=result;docs[terminalrefs[role]['path']]=terminal
        docs[claimrefs[role]['path']]={'plan':binding,'role':role};plans[role]=ep;results[role]=result
    basefiles=list(common.values());basefiles=[v for v in basefiles if v!=owner.MANIFEST]
    pairs={}
    for name,files in [('BASE_PARENTS',basefiles),('M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_002',[common[k]for k in('data_result','data_terminal','data_qualification')])]+[
        (owner.NAMES[role],[bindings[role],resultrefs[role],terminalrefs[role],*([ref(owner.E/owner.NAMES[role]/'INITIAL_PREDICTIONS.npz')]if role=='initial'else
            [slot[k]for slot in results[role]['checkpoints'].values()for k in('checkpoint','receipt')])])for role in('initial','warm','cold')]:
        pair={'manifest':ref(owner.E/(name+'_FINAL_MANIFEST.json')),'receipt':ref(owner.E/(name+'_FINAL_RECEIPT.json'))};pairs[name]=pair
        backupplan=ref(owner.E/(name+'_BACKUP_PLAN.json'))
        docs[pair['manifest']['path']]={'plan':backupplan,'label':'FINAL','run_id':name,'files':files}
        docs[pair['receipt']['path']]={'manifest_sha256':pair['manifest']['sha256'],'plan':backupplan,'label':'FINAL','run_id':name,
            'separate_mac_disk':True,'F_FULLFSYNC':True,'independent_member_readback':True,'members_verified':len(files)}
    for ep in plans.values():ep['existing_input_physical_backup']=copy.deepcopy(pairs)
    docs[owner.OPS['path']]={'private_operator_path':str(owner.SELF),'backup_authority_schema':owner.AUTHORITY_SCHEMA,
        'names':owner.NAMES,'model_contract_sha256':digest,'training_scope':owner.TRAINING_SCOPE,'data_scope':owner.DATA_SCOPE,
        'frozen_parent':owner.PARENT,'frozen_recovery_adapter':owner.FROZEN_RECOVERY,'frozen_dynamic_adapter':owner.FROZEN_DYNAMIC,
        'SOURCE_manifest_exception':owner.MANIFEST,'source_preparation_authorized':True,
        **dict.fromkeys(('actual_pack_or_mac_execution_authorized_by_this_document','numerical_execution_authorized',
            'training_authorized','TEST_authorized','reboot_actions_authorized','input_payload_recopy_authorized'),False)}
    docs[owner.DATA_SCOPE['path']]={};docs[owner.TRAINING_SCOPE['path']]={}
    def make(role,label='SOURCE'):
        ep=plans[role];name=owner.NAMES[role];binding=ref(owner.E/(name+'_BACKUP_PLAN.json'))
        authority={'schema_version':owner.AUTHORITY_SCHEMA,'name':name,'run_id':name,'role':role,'model_function':owner.MODEL,
            'source_commit':ep['source_commit'],'source_qualification':ep['source_qualification'],'scope_authorization':owner.scope(role),
            'physical_backup_scope':owner.OPS,'backup_operator':ref(owner.SELF),'backup_parent':owner.PARENT,'backup_cores':owner.CORES,
            'frozen_recovery_adapter':owner.FROZEN_RECOVERY,'frozen_dynamic_adapter':owner.FROZEN_DYNAMIC,'execution_plan':bindings[role]}
        docs[binding['path']]=authority
        node={'scope_authorization':owner.scope(role),'source_qualification':ep['source_qualification'],
            'jobs':{role:{'stage':ep['stage'],'plan':bindings[role]}}}
        gate={'status':'PREPARED_NOT_ADMITTED'if label=='SOURCE'else'COMPLETE_CONSUMED_REVIEW_FINAL_PENDING',
            'plan':bindings[role],'source_qualification':ep['source_qualification'],'max_invocations':1,
            'claimed_invocations':int(label=='FINAL'),'completed_invocations':int(label=='FINAL'),'remaining_invocations':0,
            **dict.fromkeys(('execution_authorized','training_authorized','bounded_optimizer_updates_authorized','scientific_fit_authorized','TEST_authorized','relaunch_authorized'),False)}
        work=node if role=='initial'else{'training_campaign':node}
        policyref=ref(owner.R/'NEXT_RUN_POLICY.json');docs[policyref['path']]={**dict.fromkeys(owner.FLAGS,False),
            ep['stage']:gate,'current_work':{'direction_low_adverse_work':{'dynamic_state_transition_work':work}}}
        completion=None
        if label=='SOURCE':required=[binding,policyref,*owner.source_refs(authority,lambda r:docs[r['path']]),owner.MANIFEST]
        else:
            completion={n[:-5].lower():ref(owner.E/name/n)for n in owner.OUTPUTS[role]if n.endswith('.json')}
            generated=owner._generated(ep,results[role],lambda r:docs[r['path']])
            required=[binding,bindings[role],policyref,*completion.values(),*[{'path':p,'sha256':h}for p,h in generated.items()]]
        conf={'run_id':name,'label':label,'plan':binding,'completion':completion,'files':list({r['path']:r for r in required}.values())}
        return conf,ref(owner.E/(name+'_'+label+'_CONFIGURATION.json')),lambda r:docs[r['path']],docs,ep,results[role]
    return make


def validate(case):
    conf,binding,read,*_=case
    return owner.configuration(conf,binding,read,SimpleNamespace(validate_member_path=owner.scoped_member_validator(generic)),'a'*64)


@pytest.mark.parametrize('role',list(owner.NAMES))
def test_exact_SOURCE_closes_metadata_reboot_and_actual_physical_parents(campaign,role):
    case=campaign(role);_,_,_,wanted,generated=validate(case)
    assert generated=={}and all(Path(p).suffix not in('.npz','.pt','.npy','.parquet')for p in wanted)
    assert all(v['path']in wanted for v in case[4]['metadata']['physical_reboot_dependencies'])
    assert owner.FROZEN_RECOVERY['path']in wanted and owner.FROZEN_DYNAMIC['path']in wanted


@pytest.mark.parametrize('role',list(owner.NAMES))
def test_exact_FINAL_keeps_only_own_outputs_with_closed_gate(campaign,role):
    case=campaign(role,'FINAL');_,_,_,wanted,generated=validate(case)
    root=owner.E/owner.NAMES[role]
    assert set(generated)=={str(root/n)for n in owner.OUTPUTS[role]if n.endswith(('.pt','.npz'))}
    assert not(set(generated)&{v['path']for v in case[4]['inputs'].values()})
    assert not any(Path(p).suffix in('.pt','.npz')and p not in generated for p in wanted)


@pytest.mark.parametrize('fault',['old_DATA','old_INITIAL','unknown_role','wrong_schema','wrong_model','model_digest',
    'training_gate','global_training','missing_reboot','reboot_payload','missing_reboot_member','missing_owner',
    'missing_parent','wrong_data_parent','wrong_initial_parent','source_payload','traversal'])
def test_SOURCE_rejects_unknown_routes_weakened_gates_or_incomplete_closure(campaign,fault):
    case=campaign('cold');conf,binding,read,docs,ep,_=case
    policy=docs[str(owner.R/'NEXT_RUN_POLICY.json')]
    if fault=='old_DATA':conf['run_id']='M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_002'
    elif fault=='old_INITIAL':conf['run_id']='M5_DYNAMIC_STATE_TRANSITION_INITIAL_20261209_001'
    elif fault=='unknown_role':ep['role']='DEV'
    elif fault=='wrong_schema':ep['schema_version']=owner.INITIAL_SCHEMA
    elif fault=='wrong_model':ep['model_function']='native_m5_joint_state_path'
    elif fault=='model_digest':ep['metadata']['model_contract']['contract_sha256']='f'*64
    elif fault=='training_gate':policy[ep['stage']]['training_authorized']=True
    elif fault=='global_training':policy['training_enabled']=True
    elif fault=='missing_reboot':ep['metadata']['physical_reboot_dependencies']=[]
    elif fault=='reboot_payload':ep['metadata']['physical_reboot_dependencies']=[ref(owner.E/'INPUT.npz')]
    elif fault=='missing_reboot_member':conf['files']=[v for v in conf['files']if v!=ep['metadata']['physical_reboot_dependencies'][0]]
    elif fault=='missing_owner':conf['files']=[v for v in conf['files']if v!=ep['operator']]
    elif fault=='missing_parent':conf['files']=[v for v in conf['files']if v!=next(iter(ep['existing_input_physical_backup'].values()))['receipt']]
    elif fault in('wrong_data_parent','wrong_initial_parent'):
        name='M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_002'if fault=='wrong_data_parent'else owner.NAMES['initial']
        pair=ep['existing_input_physical_backup'][name];docs[pair['manifest']['path']]['run_id']='FOREIGN'
        docs[pair['receipt']['path']]['run_id']='FOREIGN'
    elif fault=='source_payload':conf['files'].append(ep['inputs']['warm_checkpoint'])
    elif fault=='traversal':conf['files'].append(ref('/home/andre2/GX1_RUNS/../FOREIGN.json'))
    with pytest.raises(ValueError):validate(case)


@pytest.mark.parametrize('fault',['failed_terminal','null_source','wrong_counts','extra_payload','wrong_checkpoint',
    'wrong_proof','same_process','open_gate','partial_completion','unsupported_initial_claim'])
def test_FINAL_does_not_relabel_failure_or_false_restore(campaign,fault):
    role='initial'if fault=='unsupported_initial_claim'else'cold';case=campaign(role,'FINAL');conf,_,_,docs,ep,result=case
    if fault=='failed_terminal':docs[str(owner.E/owner.NAMES[role]/'TERMINAL.json')]['status']='FAILED_CONSUMED'
    elif fault=='null_source':result['source_unchanged']=None
    elif fault=='wrong_counts':result['counts']=dict(result['counts'],optimizer_updates=0)
    elif fault=='extra_payload':conf['files'].append(ref(owner.E/'FOREIGN.pt'))
    elif fault=='wrong_checkpoint':result['checkpoints']['REPLAYED_CURSOR002']['checkpoint']=ref(owner.E/'FOREIGN.pt')
    elif fault=='wrong_proof':result['checkpoints']['REPLAYED_CURSOR002']['receipt_document']['proof']['model_state']='c'*64
    elif fault=='same_process':result['checkpoints']['REPLAYED_CURSOR002']['receipt_document']['parent_process']={'pid':1}
    elif fault=='open_gate':docs[str(owner.R/'NEXT_RUN_POLICY.json')][ep['stage']]['remaining_invocations']=1
    elif fault=='partial_completion':conf['completion'].pop('replayed_cursor002_receipt')
    elif fault=='unsupported_initial_claim':result['readout']['actual_device_70_outputs_match_factory_exactly']=False
    with pytest.raises(ValueError):validate(case)


def test_manifest_exception_is_exact_for_both_frozen_kernels_and_historical_routes_stay_closed(tmp_path):
    for _ in('pack','mac'):
        check=owner.scoped_member_validator(generic)
        check(owner.MANIFEST['path'],owner.MANIFEST['sha256'],'SOURCE',{})
        for path,digest,label in[(owner.MANIFEST['path'],'b'*64,'SOURCE'),
            (owner.MANIFEST['path'],owner.MANIFEST['sha256'],'FINAL'),
            (owner.MANIFEST['path'].replace('MANIFEST.json','OTHER.json'),owner.MANIFEST['sha256'],'SOURCE')]:
            with pytest.raises(ValueError):check(path,digest,label,{})
    p=tmp_path/'untrusted.py';p.write_text('raise AssertionError("must not import")');link=tmp_path/'link.py';link.symlink_to(p)
    with pytest.raises(ValueError):owner.physical(link)
    with pytest.raises(ValueError,match='FROZEN_PARENT_SHA'):owner.bind_parent(p)


# New direction-path namespace: genuine DATA metadata, never an NPZ/model open.
DIRECTION_SOURCE=owner.E/'gx1_direction_path_campaign_backup_20261209_001.py'
direction_spec=importlib.util.spec_from_file_location('gx1_direction_path_campaign_backup_test_owner',DIRECTION_SOURCE)
direction_owner=importlib.util.module_from_spec(direction_spec);direction_spec.loader.exec_module(direction_owner)


def _direction_data_spec():
    path=owner.E/'M5_DIRECTION_PATH_DATA_20261209_001'/'RESULT.json'
    return json.loads(path.read_text())['model_contract']


def test_direction_path_campaign_accepts_actual_2321_DATA_and_rejects_old_model_namespace():
    spec=_direction_data_spec()
    assert direction_owner.model_contract({'metadata':{'model_contract':spec}})==spec
    assert direction_owner.MODEL_SHA=='ce310ac883c69b2a83522cebaf2891c54e397df92772025518b044d51e644641'
    assert direction_owner.MODEL!=owner.MODEL and direction_owner.DATA_SCOPE!=owner.DATA_SCOPE
    assert direction_owner.NAMES['initial']=='M5_DIRECTION_PATH_INITIAL_20261209_001'
    assert direction_owner.TRAINING_SCOPE['sha256']=='1c3b25fb5b6e310af7b7e3fcc039a9faadd374a9e704067ad7ae225856508606'
    with pytest.raises(ValueError):owner.model_contract({'metadata':{'model_contract':spec}})


@pytest.mark.parametrize('fault',['old50_M','wrong_outputs','wrong_rows','wrong_model'])
def test_direction_path_campaign_rejects_resealed_wrong_training_identity(monkeypatch,fault):
    spec=_direction_data_spec()
    if fault=='old50_M':spec['direction_path_fit_statistics']['global_TRAIN_M']=11931025
    elif fault=='wrong_outputs':spec['raw_scalar_outputs']=70
    elif fault=='wrong_rows':spec['direction_path_task_contract']['rows']=354549
    else:spec['model_function']=owner.MODEL
    spec.pop('contract_sha256')
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    spec['contract_sha256']=digest;monkeypatch.setattr(direction_owner,'MODEL_SHA',digest)
    with pytest.raises(ValueError):direction_owner.model_contract({'metadata':{'model_contract':spec}})
