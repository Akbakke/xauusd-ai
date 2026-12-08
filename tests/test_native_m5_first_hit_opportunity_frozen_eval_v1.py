"""Synthetic DEV contract/score and exact frozen-route boundaries; no payload."""
import copy,json,math,sys,unittest
from pathlib import Path
from unittest import mock
import numpy as np
from gx1.contracts import market_state_native_m5_targets_v1 as canonical
from gx1.contracts import native_m5_horizon_path_targets_v1 as path_targets
from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as target
from gx1.contracts import native_m5_first_hit_opportunity_frozen_eval_v1 as e

SOURCE_REF={'path':'/synthetic/DEV_JUNE_SOURCE_TARGETS.npz','sha256':'a'*64}
SOURCE_CERT_REF={'path':'/synthetic/DEV_JUNE_SOURCE_CERTIFICATE.json','sha256':'b'*64}
COMPACT_REF={'path':'/synthetic/DEV_JUNE_TARGETS.npz','sha256':'c'*64}


def train_fixture():
    h=48;n=98;base=int(np.datetime64('2021-01-04T12:00','ns').astype(np.int64))
    issue=base+np.arange(n,dtype=np.int64)*target.TICK_NS;bars=np.tile([100.,100.2,99.8,100.],(n,h,1))
    for side in range(2):
        for j in range(h):bars[side*h+j,j]=[99.9,100.8,99.7,100.5]if side==0 else[100.1,100.3,99.2,99.5]
    y=np.empty((n,h,7),np.float64);y[:,:,0]=bars[:,:,3]-100.
    for row in range(n):
        for side,direction in enumerate((1,-1)):
            facts=canonical.issue_path_excursion_prefix_bounds(bars[row],100.,direction=direction)
            for c,key in enumerate(('mfe_price','pre_mfe_mae_lower_price','pre_mfe_mae_upper_price')):y[row,:,1+side*3+c]=facts[key]
    a={'issue_ns':issue,'source_rows':10+np.arange(n,dtype=np.int64)*2,'target_atr':y,'target_mask':np.ones_like(y,bool),
       'target_available_ns':np.broadcast_to(issue[:,None,None]+np.arange(1,49)[None,:,None]*target.TICK_NS,y.shape).copy()}
    cert=path_targets.make_target_certificate(a,horizon_minutes=e.HORIZONS,lower_ns=base,upper_ns=e.TRAIN_UPPER_NS,
        source_ref={'path':'/synthetic/MODEL_TARGETS.npz','sha256':'d'*64})
    task=target.define_task(cert);ledger=target.derive_targets(a,cert)
    own=target.make_target_certificate(ledger,task,{'path':'/synthetic/FIRST_HIT_TARGETS.npz','sha256':'e'*64})
    stats=target.fit_statistics(ledger,task,own)
    assert stats['status']=='QUALIFIED'
    return task,own,stats


def dev_fixture():
    n=e.REGISTERED_ROWS;issue=e.LOWER_NS+np.arange(n,dtype=np.int64)*target.TICK_NS
    y=np.full((n,48,7),np.nan);known=np.zeros_like(y,bool);available=np.full(y.shape,-1,np.int64)
    for row,side in((0,0),(1,1)):
        known[row]=True;y[row]=0.;y[row,:,1]=.6 if side==0 else .1;y[row,:,4]=.1 if side==0 else .6
        y[row,:,3]=y[row,:,4];y[row,:,6]=y[row,:,1]
        available[row]=issue[row]+np.arange(1,49)[:,None]*target.TICK_NS
    return {'issue_ns':issue,'source_rows':100+np.arange(n,dtype=np.int64)*3,'target_atr':y,'target_mask':known,'target_available_ns':available}


def fake_plan(role,rows=e.REGISTERED_ROWS):
    name=e.NAMES[role];inputs={k:{'path':'/synthetic/'+k+'.json','sha256':'a'*64}for k in e.INPUTS[role]}
    inputs['scope_authorization']=e.SCOPE.copy()
    for k in('feature_archive','raw_tape','eval_arrays'):
        if k in inputs:inputs[k]['path']='/synthetic/'+k+'.npz'
    if 'checkpoint'in inputs:inputs['checkpoint']['path']='/synthetic/FINAL003694.pt'
    p={'name':name,'stage':name.lower(),'schema_version':e.SCHEMA,'kind':'native_m5_first_hit_opportunity_frozen_eval',
       'model_function':e.MODEL_FUNCTION,'profile':e.profile(role),'role':role,'output_root':str(e.EVIDENCE/name),'max_invocations':1,
       'inputs':inputs,'source_owners':{e.WORKER:'a'*64},'operator':{'path':str(e.REPO/e.WORKER),'sha256':'a'*64},
       'source_qualification':{'path':str(e.EVIDENCE/'SYNTHETIC_SOURCE_QUALIFICATION.json'),'sha256':'b'*64},
       'metadata':{'rows':rows,'runtime':{'source_commit':'synthetic','observed_utc':'then'}},
       'execution':e.execution_profile(role),'limits':e.role_limits(role,rows),'output_names':e.output_names(role)}
    p.update({k:False for k in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized',
       'run_authority','M1_used','GC_used','TEST_read_allowed','Entry_Exit_broker_orders_spending_promotion_authority')})
    p['physical_io']=e.physical_io(p);return p


class FirstHitFrozenEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task,cls.fit,cls.stats=train_fixture()
        cls.scope={'reference':e.SCOPE.copy(),'value':json.loads(Path(e.SCOPE['path']).read_text())}
    def bundle(self):
        a=dev_fixture();sc=e.make_source_certificate(a,SOURCE_REF)
        c=e.metadata(task_contract=self.task,FIT_target_certificate=self.fit,fit_statistics=self.stats,
            source_certificate=sc,source_certificate_ref=SOURCE_CERT_REF,scope=self.scope)
        out,cert,proof=e.project(source_arrays=a,source_certificate=sc,contract=c,source_ref=COMPACT_REF)
        return a,sc,c,out,cert,proof
    def test_honest_DEV_population_separate_TRAIN_tuple_and_source_count_closure(self):
        a,sc,c,out,cert,proof=self.bundle();task,checked,stats=e.require_score_data(self.task,cert,self.stats,targets=out)
        self.assertIs(task,self.task);self.assertIs(stats,self.stats);self.assertIs(checked,cert)
        self.assertEqual(sc['population_role'],cert['population_role']);self.assertEqual(sc['population_role'],'DEV_JUNE2026')
        self.assertNotIn('fit_cutoff_ns',cert);self.assertEqual(task['fit_cutoff_ns'],e.TRAIN_UPPER_NS)
        self.assertEqual(c['evaluation_trajectory_denominator'],2*len(a['issue_ns']));self.assertNotEqual(c['evaluation_trajectory_denominator'],stats['global_trajectory_denominator'])
        self.assertEqual(set(out),set(target.TARGET_KEYS));self.assertTrue(all(not x.flags.writeable for x in out.values()))
        self.assertEqual(cert['batch_support']['batches'],63);self.assertEqual(cert['batch_support']['tail_rows'],72)
        self.assertEqual(cert['batch_support']['event_counts'][0],[1,1]);self.assertTrue(proof['all_issue_axis_and_UNKNOWN_preserved'])
    def test_project_before_publication_has_no_placeholder_reference_or_second_derivation(self):
        a,sc,c,_,_,_=self.bundle()
        with mock.patch.object(target,'derive_prefix_ledger_arrays',wraps=target.derive_prefix_ledger_arrays)as derive:
            out,absent,proof=e.project(source_arrays=a,source_certificate=sc,contract=c)
            self.assertIsNone(absent);self.assertIsNone(proof['target_certificate_sha256'])
            cert=e.make_target_certificate(out,c,COMPACT_REF);self.assertEqual(derive.call_count,1)
        self.assertEqual(cert['source_ref'],COMPACT_REF)
    def test_source_wrong_role_counts_nonempty_clock_and_mutated_bytes_denied(self):
        a,sc,c,_,_,_=self.bundle()
        for fault in('TRAIN','counts','July','empty_path'):
            with self.subTest(fault=fault):
                b={k:v.copy()for k,v in a.items()};s=copy.deepcopy(sc)
                if fault=='TRAIN':s['population_role']='TRAIN'
                elif fault=='counts':s['known_counts'][0][1]+=1
                elif fault=='July':b['issue_ns'][-1]=e.UPPER_NS
                else:
                    b['issue_ns'][0]=int(np.datetime64('2026-06-05T22:00','ns').astype(np.int64));b['issue_ns'][1:]=b['issue_ns'][0]+np.arange(1,len(b['issue_ns']))*target.TICK_NS
                    endpoint=b['issue_ns'][:,None,None]+np.arange(1,49)[None,:,None]*target.TICK_NS
                    b['target_available_ns']=np.where(b['target_mask'],endpoint,-1).astype(np.int64)
                if fault in('TRAIN','counts'):
                    s=e._seal({k:v for k,v in s.items()if k!='contract_sha256'})
                    with self.assertRaisesRegex(ValueError,'HONEST_DEV_SOURCE_IDENTITY'if fault=='TRAIN'else'SOURCE_SUPPORT_TOTALS'):e.metadata(task_contract=self.task,FIT_target_certificate=self.fit,fit_statistics=self.stats,source_certificate=s,source_certificate_ref=SOURCE_CERT_REF,scope=self.scope)
                else:
                    with self.assertRaisesRegex(ValueError,'MODEL_ARRAY_AXES'if fault=='July'else'SOURCE_NONEMPTY_PATH'):e.make_source_certificate(b,SOURCE_REF)
        a['target_atr'][0,0,1]+=.01
        with self.assertRaisesRegex(ValueError,'DEV_SOURCE_BYTES_AND_COUNTS'):e.project(source_arrays=a,source_certificate=sc,contract=c)
    def test_immature_monthend_tail_keeps_every_registered_issue(self):
        a=dev_fixture();a['issue_ns'][-1]=e.UPPER_NS-target.TICK_NS;sc=e.make_source_certificate(a,SOURCE_REF)
        c=e.metadata(task_contract=self.task,FIT_target_certificate=self.fit,fit_statistics=self.stats,source_certificate=sc,source_certificate_ref=SOURCE_CERT_REF,scope=self.scope)
        out,cert,_=e.project(source_arrays=a,source_certificate=sc,contract=c,source_ref=COMPACT_REF)
        self.assertEqual(len(out['issue_ns']),e.REGISTERED_ROWS);self.assertEqual(out['issue_ns'][-1],a['issue_ns'][-1])
        self.assertEqual(out['risk_end_lead'][-1].tolist(),[0,0]);self.assertEqual(out['censor_code'][-1].tolist(),[3,3])
        self.assertTrue(np.isnan(out['risk_mark_atr'][-1]).all());self.assertEqual(cert['batch_support']['tail_rows'],72)
    def test_scope_and_TRAIN_statistics_seal_unchanged_no_new_fits(self):
        a,sc,_,_,_,_=self.bundle();before=copy.deepcopy(self.stats);wrong=copy.deepcopy(self.scope);wrong['value']['training_authorized']=True
        with self.assertRaisesRegex(ValueError,'EXACT_SOURCE_SCOPE'):e.metadata(task_contract=self.task,FIT_target_certificate=self.fit,fit_statistics=self.stats,source_certificate=sc,source_certificate_ref=SOURCE_CERT_REF,scope=wrong)
        wrong=copy.deepcopy(self.stats);wrong['rows']=6024
        with self.assertRaisesRegex(ValueError,'STATISTICS_SEAL'):e.metadata(task_contract=self.task,FIT_target_certificate=self.fit,fit_statistics=wrong,source_certificate=sc,source_certificate_ref=SOURCE_CERT_REF,scope=self.scope)
        self.assertEqual(self.stats,before)
    def test_actual_B96_support_bounds_failclosed_without_rewriting_TRAIN_counts(self):
        _,_,_,out,cert,_=self.bundle();opened=target.declared_open_mask(out['issue_ns'],e.HORIZONS)
        exposure=copy.deepcopy(self.stats['hazard_exposure_counts']);events=copy.deepcopy(self.stats['event_counts'])
        duplicate={k:v.copy()for k,v in out.items()}
        for key in('risk_end_lead','event_lead','first_observed_positive_lead','risk_mark_atr','risk_mark_available_ns','risk_prefix_available_ns','censor_code'):duplicate[key][2]=duplicate[key][0]
        with self.assertRaisesRegex(ValueError,'DEV_BATCH_EXCEEDS_FROZEN_TRAIN_SUPPORT'):e.batch_support(duplicate,opened,exposure,events)
        self.assertEqual(events,self.stats['event_counts']);self.assertGreater(cert['batch_support']['all_null_batches'],0)
    def test_compact_unknown_sentinels_and_sealed_support_tampering_denied(self):
        _,_,_,out,cert,_=self.bundle()
        a={k:v.copy()for k,v in out.items()};a['risk_mark_atr'][-1]=0.
        with self.assertRaises(ValueError):e.require_score_data(self.task,cert,self.stats,targets=a)
        bad=copy.deepcopy(cert);bad['batch_support']['mark_counts'][0][0]=0;bad=e._seal({k:v for k,v in bad.items()if k!='contract_sha256'})
        with self.assertRaisesRegex(ValueError,'DEV_SUPPORT_AND_TRAIN_BOUNDS'):e.require_score_data(self.task,bad,self.stats)
    def test_scores_own_DEV_2N_frozen_F64_and_INITIAL_F32_true_event_cohorts(self):
        _,_,_,out,cert,_=self.bundle();support=cert['batch_support'];ex=np.asarray(support['hazard_exposure_counts']);ev=np.asarray(support['event_counts'])
        raw_h=np.zeros((48,2,2));pred=np.array([.25,.5])
        for side in range(2):
            for j in range(48):
                truth=out['risk_mark_atr'][out['event_lead'][:,side]==j+1,side];raw_h[j,side]=((pred-truth)**2).sum(axis=0)
        rms=np.asarray(self.stats['global_mark_rms_atr_float64']);raw=raw_h.sum(axis=0);norm=(raw_h/(rms[None]**2)).sum(axis=0)
        total={k:np.asarray(support[k])for k in('hazard_exposure_counts','event_counts','mark_counts')}
        total.update(observed_prefix_NLL_sums=ex*math.log(2),per_horizon_raw_mark_squared_sums=raw_h,raw_mark_squared_sums=raw,normalized_mark_squared_sums=norm)
        initial=e._seal({'schema_version':'gx1_native_m5_first_hit_opportunity_v1','model_function':e.MODEL_FUNCTION,
            'task_contract_sha256':self.task['contract_sha256'],'target_certificate_sha256':self.fit['contract_sha256'],
            'fit_statistics_sha256':self.stats['contract_sha256'],'factory_latent_bias_float32':self.stats['factory_latent_bias_float32'],
            'factory_decoded_mark_mean_atr_float32':self.stats['factory_decoded_mark_mean_atr_float32']})
        report=e.score_report(total,targets=out,task_contract=self.task,target_certificate=cert,fit_statistics=self.stats,initial_model_contract=initial)
        refs=report['references'];expected=(float((ex*math.log(2)).sum())+.5*float(norm.sum()))/(2*e.REGISTERED_ROWS)
        self.assertAlmostEqual(refs['model_F32']['objective'],expected,14)
        for ref in refs.values():
            self.assertEqual(ref['denominator'],2*e.REGISTERED_ROWS);self.assertEqual(ref['event_counts'],support['event_counts'])
            self.assertEqual(np.asarray(ref['per_horizon_raw_mark_squared_sums']).shape,(48,2,2));self.assertTrue(math.isfinite(ref['objective']))
        self.assertTrue(report['reference_cohorts_are_own_DEV_not_copied_TRAIN_scores']);self.assertFalse(report['batch_scaled_losses_averaged'])
        self.assertTrue(all(x['within_bound']for x in report['per_H_global_mark_SSE_closures']))
        total['normalized_mark_squared_sums']=norm+1.
        with self.assertRaisesRegex(ValueError,'PER_H_GLOBAL_COMPONENT_CLOSURE'):e.score_report(total,targets=out,task_contract=self.task,target_certificate=cert,fit_statistics=self.stats,initial_model_contract=initial)
    def test_pure_target_and_score_contract_introduces_no_Torch_or_payload_IO(self):
        before={x for x in sys.modules if x=='torch'or x.startswith('torch.')}
        with mock.patch.object(np,'load',side_effect=AssertionError('NO_NPZ')),mock.patch.object(Path,'read_bytes',side_effect=AssertionError('NO_FILE_BYTES')):
            self.bundle()
        self.assertEqual({x for x in sys.modules if x=='torch'or x.startswith('torch.')},before)
    def test_normative_roles_profiles_names_limits_outputs_and_dynamic_tail(self):
        self.assertEqual(e.ROLES,('data','frozen'));self.assertEqual(e.NAMES['frozen'],'M5_FIRST_HIT_DEV_JUNE_FROZEN_20261207_002')
        for role in e.ROLES:
            limits=e.role_limits(role,193);self.assertTrue(all(type(v)is int for v in limits.values()))
            for key in e.ZERO_WORK:self.assertEqual(limits[key],0)
            self.assertEqual(limits['NN_forwards'],0 if role=='data'else 3)
            self.assertEqual(e.execution_profile(role)['outer_seconds']-e.execution_profile(role)['internal_seconds'],30)
            self.assertEqual(len(e.output_names(role)),9 if role=='data'else 7)
        for bad in('initial','inference','warm','cold','sci',True):
            with self.assertRaises(ValueError):e.profile(bad)
        with self.assertRaises(ValueError):e.role_limits('frozen',True)
    def test_launch_facts_exact_IO_and_zero_update_authority(self):
        import tempfile
        with tempfile.TemporaryDirectory(prefix='gx1-june-contract-fixture-')as directory,mock.patch.object(e,'EVIDENCE',Path(directory)):
            for role in e.ROLES:
                p=fake_plan(role);path=e.EVIDENCE/(e.NAMES[role]+'_PLAN.json')
                with mock.patch.object(e,'read_plan',return_value=p):self.assertEqual(e.launch_facts(path,'a'*64)['role'],role)
                self.assertEqual(p['physical_io']['total_payload_opens'],13 if role=='data'else 14)
                for fault in('optimizer','role','input','deadline'):
                    q=copy.deepcopy(p)
                    if fault=='optimizer':q['training_authorized']=True
                    elif fault=='role':q['role']='initial'
                    elif fault=='input':q['inputs'].pop('initial_result')
                    else:q['execution']['internal_seconds']+=1
                    with mock.patch.object(e,'read_plan',return_value=q),self.assertRaises(ValueError):e.launch_facts(path,'a'*64)
    def test_execution_metadata_only_CPU_or_frozen200W_and_mixed_route_denials(self):
        import tempfile
        with tempfile.TemporaryDirectory(prefix='gx1-june-contract-fixture-')as directory,mock.patch.object(e,'EVIDENCE',Path(directory)):
            for role in e.ROLES:
                p=fake_plan(role);path=e.EVIDENCE/(e.NAMES[role]+'_PLAN.json');sha='a'*64;env=e.environment_binding(path,sha,role)
                b={'plan':{'path':str(path),'sha256':sha},'plan_value':p,'preflight':True,'output_root':p['output_root'],
                   'policy':{},'payload_guard':{'physical_payload_opens':{}},'documents':{},'live_runtime':p['metadata']['runtime']}
                kwargs={'bound_metadata':b,'environ':env,'argv':[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256',sha,'--preflight'],
                    'executable':str(e.REPO/'.venv/bin/python'),'cwd':str(e.REPO),'producer_check':lambda:{'class':'producer'},
                    'trainer_check':lambda:{'class':'trainer'},'power_check':lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':200}}
                with mock.patch.object(e,'read_plan',return_value=p):
                    proof=e.require_execution(path,sha,role,**kwargs);self.assertFalse(proof['training_authority_granted']);self.assertEqual(proof['optimizer_update_limit'],0)
                    bad={**env,'GX1_NATIVE_UNRELATED':'true'}
                    with self.assertRaisesRegex(ValueError,'EXACT_PROTECTED_ENV'):e.require_execution(path,sha,role,**{**kwargs,'environ':bad})
                    if role=='frozen':
                        with self.assertRaisesRegex(ValueError,'SIGNED_AND_NVML_ACTUAL_200W'):e.require_execution(path,sha,role,**{**kwargs,'power_check':lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':250}})




def first_side_plan_fixture():
    p=fake_plan('frozen');p.update(name=e.FIRST_SIDE_NAME,stage=e.FIRST_SIDE_NAME.lower(),schema_version=e.FIRST_SIDE_SCHEMA,
        kind=e.FIRST_SIDE_KIND,model_function=e.FIRST_SIDE_MODEL,profile=e.FIRST_SIDE_PROFILE,role='frozen',
        output_root=str(e.EVIDENCE/e.FIRST_SIDE_NAME),recipe=copy.deepcopy(e.old_execution.RECIPE))
    p['inputs']={k:{'path':'/synthetic/'+k+'.json','sha256':'a'*64}for k in e.FIRST_SIDE_INPUTS}
    p['inputs'].update(scope_authorization=e.FIRST_SIDE_SCOPE.copy(),checkpoint=e.FIRST_SIDE_CHECKPOINT.copy(),
        parent_scientific_plan=e.FIRST_SIDE_SCI_PLAN.copy(),parent_scientific_result=e.FIRST_SIDE_SCI_RESULT.copy())
    for k in('feature_archive','eval_arrays'):p['inputs'][k]['path']='/synthetic/'+k+'.npz'
    p['source_owners']={e.WORKER:'a'*64,**{'synthetic_owner_'+str(i)+'.py':'a'*64 for i in range(295)}}
    p['metadata'].update(rows=6024,known_first_cells=267100,numerical_kernel=e.FIRST_SIDE_KERNEL.copy(),
        model_contract={'contract_sha256':e.FIRST_SIDE_MODEL_SHA})
    p['limits']=e.first_side_role_limits();p['physical_io']=e.first_side_physical_io(p);return p


class FirstSideJuneRouteTests(unittest.TestCase):
    def launch(self,p):
        with mock.patch.object(e,'read_plan',return_value=p),mock.patch.object(Path,'exists',return_value=False),mock.patch.object(Path,'is_symlink',return_value=False):
            return e.launch_facts(e.EVIDENCE/(e.FIRST_SIDE_NAME+'_PLAN.json'),'a'*64)
    def test_first_side_distinct_identity_and_old_study_namespace_route(self):
        p=first_side_plan_fixture();facts=self.launch(p)
        self.assertEqual(facts['name'],e.FIRST_SIDE_NAME);self.assertEqual(facts['role'],'frozen')
        self.assertNotEqual(p['schema_version'],e.SCHEMA);self.assertNotEqual(p['model_function'],e.MODEL_FUNCTION)
        self.assertEqual(len(p['inputs']),25);self.assertEqual(p['physical_io']['total_payload_opens'],14)
    def test_first_side_identity_schema_model_scope_and_checkpoint_faults(self):
        faults=(('schema_version',e.SCHEMA),('model_function',e.MODEL_FUNCTION),('kind','native_m5_first_hit_opportunity_frozen_eval'),('role','data'),('name',e.NAMES['frozen']))
        for key,value in faults:
            p=first_side_plan_fixture();p[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.launch(p)
        for key,value in(('scope_authorization',e.SCOPE),('checkpoint',{'path':e.FIRST_SIDE_CHECKPOINT['path'],'sha256':'0'*64})):
            p=first_side_plan_fixture();p['inputs'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.launch(p)
    def test_first_side_june_geometry_is_63_B96_tail72_and_own_M(self):
        self.assertEqual(e.first_side_batch_geometry(),{'rows':6024,'batch_rows':96,'batches':63,'tail_rows':72,'horizon_count':48,'dense_prediction_cells':289152,'known_first_cells':267100})
        for key,value in(('rows',6023),('rows',True),('known_first_cells',15612859),('numerical_kernel',{'path':e.FIRST_SIDE_KERNEL['path'],'sha256':'0'*64})):
            p=first_side_plan_fixture();p['metadata'][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):self.launch(p)
    def test_first_side_exact_resources_counts_and_zero_authority(self):
        for key,value in(('optimizer_updates',1),('NN_forwards',64),('forward_rows',6025),('target_statistics_fits',1),('TEST_rows',1),('SCORE_rows',1),('checkpoint_loads',True)):
            p=first_side_plan_fixture();p['limits'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.launch(p)
        for key in('training_authorized','scientific_fit_authorized','bounded_optimizer_updates_authorized','TEST_authorized'):
            p=first_side_plan_fixture();p[key]=True
            with self.subTest(key=key),self.assertRaises(ValueError):self.launch(p)
        p=first_side_plan_fixture();p['execution']['memory']='4G'
        with self.assertRaises(ValueError):self.launch(p)
    def test_legacy_June002_launch_body_still_routes_independently(self):
        p=fake_plan('frozen')
        with mock.patch.object(e,'read_plan',return_value=p),mock.patch.object(Path,'exists',return_value=False),mock.patch.object(Path,'is_symlink',return_value=False),mock.patch.object(e,'first_side_launch_facts',side_effect=AssertionError('NO_FIRST_SIDE_ALIAS')):
            self.assertEqual(e.launch_facts(e.EVIDENCE/(e.NAMES['frozen']+'_PLAN.json'),'a'*64)['name'],e.NAMES['frozen'])
    def execution(self,p,*,env_change=None,args_change=None,live_change=None,payload=False,power=200):
        path=e.EVIDENCE/(e.FIRST_SIDE_NAME+'_PLAN.json');binding={'path':str(path),'sha256':'a'*64}
        env=e.first_side_environment_binding(path,'a'*64)
        if env_change:env.update(env_change)
        args=[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256','a'*64,'--preflight']
        if args_change:args=args_change(args)
        live=copy.deepcopy(p['metadata']['runtime'])
        if live_change:live.update(live_change)
        bound={'plan':binding,'plan_value':p,'preflight':True,'output_root':p['output_root'],'policy':{'path':'/synthetic/policy.json','sha256':'a'*64},
            'documents':{},'payload_guard':{'physical_payload_opens':{'/synthetic/forbidden.npz':1}if payload else{}},'live_runtime':live}
        with mock.patch.object(e,'read_plan',return_value=p),mock.patch.object(Path,'exists',return_value=False),mock.patch.object(Path,'is_symlink',return_value=False):
            return e.first_side_require_execution(path,'a'*64,bound_metadata=bound,environ=env,argv=args,executable=e.REPO/'.venv/bin/python',cwd=e.REPO,
                trainer_check=lambda:{'synthetic_guard':True},power_check=lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':power})
    def test_first_side_reuses_exact_CLI_env_runtime_power_guard(self):
        proof=self.execution(first_side_plan_fixture());self.assertEqual(proof['forward_limit'],63);self.assertEqual(proof['optimizer_update_limit'],0)
        self.assertTrue(all(proof[k]is False for k in('training_authority_granted','optimizer_authority_granted','scientific_fit_authority_granted')))
        for kwargs in({'env_change':{e.PREFIX+'_ROLE':'data'}},{'env_change':{'GX1_NATIVE_UNRELATED':'true'}},{'args_change':lambda a:[a[0],'--other',*a[2:]]},{'live_change':{'source_commit':'other'}},{'payload':True},{'power':True},{'power':250}):
            with self.subTest(kwargs=list(kwargs)),self.assertRaises(ValueError):self.execution(first_side_plan_fixture(),**kwargs)



def permuted_first_side_plan_fixture():
    p=first_side_plan_fixture();b=e.first_side_binding(e.PERMUTED_FIRST_SIDE_NAME)
    p.update(name=b['name'],stage=b['name'].lower(),output_root=str(e.EVIDENCE/b['name']))
    p['inputs'].update(scope_authorization=b['scope'],checkpoint=b['checkpoint'],parent_scientific_plan=b['scientific_plan'],parent_scientific_result=b['scientific_result'])
    p['metadata']['numerical_kernel']=b['kernel'];p['physical_io']=e.first_side_physical_io(p);return p

class PermutedFirstSideJuneRouteTests(unittest.TestCase):
    def launch(self,change=None):
        import tempfile
        with tempfile.TemporaryDirectory()as directory,mock.patch.object(e,'EVIDENCE',Path(directory)):
            p=permuted_first_side_plan_fixture()
            if change:change(p)
            path=e.EVIDENCE/(e.PERMUTED_FIRST_SIDE_NAME+'_PLAN.json')
            with mock.patch.object(e,'read_plan',return_value=p):return e.launch_facts(path,'a'*64)
    def test_exact004_binding_preserves003_and_returns_independent_refs(self):
        old=e.first_side_binding();new=e.first_side_binding(e.PERMUTED_FIRST_SIDE_NAME)
        self.assertEqual(old['name'],e.FIRST_SIDE_NAME);self.assertEqual(old['kernel'],e.FIRST_SIDE_KERNEL);self.assertFalse(old['permuted'])
        self.assertEqual(new['scope'],e.PERMUTED_FIRST_SIDE_SCOPE);self.assertTrue(new['permuted']);new['kernel']['sha256']='0'*64
        self.assertNotEqual(e.first_side_binding(e.PERMUTED_FIRST_SIDE_NAME)['kernel']['sha256'],'0'*64)
        with self.assertRaises(ValueError):e.first_side_binding('M5_FIRST_HIT_DEV_JUNE_FROZEN_20261208_005')
    def test_004_uses_same63forward14open_zero_update_envelope(self):
        facts=self.launch();self.assertEqual(facts['name'],e.PERMUTED_FIRST_SIDE_NAME);self.assertEqual(facts['role'],'frozen')
        p=permuted_first_side_plan_fixture();self.assertEqual(len(p['inputs']),25);self.assertEqual(p['limits']['NN_forwards'],63);self.assertEqual(p['limits']['optimizer_updates'],0);self.assertEqual(p['physical_io']['total_payload_opens'],14)
        self.assertIn(str(e.EVIDENCE/e.PERMUTED_FIRST_SIDE_NAME/'DEV_JUNE.npz'),p['physical_io']['per_path_open_counts'])
    def test_004_rejects003_scope_parent_checkpoint_kernel_and_authority(self):
        faults=[lambda p:p['inputs'].update(scope_authorization=e.FIRST_SIDE_SCOPE),lambda p:p['inputs'].update(parent_scientific_plan=e.FIRST_SIDE_SCI_PLAN),lambda p:p['inputs'].update(parent_scientific_result=e.FIRST_SIDE_SCI_RESULT),lambda p:p['inputs'].update(checkpoint=e.FIRST_SIDE_CHECKPOINT),lambda p:p['metadata'].update(numerical_kernel=e.FIRST_SIDE_KERNEL),lambda p:p.update(training_authorized=True),lambda p:p['limits'].update(NN_forwards=64)]
        for i,change in enumerate(faults):
            with self.subTest(fault=i),self.assertRaises(ValueError):self.launch(change)
    def test_004_reuses_exact_preflight_environment_runtime_and_signed_power(self):
        import tempfile
        with tempfile.TemporaryDirectory()as directory,mock.patch.object(e,'EVIDENCE',Path(directory)):
            p=permuted_first_side_plan_fixture();path=e.EVIDENCE/(e.PERMUTED_FIRST_SIDE_NAME+'_PLAN.json');binding={'path':str(path),'sha256':'a'*64};runtime=copy.deepcopy(p['metadata']['runtime']);env=e.first_side_environment_binding(path,'a'*64)
            args=[str(e.REPO/e.WORKER),'--plan-json',str(path),'--plan-sha256','a'*64,'--preflight'];bound={'plan':binding,'plan_value':p,'preflight':True,'output_root':p['output_root'],'policy':{},'documents':{},'payload_guard':{'physical_payload_opens':{}},'live_runtime':runtime}
            with mock.patch.object(e,'read_plan',return_value=p):
                proof=e.first_side_require_execution(path,'a'*64,bound_metadata=bound,environ=env,argv=args,executable=e.REPO/'.venv/bin/python',cwd=e.REPO,trainer_check=lambda:{},power_check=lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':200})
                self.assertEqual(proof['forward_limit'],63);self.assertEqual(proof['optimizer_update_limit'],0);self.assertFalse(proof['training_authority_granted'])
                for power in(250,True):
                    with self.subTest(power=power),self.assertRaises(ValueError):e.first_side_require_execution(path,'a'*64,bound_metadata=bound,environ=env,argv=args,executable=e.REPO/'.venv/bin/python',cwd=e.REPO,trainer_check=lambda:{},power_check=lambda _:{'exact_power_verified_before_NN':True,'target_power_limit_w':power})

if __name__=='__main__':unittest.main()
