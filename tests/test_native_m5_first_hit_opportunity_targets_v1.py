"""Pure first-hit target/statistics tests; synthetic arrays, no genuine payload."""
import copy,sys,unittest
from unittest import mock
import numpy as np
from gx1.contracts import market_state_native_m5_targets_v1 as canonical
from gx1.contracts import native_m5_horizon_path_targets_v1 as old
from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as t

H=[5,10,15]
BASE=int(np.datetime64('2021-01-04T12:00','ns').astype(np.int64))
SOURCE_REF={'path':'/synthetic/MODEL_TARGETS.npz','sha256':'a'*64}
OWN_REF={'path':'/synthetic/FIRST_HIT_TARGETS.npz','sha256':'b'*64}


def packet(paths,issue=None,cutoff=None):
    paths=np.asarray(paths,np.float64);n,h=paths.shape[:2]
    issue=BASE+np.arange(n,dtype=np.int64)*t.TICK_NS if issue is None else np.asarray(issue,np.int64)
    y=np.zeros((n,h,7),np.float64);y[:,:,0]=paths[:,:,3]-100.
    for row in range(n):
        for side,direction in enumerate((1,-1)):
            facts=canonical.issue_path_excursion_prefix_bounds(paths[row],100.,direction=direction)
            for c,key in enumerate(('mfe_price','pre_mfe_mae_lower_price','pre_mfe_mae_upper_price')):y[row,:,1+side*3+c]=facts[key]
    known=np.ones_like(y,bool);available=np.broadcast_to(issue[:,None,None]+np.arange(1,h+1)[None,:,None]*t.TICK_NS,y.shape).copy()
    arrays={'issue_ns':issue.copy(),'source_rows':7+np.arange(n,dtype=np.int64)*3,'target_atr':y,'target_mask':known,'target_available_ns':available}
    cutoff=int(issue[-1]+(h+2)*t.TICK_NS)if cutoff is None else cutoff
    if cutoff<=int(available.max()):
        immature=available>=cutoff;arrays['target_mask'][immature]=False;arrays['target_atr'][immature]=np.nan;arrays['target_available_ns'][immature]=-1
    return arrays,certificate(arrays,cutoff)


def certificate(arrays,cutoff=None):
    h=arrays['target_atr'].shape[1];cutoff=int(arrays['issue_ns'][-1]+(h+2)*t.TICK_NS)if cutoff is None else cutoff
    return old.make_target_certificate(arrays,horizon_minutes=list(range(5,5*h+1,5)),lower_ns=int(arrays['issue_ns'][0]),upper_ns=cutoff,source_ref=SOURCE_REF)


def supported_packet():
    h=3;paths=[]
    for direction in(1,-1):
        for first in range(h):
            bars=np.tile(np.array([100.,100.2,99.8,100.]),(h,1))
            bars[first]=[99.9,100.8,99.7,100.5]if direction==1 else[100.1,100.3,99.2,99.5]
            paths.append(bars)
    paths.extend([np.tile([100.,100.2,99.8,100.],(h,1))]*2)
    return packet(paths)


def qualified():
    arrays,cert=supported_packet();task=t.define_task(cert);ledger=t.derive_targets(arrays,cert)
    targetcert=t.make_target_certificate(ledger,task,OWN_REF);stats=t.fit_statistics(ledger,task,targetcert)
    return arrays,cert,task,ledger,targetcert,stats


def unknown(arrays,row,lead):
    arrays['target_mask'][row,lead,1:]=False;arrays['target_atr'][row,lead,1:]=np.nan;arrays['target_available_ns'][row,lead,1:]=-1


def writable(arrays):return {k:v.copy()for k,v in arrays.items()}


class FirstHitTargetsTests(unittest.TestCase):
    def test_late_peak_uses_first_crossing_marks_and_preserves_all_axes(self):
        arrays,cert=packet([[[100,100.6,100,100.5],[100.5,100.7,98,99],[99,102,98.5,101]]]);task=t.define_task(cert)
        ledger=t.derive_targets(arrays,cert)
        self.assertEqual(ledger['event_lead'][0,0],1);self.assertEqual(ledger['risk_end_lead'][0,0],1)
        self.assertEqual(ledger['first_observed_positive_lead'][0,0],1);self.assertEqual(ledger['risk_mark_atr'][0,0].tolist(),[0.,0.])
        self.assertEqual(arrays['target_atr'][0,2,2:4].tolist(),[2.,2.])
        self.assertEqual(ledger['risk_mark_available_ns'][0,0],BASE+t.TICK_NS);self.assertEqual(t.validate_arrays(ledger,task),1)
        for key in('issue_ns','source_rows'):self.assertTrue(np.array_equal(ledger[key],arrays[key]))
    def test_both_sides_and_inclusive_half_ATR_ignore_terminal_close(self):
        arrays,cert=packet([[[100,100.5,99.5,100],[100,100.5,99.5,100],[100,100.5,99.5,100]]])
        ledger=t.derive_targets(arrays,cert);self.assertEqual(ledger['event_lead'].tolist(),[[1,1]])
        self.assertEqual(ledger['risk_mark_atr'].tolist(),[[[0.,.5],[0.,.5]]]);self.assertTrue(np.all(arrays['target_atr'][:,:,0]==0))
        self.assertEqual(t.define_task(cert)['threshold_issue_M5_ATR14'],.5)
    def test_gap_open_upper_is_conservative_and_signed_nohit_MFE_not_clipped(self):
        arrays,cert=packet([[[100.75,101,99,100],[100,101,99,100],[100,101,99,100]]]);ledger=t.derive_targets(arrays,cert)
        self.assertEqual(ledger['risk_mark_atr'][0,0].tolist(),[0.,1.])
        arrays,cert=packet([[[99,99.4,98.8,99.2],[99,99.4,98.8,99.2],[99,99.4,98.8,99.2]]]);ledger=t.derive_targets(arrays,cert)
        self.assertLess(arrays['target_atr'][0,0,1],0);self.assertEqual(ledger['event_lead'][0,0],0);self.assertEqual(ledger['censor_code'][0,0],1)
    def test_prior_UNKNOWN_censors_event_risk_but_records_later_positive(self):
        arrays,cert=supported_packet();unknown(arrays,1,0);cert=certificate(arrays);ledger=t.derive_targets(arrays,cert)
        self.assertEqual(ledger['event_lead'][1,0],0);self.assertEqual(ledger['risk_end_lead'][1,0],0)
        self.assertEqual(ledger['first_observed_positive_lead'][1,0],2);self.assertEqual(ledger['censor_code'][1,0],3)
        self.assertTrue(np.isnan(ledger['risk_mark_atr'][1,0]).all());self.assertEqual(ledger['risk_mark_available_ns'][1,0],-1)
    def test_identified_hit_persists_later_UNKNOWN_and_other_side_right_censors(self):
        arrays,cert=packet([[[100,100.6,100,100.5],[100.5,100.7,98,99],[99,102,98.5,101]]]);unknown(arrays,0,1);cert=certificate(arrays)
        ledger=t.derive_targets(arrays,cert);self.assertEqual(ledger['event_lead'][0,0],1);self.assertEqual(ledger['risk_mark_atr'][0,0].tolist(),[0.,0.])
        self.assertEqual(ledger['risk_end_lead'][0,1],1);self.assertEqual(ledger['event_lead'][0,1],0);self.assertEqual(ledger['censor_code'][0,1],2)
        self.assertEqual(ledger['first_observed_positive_lead'][0,1],3)
    def test_cutoff_tail_keeps_every_issue_and_strict_prefix_availability(self):
        paths=np.tile(np.array([100.,100.2,99.8,100.]),(3,3,1));issue=BASE+np.arange(3,dtype=np.int64)*t.TICK_NS;cut=int(issue[-1]+t.TICK_NS)
        arrays,cert=packet(paths,issue,cut);ledger=t.derive_targets(arrays,cert)
        self.assertEqual(len(ledger['issue_ns']),3);self.assertEqual(ledger['risk_end_lead'][:,0].tolist(),[2,1,0]);self.assertEqual(ledger['censor_code'][:,0].tolist(),[2,2,3])
        self.assertTrue(np.all(ledger['risk_prefix_available_ns'][ledger['risk_end_lead']>0]<cut))
    def test_weekly_declared_closed_slots_skip_exposures_without_new_calendar(self):
        friday=int(np.datetime64('2021-01-08T21:55','ns').astype(np.int64));issue=np.array([friday,friday+7*86400*10**9],np.int64)
        paths=np.tile(np.array([100.,100.2,99.8,100.]),(2,3,1));arrays,cert=packet(paths,issue);clock=t.declared_open_mask(issue,H)
        self.assertEqual(clock.tolist(),[[True,False,False],[True,False,False]])
        task=t.define_task(cert);ledger=t.derive_targets(arrays,cert);newcert=t.make_target_certificate(ledger,task,OWN_REF);stats=t.fit_statistics(ledger,task,newcert)
        self.assertEqual(ledger['risk_end_lead'].tolist(),[[3,3],[3,3]]);self.assertEqual(stats['hazard_exposure_counts'],[[2,2],[0,0],[0,0]])
        self.assertEqual(stats['status'],'BLOCKED_SUPPORT');self.assertIsNone(stats['factory_latent_bias_float32'])
    def test_wholly_closed_no_prefix_preserved_and_event_on_closed_slot_denied(self):
        friday=int(np.datetime64('2021-01-08T22:00','ns').astype(np.int64));arrays,cert=packet(np.tile([100.,100.2,99.8,100.],(1,3,1)),np.array([friday],np.int64))
        for j in range(3):unknown(arrays,0,j)
        cert=certificate(arrays);ledger=t.derive_targets(arrays,cert);self.assertEqual(ledger['censor_code'].tolist(),[[3,3]])
        friday-=t.TICK_NS;arrays,cert=packet([[[100,100.2,99.8,100],[100,100.8,99.8,100.5],[100,100.8,99.8,100.5]]],np.array([friday],np.int64))
        with self.assertRaisesRegex(ValueError,'EXACT_FIRST_HIT_BOUNDS'):t.derive_targets(arrays,cert)
    def test_nine_compact_arrays_readonly_no_source_mutation_or_payload_IO(self):
        torch_before={name for name in sys.modules if name=='torch'or name.startswith('torch.')}
        arrays,cert=supported_packet();before=copy.deepcopy(arrays)
        with mock.patch.object(np,'load',side_effect=AssertionError('NO_BINARY_IO')):ledger=t.derive_targets(arrays,cert)
        self.assertEqual(set(ledger),set(t.TARGET_KEYS));self.assertTrue(all(not a.flags.writeable for a in ledger.values()))
        self.assertEqual(ledger['event_lead'].dtype,np.int16);self.assertEqual(ledger['risk_mark_atr'].dtype,np.float64);self.assertEqual(ledger['censor_code'].dtype,np.int8)
        for key in arrays:self.assertTrue(np.array_equal(arrays[key],before[key],equal_nan=True))
        self.assertEqual({name for name in sys.modules if name=='torch'or name.startswith('torch.')},torch_before)
    def test_corrupted_source_bytes_and_source_certificate_seal_denied(self):
        arrays,cert=supported_packet();arrays['target_atr'][0,0,1]+=.1
        with self.assertRaisesRegex(ValueError,'SOURCE_EXACT_ARRAY_BYTES'):t.derive_targets(arrays,cert)
        cert=copy.deepcopy(cert);cert['rows']+=1
        with self.assertRaises(ValueError):t.define_task(cert)
    def test_compact_domain_unknown_mark_availability_and_axes_guards(self):
        _,_,task,ledger,_,_=qualified()
        for fault in('axis','dtype','negative_end','mark_nan','unknown_finite_mark','availability','code','seen_after_gap'):
            with self.subTest(fault=fault):
                a=writable(ledger)
                if fault=='axis':a['source_rows'][0]=999
                elif fault=='dtype':a['event_lead']=a['event_lead'].astype(np.int64)
                elif fault=='negative_end':a['risk_end_lead'][0,0]=-1
                elif fault=='mark_nan':a['risk_mark_atr'][0,0,0]=np.nan
                elif fault=='unknown_finite_mark':a['risk_mark_atr'][-1,0]=0
                elif fault=='availability':a['risk_mark_available_ns'][0,0]=task['fit_cutoff_ns']
                elif fault=='code':a['censor_code'][0,0]=3
                else:a['first_observed_positive_lead'][-1,0]=1
                with self.assertRaises(ValueError):t.validate_arrays(a,task)
    def test_qualified_statistics_global_RMS_and_trajectory_denominator(self):
        arrays,sourcecert,task,ledger,cert,stats=qualified();self.assertEqual(stats['status'],'QUALIFIED');self.assertEqual(t.require_model_data(task,cert,stats),(task,cert,stats))
        self.assertEqual(stats['event_counts'],[[1,1],[1,1],[1,1]]);self.assertEqual(stats['hazard_exposure_counts'],[[8,8],[7,7],[6,6]])
        self.assertEqual(stats['global_trajectory_denominator'],16);self.assertEqual(stats['nominal_batch_rows'],96)
        rms=np.asarray(stats['global_mark_rms_atr_float64']);self.assertEqual(rms.shape,(2,2));self.assertAlmostEqual(rms[0,0],np.sqrt(.03));self.assertAlmostEqual(rms[0,1],.3)
        self.assertEqual(stats['mark_counts'],stats['event_counts']);self.assertEqual(stats['hazard_probability_float64'],[[1/8,1/8],[1/7,1/7],[1/6,1/6]])
        self.assertEqual(np.asarray(stats['factory_latent_bias_float32']).shape,(3,2,3));self.assertEqual(np.asarray(stats['factory_decoded_mark_mean_atr_float32']).shape,(3,2,2))
        self.assertEqual(stats['by_horizon_support']['identified_first_hit_counts'],[[1,1],[2,2],[3,3]])
        self.assertEqual(stats['batch_support']['batches'],1);self.assertEqual(stats['batch_support']['tail_rows'],8)
        self.assertEqual(stats['batch_support']['exact_events_by_batch'],[6]);self.assertEqual(stats['FIT_population_count'],1)
        self.assertFalse(stats['input_normalization_refit']);self.assertFalse(stats['epsilon_used']);self.assertEqual(stats['NN_forwards'],0)
    def test_unsupported_one_class_and_zero_exposure_block_model_without_epsilon(self):
        arrays,cert=packet(np.tile([100.,100.2,99.8,100.],(2,3,1)));task=t.define_task(cert);ledger=t.derive_targets(arrays,cert);newcert=t.make_target_certificate(ledger,task,OWN_REF);stats=t.fit_statistics(ledger,task,newcert)
        self.assertEqual(stats['status'],'BLOCKED_SUPPORT');self.assertEqual(stats['event_counts'],[[0,0]]*3);self.assertIsNone(stats['factory_latent_bias_float32'])
        with self.assertRaisesRegex(ValueError,'QUALIFIED_TRAIN_STATISTICS'):t.require_model_data(task,newcert,stats)
    def test_zero_RMS_blocks_and_genuine_zero_gap_is_allowed(self):
        _,_,task,ledger,_,_=qualified();a=writable(ledger);hit=a['event_lead']>0;a['risk_mark_atr'][hit,0]=0.
        cert=t.make_target_certificate(a,task,OWN_REF);stats=t.fit_statistics(a,task,cert);self.assertEqual(stats['status'],'BLOCKED_ZERO_RMS')
        with self.assertRaises(ValueError):t.require_model_data(task,cert,stats)
        a=writable(ledger);a['risk_mark_atr'][hit,1]=a['risk_mark_atr'][hit,0]
        cert=t.make_target_certificate(a,task,OWN_REF);stats=t.fit_statistics(a,task,cert);self.assertEqual(stats['status'],'QUALIFIED');self.assertTrue(np.asarray(stats['factory_exact_zero_mean_gaps']).all())
        t.require_model_data(task,cert,stats)
    def test_positive_mean_gap_F32_collapse_blocks_without_fake_gap(self):
        _,_,task,ledger,_,_=qualified();a=writable(ledger);hit=a['event_lead']>0;a['risk_mark_atr'][hit,0]=1.;a['risk_mark_atr'][hit,1]=1.+1e-12
        cert=t.make_target_certificate(a,task,OWN_REF);stats=t.fit_statistics(a,task,cert);self.assertEqual(stats['status'],'BLOCKED_FACTORY_F32_DEGENERACY')
        self.assertFalse(np.asarray(stats['factory_exact_zero_mean_gaps']).any())
        with self.assertRaises(ValueError):t.require_model_data(task,cert,stats)
    def test_cert_task_stats_hash_links_and_resealed_factory_tamper_denied(self):
        _,_,task,ledger,cert,stats=qualified();self.assertEqual(cert['task_contract_sha256'],task['contract_sha256']);self.assertEqual(stats['target_certificate_sha256'],cert['contract_sha256'])
        self.assertEqual(cert['source_ref'],OWN_REF)
        with self.assertRaisesRegex(ValueError,'OWN_TARGET_ARCHIVE'):t.make_target_certificate(ledger,task,SOURCE_REF)
        for fault in('statistics_seal','factory','counts','RMS','certificate_axis'):
            with self.subTest(fault=fault):
                c=copy.deepcopy(cert);x=copy.deepcopy(stats)
                if fault=='statistics_seal':x['rows']+=1
                elif fault=='factory':x['factory_latent_bias_float32'][0][0][0]+=.1;x=t._seal({k:v for k,v in x.items()if k!='contract_sha256'})
                elif fault=='counts':x['hazard_exposure_counts'][0][0]=0;x=t._seal({k:v for k,v in x.items()if k!='contract_sha256'})
                elif fault=='RMS':x['global_mark_rms_atr_float64'][0][0]=0.;x=t._seal({k:v for k,v in x.items()if k!='contract_sha256'})
                else:c['array_headers']['issue_ns']['sha256']='0'*64;c=t._seal({k:v for k,v in c.items()if k!='contract_sha256'})
                with self.assertRaises(ValueError):t.require_model_data(task,c,x)
    def test_no_completecase_trim_zero_exposure_rows_stay_in_global_denominator(self):
        arrays,cert=supported_packet();unknown(arrays,7,0);cert=certificate(arrays);task=t.define_task(cert);a=t.derive_targets(arrays,cert);c=t.make_target_certificate(a,task,OWN_REF);stats=t.fit_statistics(a,task,c)
        self.assertEqual(len(a['issue_ns']),8);self.assertEqual(stats['global_trajectory_denominator'],16);self.assertEqual(a['risk_end_lead'][7].tolist(),[0,0])
        self.assertEqual(stats['hazard_exposure_counts'][0],[7,7]);self.assertTrue(stats['batch_support']['any_risk_by_batch'][0])
    def test_normative_metadata_names_nominal96_and_no_future_clock_inputs(self):
        _,oldcert,task,_,_,stats=qualified();self.assertEqual(t.SCHEMA,'gx1_native_m5_first_hit_opportunity_targets_v1')
        self.assertEqual(task['model_function'],'native_m5_first_hit_opportunity');self.assertEqual(task['side_order'],['UP','DOWN']);self.assertEqual(task['mark_order'],['lower','upper'])
        self.assertEqual(task['source_target_certificate_sha256'],oldcert['contract_sha256']);self.assertNotEqual(task['target_contract_sha256'],task['source_target_contract_sha256'])
        self.assertIn('global_mark_rms_atr_float64',stats);self.assertIn('factory_decoded_mark_mean_atr_float32',stats)
        with self.assertRaises(ValueError):t.define_task(oldcert,nominal_batch_rows=True)
        with self.assertRaises(TypeError):t.declared_open_mask(np.array([BASE],np.int64),H,target_mask=np.ones(1,bool))


# Exact pre-extraction functions from target source e4ebaff8014dce58fab3fbf3c4c3418ccaf2d819fd6dcdfd89a14b1c5ec3b23a.
_PRE_EXTRACTION_FUNCTIONS = r"""def derive_targets(source_arrays,source_certificate):
    task,clock=_source_arrays(source_arrays,source_certificate);issue=source_arrays['issue_ns'];n=len(issue);h=len(task['horizon_minutes'])
    y,known=source_arrays['target_atr'],source_arrays['target_mask'];shape=(n,2)
    end=np.zeros(shape,np.int16);event=np.zeros(shape,np.int16);seen=np.zeros(shape,np.int16)
    mark=np.full((n,2,2),np.nan,np.float64);mark_at=np.full(shape,-1,np.int64);prefix_at=np.full(shape,-1,np.int64)
    code=np.full(shape,1,np.int8);active=np.ones(shape,bool);positive_seen=np.zeros(shape,bool)
    for j in range(h):
        path=known[:,j,1];lead=j+1
        for side,mf,opposite,lo,hi in((0,1,4,2,3),(1,4,1,5,6)):
            positive=np.zeros(n,bool);positive[path]=y[path,j,mf]>=THRESHOLD
            _need(not np.any(positive_seen[:,side]&path&~positive),'SOURCE_POSITIVE_CONTRADICTION')
            first=(seen[:,side]==0)&positive;seen[first,side]=lead;positive_seen[:,side]|=positive
            unknown=active[:,side]&~path;code[unknown,side]=np.where(end[unknown,side]>0,2,3);active[unknown,side]=False
            keep=active[:,side]&path;end[keep,side]=lead;prefix_at[keep,side]=issue[keep]+lead*TICK_NS
            hit=keep&positive
            if hit.any():
                lower=y[hit,j,lo];upper=y[hit,j,hi];before=np.maximum(0.,y[hit,j-1,opposite])if j else np.zeros(int(hit.sum()))
                _need(np.all(clock[hit,j])and np.isfinite(before).all()and np.all(lower>=before)
                    and np.array_equal(upper,np.maximum(0.,y[hit,j,opposite])),'EXACT_FIRST_HIT_BOUNDS')
                event[hit,side]=lead;mark[hit,side,0]=lower;mark[hit,side,1]=upper;mark_at[hit,side]=issue[hit]+lead*TICK_NS
                code[hit,side]=0;active[hit,side]=False
    out={'issue_ns':issue.copy(),'source_rows':source_arrays['source_rows'].copy(),'risk_end_lead':end,'event_lead':event,
        'first_observed_positive_lead':seen,'risk_mark_atr':mark,'risk_mark_available_ns':mark_at,'risk_prefix_available_ns':prefix_at,'censor_code':code}
    validate_arrays(out,task)
    for a in out.values():a.flags.writeable=False
    return out


def validate_arrays(arrays,task_contract):
    task=_task(task_contract);n=task['rows'];h=len(task['horizon_minutes'])
    _need(type(arrays)is dict and set(arrays)==set(TARGET_KEYS),'NINE_ARRAYS')
    shapes={key:([n]if key in('issue_ns','source_rows')else[n,2,2]if key=='risk_mark_atr'else[n,2])for key in TARGET_KEYS}
    for key,a in arrays.items():
        dtype='<i8'if key in('issue_ns','source_rows','risk_mark_available_ns','risk_prefix_available_ns')else'<i2'if key.endswith('lead')else'<f8'if key=='risk_mark_atr'else'|i1'
        _need(isinstance(a,np.ndarray)and a.dtype.str==dtype and list(a.shape)==shapes[key]and a.flags.c_contiguous,'LEDGER_STORAGE:'+key)
    issue,rows=arrays['issue_ns'],arrays['source_rows']
    _need(np.all(np.diff(issue)>0)and np.all(np.diff(rows)>0)and np.all(rows>=0)and np.all(issue>=task['lower_ns'])and np.all(issue<task['fit_cutoff_ns'])
        and np.all(issue%TICK_NS==0)and _digest(issue)==task['issue_ns_sha256']and _digest(rows)==task['source_rows_sha256'],'PRESERVED_AXES')
    end,event,seen=(arrays[k]for k in('risk_end_lead','event_lead','first_observed_positive_lead'));code=arrays['censor_code'];mark=arrays['risk_mark_atr'];at=arrays['risk_mark_available_ns'];prefix=arrays['risk_prefix_available_ns']
    _need(np.all((end>=0)&(end<=h))and np.all((event>=0)&(event<=h))and np.all((seen>=0)&(seen<=h))and np.all((code>=0)&(code<=3)),'LEAD_CODE_DOMAINS')
    hit=event>0;known=end>0
    _need(np.array_equal(code==0,hit)and np.all(end[hit]==event[hit])and np.all(seen[hit]==event[hit])
        and np.all(end[code==1]==h)and np.all(event[code!=0]==0)
        and np.all((end[code==2]>0)&(end[code==2]<h))and np.all(end[code==3]==0)
        and np.all(seen[code==1]==0)and np.all((seen[(code>=2)]==0)|(seen[(code>=2)]>end[(code>=2)]+1)),'CENSOR_CONSISTENCY')
    _need(np.isfinite(mark[hit]).all()and np.isnan(mark[~hit]).all()and np.all(mark[hit,0]>=0)and np.all(mark[hit,1]>=mark[hit,0]),'MARK_KNOWN_UNKNOWN')
    _need(np.array_equal(at,np.where(hit,issue[:,None]+event.astype(np.int64)*TICK_NS,-1))
        and np.array_equal(prefix,np.where(known,issue[:,None]+end.astype(np.int64)*TICK_NS,-1))
        and np.all(at[hit]<task['fit_cutoff_ns'])and np.all(prefix[known]<task['fit_cutoff_ns']),'STRICT_AVAILABILITY')
    clock=declared_open_mask(issue,task['horizon_minutes'])
    for side in range(2):
        ids=np.flatnonzero(hit[:,side]);_need(np.all(clock[ids,event[ids,side]-1]),'EVENT_ON_DECLARED_OPEN_SLOT')
    return n
"""


class PrefixLedgerExtractionTests(unittest.TestCase):
    def legacy(self):
        namespace=vars(t).copy()
        exec(compile(_PRE_EXTRACTION_FUNCTIONS,'<qualified_pre_extraction_functions>','exec'),namespace)
        return namespace['derive_targets'],namespace['validate_arrays']
    def geometry(self,arrays,task):
        return dict(expected_rows=task['rows'],horizon_minutes=task['horizon_minutes'],lower_ns=task['lower_ns'],
            observation_cutoff_ns=task['fit_cutoff_ns'],issue_ns_sha256=t._digest(arrays['issue_ns']),source_rows_sha256=t._digest(arrays['source_rows']))
    def equal_arrays(self,expected,actual):
        self.assertEqual(tuple(expected),tuple(t.TARGET_KEYS));self.assertEqual(tuple(actual),tuple(t.TARGET_KEYS))
        self.assertEqual(t._headers(expected),t._headers(actual))
        for key in t.TARGET_KEYS:
            with self.subTest(array=key):
                self.assertEqual(expected[key].dtype.str,actual[key].dtype.str)
                self.assertEqual(expected[key].shape,actual[key].shape)
                self.assertEqual(expected[key].tobytes(),actual[key].tobytes())
                self.assertFalse(expected[key].flags.writeable);self.assertFalse(actual[key].flags.writeable)
    def test_train_exact_nine_bytes_with_all_censors_and_late_positive(self):
        arrays,_=supported_packet();unknown(arrays,0,1);unknown(arrays,1,0);unknown(arrays,2,1);cert=certificate(arrays)
        before={key:value.tobytes()for key,value in arrays.items()};task=t.define_task(cert);legacy_derive,legacy_validate=self.legacy()
        expected=legacy_derive(arrays,cert);actual=t.derive_targets(arrays,cert)
        direct=t.derive_prefix_ledger_arrays(arrays,horizon_minutes=H,declared_open=t.declared_open_mask(arrays['issue_ns'],H))
        self.equal_arrays(expected,actual);self.equal_arrays(expected,direct)
        self.assertEqual(set(actual['censor_code'].ravel()),{0,1,2,3})
        self.assertEqual(actual['first_observed_positive_lead'][1,0],2);self.assertEqual(actual['event_lead'][1,0],0)
        self.assertEqual(actual['first_observed_positive_lead'][2,0],3);self.assertEqual(actual['event_lead'][2,0],0)
        self.assertEqual(legacy_validate(expected,task),t.validate_arrays(actual,task))
        self.assertEqual(t.validate_prefix_ledger_arrays(direct,**self.geometry(arrays,task)),len(arrays['issue_ns']))
        self.assertEqual(before,{key:value.tobytes()for key,value in arrays.items()})
    def test_train_cutoff_nan_and_minus_one_sentinels_match_qualified_original(self):
        issue=BASE+np.arange(3,dtype=np.int64)*t.TICK_NS;cut=int(issue[-1]+t.TICK_NS)
        arrays,cert=packet(np.tile([100.,100.2,99.8,100.],(3,3,1)),issue,cut);task=t.define_task(cert)
        legacy_derive,_=self.legacy();expected=legacy_derive(arrays,cert);actual=t.derive_targets(arrays,cert)
        self.equal_arrays(expected,actual);self.assertEqual(actual['risk_end_lead'][:,0].tolist(),[2,1,0])
        self.assertTrue(np.isnan(actual['risk_mark_atr']).all());self.assertTrue(np.all(actual['risk_mark_available_ns']==-1))
        self.assertEqual(actual['risk_prefix_available_ns'][-1].tolist(),[-1,-1])
        self.assertEqual(t.validate_prefix_ledger_arrays(actual,**self.geometry(arrays,task)),3)
    def test_explicit_june_geometry_needs_no_TRAIN_task_or_seal(self):
        arrays,_=supported_packet();shift=int(np.datetime64('2026-06-01T12:00','ns').astype(np.int64))-BASE
        arrays['issue_ns']+=shift;available=arrays['target_available_ns'];available[available>=0]+=shift
        lower=int(arrays['issue_ns'][0]);cut=int(arrays['issue_ns'][-1]+5*t.TICK_NS)
        geometry=dict(expected_rows=len(arrays['issue_ns']),horizon_minutes=H,lower_ns=lower,observation_cutoff_ns=cut,
            issue_ns_sha256=t._digest(arrays['issue_ns']),source_rows_sha256=t._digest(arrays['source_rows']))
        clock=t.declared_open_mask(arrays['issue_ns'],H)
        with mock.patch.object(t,'_task',side_effect=AssertionError('NO_TRAIN_SHIM')),mock.patch.object(t,'_source_arrays',side_effect=AssertionError('CALLER_AUTHENTICATES')):
            ledger=t.derive_prefix_ledger_arrays(arrays,horizon_minutes=H,declared_open=clock)
            self.assertEqual(t.validate_prefix_ledger_arrays(ledger,**geometry),len(arrays['issue_ns']))
        self.assertTrue(all(not a.flags.writeable for a in ledger.values()))
        bad=dict(geometry,observation_cutoff_ns=int(ledger['risk_prefix_available_ns'].max()))
        with self.assertRaisesRegex(ValueError,'STRICT_AVAILABILITY'):t.validate_prefix_ledger_arrays(ledger,**bad)
        with self.assertRaisesRegex(ValueError,'PRESERVED_AXES'):t.validate_prefix_ledger_arrays(ledger,**dict(geometry,source_rows_sha256='0'*64))
        with self.assertRaisesRegex(ValueError,'PRESERVED_AXES'):t.validate_prefix_ledger_arrays(ledger,**dict(geometry,lower_ns=lower+t.TICK_NS))
    def test_validator_rejections_match_original_predicates_and_messages(self):
        arrays,cert=supported_packet();task=t.define_task(cert);ledger=t.derive_targets(arrays,cert);_,legacy_validate=self.legacy()
        for fault in('axis','dtype','unknown_mark','availability','code'):
            with self.subTest(fault=fault):
                a=writable(ledger)
                if fault=='axis':a['source_rows'][0]=999
                elif fault=='dtype':a['event_lead']=a['event_lead'].astype(np.int64)
                elif fault=='unknown_mark':a['risk_mark_atr'][-1,0]=0.
                elif fault=='availability':a['risk_mark_available_ns'][0,0]=task['fit_cutoff_ns']
                else:a['censor_code'][0,0]=3
                errors=[]
                for call in(lambda:legacy_validate(a,task),lambda:t.validate_arrays(a,task),lambda:t.validate_prefix_ledger_arrays(a,**self.geometry(arrays,task))):
                    with self.assertRaises(ValueError)as caught:call()
                    errors.append(str(caught.exception))
                self.assertEqual(errors,[errors[0]]*3)
    def test_source_contradiction_and_first_hit_bounds_keep_original_errors(self):
        legacy_derive,_=self.legacy()
        for fault in('positive_contradiction','first_hit_bounds'):
            with self.subTest(fault=fault):
                arrays,_=supported_packet()
                if fault=='positive_contradiction':arrays['target_atr'][0,1,1]=.2
                else:arrays['target_atr'][0,0,3]+=.1
                cert=certificate(arrays);errors=[]
                for call in(lambda:legacy_derive(arrays,cert),lambda:t.derive_targets(arrays,cert),lambda:t.derive_prefix_ledger_arrays(arrays,horizon_minutes=H,declared_open=t.declared_open_mask(arrays['issue_ns'],H))):
                    with self.assertRaises(ValueError)as caught:call()
                    errors.append(str(caught.exception))
                self.assertEqual(errors,[errors[0]]*3)



def first_side_case(n=8):
    paths=np.tile(np.array([100.,100.2,99.8,100.]),(n,48,1))
    for row in range(n):
        side=0 if(n==8 and row in(0,4,6,7))or(n!=8 and row<96)else 1
        if n==8 and row==3:continue
        paths[row,0]=[100.,100.8,99.8,100.4]if side==0 else[100.,100.2,99.2,99.6]
        if n==8 and row==2:paths[row,0]=[100.,100.8,99.2,100.]
        if n==8 and row in(4,5,6):
            at=3 if row==6 else 2
            paths[row,at]=[100.,100.2,99.2,100.]if side==0 else[100.,100.8,99.8,100.]
    arrays,sourcecert=packet(paths)
    if n==8:
        unknown(arrays,6,1);unknown(arrays,7,0)
        sourcecert=certificate(arrays)
    oldtask=t.define_task(sourcecert);ledger=t.derive_targets(arrays,sourcecert)
    oldcert=t.make_target_certificate(ledger,oldtask,OWN_REF)
    task=t.define_first_side_task(oldtask,oldcert);cert=t.make_first_side_target_certificate(ledger,task)
    return ledger,task,cert,t.fit_first_side_statistics(ledger,task,cert)


class FirstSideConditionalTargetsTests(unittest.TestCase):
    def test_shared_truth_keeps_later_both_gap_unknown_and_nohit_separate(self):
        ledger,task,cert,stats=first_side_case()
        positive,known=t.first_side_supervision(ledger,t.FIRST_SIDE_HORIZONS)
        self.assertEqual(positive[:,0].tolist(),[True,False,False,False,True,False,True,False])
        self.assertEqual(known[:,0].tolist(),[True,True,False,False,True,True,True,False])
        self.assertTrue(np.array_equal(known,np.broadcast_to(known[:,0,None],known.shape)))
        self.assertEqual(int(t.first_side_labels(ledger,1)[2].sum()),1)
        self.assertEqual(int(t.first_side_labels(ledger,1)[3].sum()),1)
        self.assertTrue(t.first_side_labels(ledger,2)[5]['other_side_occurrence_UNKNOWN'][6])
        self.assertTrue(t.first_side_labels(ledger,4)[5]['later_both_occurrence'][6])
        changed=writable(ledger);changed['risk_mark_atr'][:]=999.
        np.testing.assert_array_equal(t.first_side_supervision(changed,t.FIRST_SIDE_HORIZONS)[1],known)
        self.assertFalse(positive.flags.writeable or known.flags.writeable)

    def test_new_sealed_statistics_qualify_zero_late_event_bins_without_IO(self):
        with mock.patch.object(np,'load',side_effect=AssertionError('NO_PAYLOAD_IO')):
            ledger,task,cert,stats=first_side_case()
            t.require_first_side_model_data(task,cert,stats)
        self.assertEqual(stats['status'],'QUALIFIED');self.assertEqual(stats['known_counts'],[5]*48)
        self.assertEqual(stats['UP_counts'],[3]*48);self.assertEqual(stats['DOWN_counts'],[2]*48)
        self.assertEqual(stats['global_known_first_cells'],240)
        self.assertEqual(stats['probability_UP_float64'],[.6]*48)
        expected=np.float32(np.log(.6)-np.log1p(-.6))
        self.assertEqual(stats['factory_logits_float32'],[float(expected)]*48)
        self.assertEqual(cert['source_ref'],OWN_REF)
        self.assertEqual(cert['array_headers'],task['ledger_certificate']['array_headers'])
        self.assertEqual(stats['supervision_headers'],cert['supervision_headers'])
        self.assertFalse(task['known_no_hit_is_FLAT']or task['future_target_metadata_as_model_input'])
        self.assertEqual(task['model_function'],'native_m5_first_side_conditional')
        self.assertEqual(task['ledger_certificate']['event_counts'][-1],[0,0])
        with self.assertRaises(ValueError):t.require_model_data(task,cert,stats)

    def test_mask_labels_and_resealed_prior_factory_or_task_tamper_rejected(self):
        ledger,task,cert,stats=first_side_case()
        for key in('probability_UP_float64','factory_logits_float32'):
            bad=copy.deepcopy(stats);bad[key][0]+=.01;bad=t._seal({k:v for k,v in bad.items()if k!='contract_sha256'})
            with self.assertRaises(ValueError):t.require_first_side_model_data(task,cert,bad)
        bad=copy.deepcopy(cert);bad['supervision_headers']['first_side_known']['sha256']='0'*64
        bad=t._seal({k:v for k,v in bad.items()if k!='contract_sha256'})
        with self.assertRaises(ValueError):t.fit_first_side_statistics(ledger,task,bad)
        bad=copy.deepcopy(cert);bad['batch_support']['batches']=True
        bad=t._seal({k:v for k,v in bad.items()if k!='contract_sha256'})
        with self.assertRaises(ValueError):t.require_first_side_model_data(task,bad,stats)
        bad=copy.deepcopy(task);bad['future_outcome_filter']=True;bad=t._seal({k:v for k,v in bad.items()if k!='contract_sha256'})
        with self.assertRaises(ValueError):t.make_first_side_target_certificate(ledger,bad)
        bad=writable(ledger);bad['source_rows'][0]+=1
        with self.assertRaises(ValueError):t.fit_first_side_statistics(bad,task,cert)

    def test_single_class_blocks_without_smoothing_and_exact48_required(self):
        ledger,task,_,_=first_side_case()
        ledger=writable(ledger)
        for row in range(len(ledger['issue_ns'])):
            ledger['event_lead'][row]=[1,0];ledger['risk_end_lead'][row]=[1,48]
            ledger['first_observed_positive_lead'][row]=[1,0];ledger['censor_code'][row]=[0,1]
            ledger['risk_mark_atr'][row,0]=[0.,.2];ledger['risk_mark_atr'][row,1]=np.nan
            ledger['risk_mark_available_ns'][row]=[ledger['issue_ns'][row]+t.TICK_NS,-1]
            ledger['risk_prefix_available_ns'][row]=ledger['issue_ns'][row]+np.array([1,48])*t.TICK_NS
        oldtask=task['ledger_task'];oldcert=t.make_target_certificate(ledger,oldtask,OWN_REF)
        task=t.define_first_side_task(oldtask,oldcert);cert=t.make_first_side_target_certificate(ledger,task)
        stats=t.fit_first_side_statistics(ledger,task,cert)
        self.assertEqual(stats['status'],'BLOCKED_SUPPORT');self.assertIsNone(stats['factory_logits_float32'])
        self.assertEqual(stats['probability_UP_float64'],[1.]*48)
        with self.assertRaises(ValueError):t.require_first_side_model_data(task,cert,stats)
        _,_,oldtask,_,oldcert,_=qualified()
        with self.assertRaises(ValueError):t.define_first_side_task(oldtask,oldcert)

    def test_B96_tail_support_and_hashes_cover_all_rows(self):
        ledger,task,cert,stats=first_side_case(100)
        support=stats['batch_support']
        self.assertEqual(support,{'nominal_batch_rows':96,'batches':2,'tail_rows':4,
            'any_first_side_by_batch':[True,True],'known_first_cells_by_batch':[96*48,4*48]})
        self.assertEqual(stats['global_known_first_cells'],100*48)
        self.assertEqual(stats['UP_counts'],[96]*48);self.assertEqual(stats['DOWN_counts'],[4]*48)
        y,known=t.first_side_supervision(ledger,t.FIRST_SIDE_HORIZONS)
        self.assertEqual(cert['supervision_headers'],t._headers({'first_UP':y,'first_side_known':known}))


if __name__=='__main__':unittest.main(verbosity=2)
