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


if __name__=='__main__':unittest.main(verbosity=2)
