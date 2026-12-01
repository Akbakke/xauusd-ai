"""Contract failures for paired frozen populations; synthetic files only."""
import numpy as np
import pytest
from gx1.audit import native_frozen_logit_calibration_experiment_v1 as e


def archive(tmp_path, dates, **changes):
    n=len(dates);shape=(n,5)
    a={'issue_ns':np.array(dates,dtype='datetime64[ns]').astype(np.int64),'side_logits':np.zeros(shape,np.float32),
       'activity_logits':np.zeros(shape,np.float32),'side_up':np.zeros(shape,bool),'activity':np.ones(shape,bool),
       'side_mask':np.ones(shape,bool),'activity_mask':np.ones(shape,bool),'source_rows':np.arange(n,dtype=np.int64),
       'target_start_ns':np.ones(shape,np.int64)}
    a.update(changes);f=tmp_path/'synthetic.npz';np.savez(f,**a);return e.ref(f)


def test_full_train_calendar_and_own_masks_are_retained(tmp_path):
    dates=['2021-01-01','2022-01-01','2023-01-01','2024-01-01','2025-01-01']
    sm=np.ones((5,5),bool);sm[0,0]=False
    a=e.population(archive(tmp_path,dates,side_mask=sm),rows=5,train=True)
    assert np.array_equal(a['side_mask'],sm)
    assert a['side_mask'][:,1].sum()==5 and a['side_mask'][:,0].sum()==4


@pytest.mark.parametrize('date',['2020-12-31','2026-01-01','2026-07-01'])
def test_outside_train_calendar_is_rejected(tmp_path,date):
    with pytest.raises(ValueError,match='CALIBRATION_EXACT_DATE_SCOPE'):
        e.population(archive(tmp_path,[date]),rows=1,train=True)


def test_side_unknown_cannot_become_negative_activity(tmp_path):
    act=np.zeros((1,5),bool)
    with pytest.raises(ValueError,match='CALIBRATION_UNKNOWN_NEVER_FLAT'):
        e.population(archive(tmp_path,['2026-01-01'],activity=act),rows=1,train=False)


def test_test_boundary_is_excluded_from_development(tmp_path):
    with pytest.raises(ValueError,match='CALIBRATION_EXACT_DATE_SCOPE'):
        e.population(archive(tmp_path,['2026-07-01']),rows=1,train=False)


def test_policy_snapshot_matches_content_across_distinct_paths(tmp_path):
    policy=tmp_path/'policy.json';snapshot=tmp_path/'snapshot.json'
    policy.write_bytes(b'{"fit":true}\n');snapshot.write_bytes(policy.read_bytes())
    assert e.ref(policy)['path']!=e.ref(snapshot)['path']
    e.require_policy_snapshot(snapshot,e.ref(policy))


def test_policy_snapshot_rejects_changed_contents(tmp_path):
    policy=tmp_path/'policy.json';snapshot=tmp_path/'snapshot.json'
    policy.write_bytes(b'{"fit":true}\n');snapshot.write_bytes(b'{"fit":false}\n')
    with pytest.raises(ValueError,match='CALIBRATION_EXACT_POLICY_SNAPSHOT'):
        e.require_policy_snapshot(snapshot,e.ref(policy))
