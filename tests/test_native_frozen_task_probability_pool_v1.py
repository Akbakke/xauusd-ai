import copy
import hashlib
import inspect
import json
import numpy as np
import pytest
from gx1.models import native_frozen_task_probability_pool_v1 as pool
from gx1.models import native_frozen_logit_calibration_v1 as calibration
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc


def ref(name):
    return {'path': '/synthetic/' + name, 'sha256': hashlib.sha256(name.encode()).hexdigest()}


def fixture():
    candidate_cp, control_cp, artifact = ref('candidate.json'), ref('control.json'), ref('frozen002.json')
    frozen = calibration.identity_model(frozen_nn_checkpoint=candidate_cp, train_archive=ref('TRAIN.npz'))
    # Fixed synthetic coefficient artifact; no fitting is executed in this suite.
    frozen.pop('model_sha256'); frozen['parameters']['side_offsets'] = [.1, -.2, .3, -.4, .5]
    frozen['parameters']['activity_weights'][0][1] = .125
    frozen['parameters']['activity_bias'] = [.2, -.1, .3, -.2, .1]
    frozen['fit'] = {'status': 'CONVERGED_TRAIN_ONLY', 'config': dict(calibration.FIT_CONFIG),
        'TRAIN_rows': 19, 'first_issue_ns': calibration.TRAIN_START_NS,
        'last_issue_ns': calibration.TRAIN_START_NS + 18 * 300_000_000_000}
    frozen = calibration._seal(frozen)
    model = pool.make_model(candidate_nn_checkpoint=candidate_cp, control_nn_checkpoint=control_cp,
                            frozen_calibrator=frozen, frozen_calibrator_ref=artifact)
    grid = np.arange(95, dtype=np.float32).reshape(19, 5) / 19. - 2.
    candidate = {'side_logits': grid.copy(), 'activity_logits': -grid.copy()}
    control = {'side_logits': grid[:, ::-1].copy(), 'activity_logits': .75 * grid.copy()}
    kwargs = {'candidate_nn_checkpoint': candidate_cp, 'control_nn_checkpoint': control_cp,
              'frozen_calibrator_ref': artifact}
    return model, frozen, candidate, control, kwargs


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def test_exact_frozen002_side_and_equal_probability_pool():
    model, frozen, candidate, control, kwargs = fixture()
    output = pool.apply(model, candidate_logits=candidate, control_logits=control, **kwargs)
    expected = calibration.apply(frozen, candidate, frozen_nn_checkpoint=kwargs['candidate_nn_checkpoint'])
    assert output['side_logits'].dtype == output['activity_logits'].dtype == np.float64
    assert output['side_logits'].tobytes() == expected['side_logits'].tobytes()
    average = .5 * (sigmoid(control['activity_logits'].astype(np.float64)) + sigmoid(expected['activity_logits']))
    assert np.allclose(sigmoid(output['activity_logits']), average, rtol=0, atol=3e-16)


def test_fixed_contract_artifact_and_no_fit_or_label_prediction_API(monkeypatch):
    def forbidden(*a, **k): pytest.fail('pool attempted parameter fitting')
    for name in ('fit_model', '_fit_side', '_fit_activity'):
        monkeypatch.setattr(calibration, name, forbidden)
    model, _frozen, candidate, control, kwargs = fixture()
    assert pool.model_contract()['new_fitted_parameters'] == 0
    assert pool.model_contract()['fixed_activity_probability_weight'] == .5
    assert not hasattr(pool, 'fit_model') and not hasattr(pool, 'fit')
    assert not {'truth', 'masks', 'labels'} & set(inspect.signature(pool.apply).parameters)
    pool.apply(model, candidate_logits=candidate, control_logits=control, **kwargs)
    assert json.loads(json.dumps(model, allow_nan=False)) == model


def test_stable_extremes_opposite_scores_and_identical_values():
    old = np.array([1000., -1000., 1000., -1000., 0., -0.])
    new = np.array([1000., -1000., -1000., 1000., 1000., -0.])
    z = pool._pool_logits(old, new)
    assert np.isfinite(z).all() and z[0] == 1000 and z[1] == -1000
    assert z[2] == z[3] == 0 and sigmoid(z[4]) == pytest.approx(.75, abs=1e-15)
    assert z[-1:].tobytes() == old[-1:].tobytes()


def test_brier_convexity_on_each_own_mask_and_macro():
    old = np.arange(30).reshape(6, 5) / 7. - 2.
    new = -old + np.arange(5)[None, :] / 3.
    y = (np.arange(30).reshape(6, 5) % 3 == 0).astype(np.float64)
    mask = np.arange(30).reshape(6, 5) % 4 != 0
    po, pn = sigmoid(old), sigmoid(new); pm = sigmoid(pool._pool_logits(old, new))
    before = .5 * ((po - y) ** 2 + (pn - y) ** 2); after = (pm - y) ** 2
    assert np.allclose(before - after, .25 * (po - pn) ** 2, rtol=0, atol=5e-16)
    scores = [(float(after[mask[:, k], k].mean()), float(before[mask[:, k], k].mean())) for k in range(5)]
    assert all(a <= b + 5e-16 for a, b in scores)
    assert sum(a for a, _ in scores) / 5 <= sum(b for _, b in scores) / 5 + 5e-16


def test_activity_auc_retention_is_not_mathematically_guaranteed():
    old_p = np.array([.9, .8, .1]); new_p = np.array([.1, .9, .1]); y = np.array([1, 0, 0], bool)
    old = np.log(old_p) - np.log1p(-old_p); new = np.log(new_p) - np.log1p(-new_p)
    assert exact_auc(old, y) == 1.
    assert exact_auc(pool._pool_logits(old, new), y) == .5


def test_reload_full_and_chunk_apply_are_bitexact_and_immutable():
    model, _frozen, candidate, control, kwargs = fixture(); before = copy.deepcopy((model, candidate, control))
    restored = json.loads(json.dumps(model)); full = pool.apply(restored, candidate_logits=candidate, control_logits=control, **kwargs)
    for width in (1, 7, 16, 256):
        parts = [pool.apply(restored, candidate_logits={k: v[i:i + width] for k, v in candidate.items()},
                            control_logits={k: v[i:i + width] for k, v in control.items()}, **kwargs)
                 for i in range(0, 19, width)]
        for key in full: assert np.array_equal(full[key], np.concatenate([part[key] for part in parts]))
    assert model == before[0]
    for current, original in zip((candidate, control), before[1:]):
        assert all(np.array_equal(current[k], original[k]) for k in current)


@pytest.mark.parametrize('fault', ['candidate_cp', 'control_cp', 'calibrator_ref', 'fixed_weight',
                                  'embedded_model', 'shape', 'nonfinite', 'raw_dtype'])
def test_wrong_provenance_or_raw_inputs_fail_closed(fault):
    model, _frozen, candidate, control, kwargs = fixture()
    if fault == 'candidate_cp': kwargs['candidate_nn_checkpoint'] = ref('other.json')
    elif fault == 'control_cp': kwargs['control_nn_checkpoint'] = ref('other.json')
    elif fault == 'calibrator_ref': kwargs['frozen_calibrator_ref'] = ref('other.json')
    elif fault == 'fixed_weight':
        model['fixed_activity_probability_weight'] = .6
        model['model_sha256'] = calibration._sha({k: v for k, v in model.items() if k != 'model_sha256'})
    elif fault == 'embedded_model': model['frozen_calibrator']['parameters']['side_offsets'][0] += 1.
    elif fault == 'shape': control = {k: v[:1] for k, v in control.items()}
    elif fault == 'nonfinite': control['activity_logits'][0, 0] = np.nan
    else: control['activity_logits'] = control['activity_logits'].astype(np.float64)
    with pytest.raises(ValueError): pool.apply(model, candidate_logits=candidate, control_logits=control, **kwargs)
