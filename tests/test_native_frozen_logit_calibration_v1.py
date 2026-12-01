import copy
import hashlib
import json
import numpy as np
import pytest
from gx1.models import native_frozen_logit_calibration_v1 as c
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc


def reference(name):
    return {'path': '/synthetic/' + name, 'sha256': hashlib.sha256(name.encode()).hexdigest()}


@pytest.fixture
def data():
    n = 40; u = np.linspace(-2., 2., n); v = np.tile([-1., 1.], n // 2)
    activity = np.column_stack((np.zeros(n), u, v, .5 * u + v, np.sin(u))).astype(np.float32)
    labels = np.column_stack((u > 0, u > .3, v > 0, .5 * u + v > .2, np.sin(u) > 0))
    known = np.ones((n, 5), bool); known[:3, 2] = False; known[::9, 4] = False
    side_known = known & labels
    side_labels = np.tile(((np.arange(n) // 2) % 2 == 0)[:, None], (1, 5))
    side = ((-.7 + .2 * u)[:, None] + np.arange(5)[None, :] * .1).astype(np.float32)
    return {'logits': {'side_logits': side, 'activity_logits': activity},
        'truth': {'side_up': side_labels, 'activity': labels},
        'masks': {'side': side_known, 'activity': known},
        'issue_ns': c.TRAIN_START_NS + np.arange(n, dtype=np.int64) * 300_000_000_000,
        'frozen_nn_checkpoint': reference('frozen.json'), 'train_archive': reference('TRAIN.npz')}


def test_contract_identity_and_exact_native_baseline_without_gemm(data):
    contract = c.model_contract()
    assert contract['parameter_count'] == 35 and contract['config']['activity_ridge'] == .01
    with pytest.raises(TypeError): c.FIT_CONFIG['activity_ridge'] = .1
    model = c.identity_model(frozen_nn_checkpoint=data['frozen_nn_checkpoint'], train_archive=data['train_archive'])
    raw = copy.deepcopy(data['logits']); raw['side_logits'][0, 0] = np.float32(-0.)
    raw['activity_logits'][0, 0] = np.float32(-0.)
    output = c.apply(model, raw, frozen_nn_checkpoint=data['frozen_nn_checkpoint'])
    for key in raw:
        assert output[key].dtype == np.float64
        assert output[key].astype(np.float32).tobytes() == raw[key].tobytes()
        assert np.array_equal(output[key], raw[key].astype(np.float64))
    assert model['fit']['status'] == 'IDENTITY_UNFITTED'


def test_fit_is_deterministic_sealed_finite_and_does_not_mutate_inputs(data):
    before = copy.deepcopy(data); rng = np.random.get_state()
    first = c.fit_model(**data); second = c.fit_model(**data)
    assert first == second and first['model_sha256'] == second['model_sha256']
    assert first['fit']['status'] == 'CONVERGED_TRAIN_ONLY'
    assert len(first['parameters']['side_offsets']) + np.asarray(first['parameters']['activity_weights']).size + len(first['parameters']['activity_bias']) == 35
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    assert first['provenance']['frozen_nn_checkpoint'] == data['frozen_nn_checkpoint']
    for group in ('logits', 'truth', 'masks'):
        for key in data[group]: assert np.array_equal(data[group][key], before[group][key])
    assert np.array_equal(data['issue_ns'], before['issue_ns'])
    after = np.random.get_state()
    assert rng[0] == after[0] and np.array_equal(rng[1], after[1]) and rng[2:] == after[2:]


def test_own_masks_mean_probability_natural_prevalence_and_convergence(data):
    model = c.fit_model(**data); output = c.apply(model, data['logits'], frozen_nn_checkpoint=data['frozen_nn_checkpoint'])
    for j, tf in enumerate(c.TIMEFRAMES):
        for task, label, output_key in [('side', 'side_up', 'side_logits'), ('activity', 'activity', 'activity_logits')]:
            take = data['masks'][task][:, j]; y = data['truth'][label][take, j]
            p = np.exp(-np.logaddexp(0., -output[output_key][take, j]))
            assert model['fit']['support'][tf][task]['known'] == int(take.sum())
            assert float(p.mean()) == pytest.approx(float(y.mean()), abs=2e-10)
        assert model['fit']['side_diagnostics'][tf]['converged'] is True
        info = model['fit']['activity_diagnostics'][tf]
        assert info['gradient_inf_norm'] <= 1e-10 and info['iterations'] <= 100
        assert info['objective_after'] <= info['objective_before'] + 1e-13
    assert model['fit']['support']['M5']['activity']['known'] == 40
    assert model['fit']['support']['H1']['activity']['known'] == 37


def test_activity_cross_tf_can_change_rank_but_side_offsets_preserve_rank(data):
    model = c.fit_model(**data); output = c.apply(model, data['logits'], frozen_nn_checkpoint=data['frozen_nn_checkpoint'])
    take = data['masks']['activity'][:, 0]; truth = data['truth']['activity'][take, 0]
    assert exact_auc(data['logits']['activity_logits'][take, 0], truth) == .5
    assert exact_auc(output['activity_logits'][take, 0], truth) > .95
    assert abs(model['parameters']['activity_weights'][0][1]) > .1
    for j in range(5):
        take = data['masks']['side'][:, j]; y = data['truth']['side_up'][take, j]
        assert exact_auc(data['logits']['side_logits'][take, j], y) == exact_auc(output['side_logits'][take, j], y)


def test_full_chunk_reload_prediction_is_bitexact(data):
    model = json.loads(json.dumps(c.fit_model(**data), allow_nan=False))
    full = c.apply(model, data['logits'], frozen_nn_checkpoint=data['frozen_nn_checkpoint'])
    for width in (1, 7, 16, 256):
        pieces = [c.apply(model, {k: v[i:i + width] for k, v in data['logits'].items()},
                          frozen_nn_checkpoint=data['frozen_nn_checkpoint']) for i in range(0, 40, width)]
        for key in full: assert np.array_equal(full[key], np.concatenate([p[key] for p in pieces]))


def test_unknown_truth_is_not_fitted_and_masks_are_not_intersected(data):
    original = c.fit_model(**data); changed = copy.deepcopy(data)
    for task, label in [('side', 'side_up'), ('activity', 'activity')]:
        changed['truth'][label][~changed['masks'][task]] ^= True
    assert c.fit_model(**changed)['parameters'] == original['parameters']
    changed = copy.deepcopy(data)
    changed['masks']['activity'][3, 2] = False; changed['masks']['side'][3, 2] = False
    # Head0 uses all its own40rows, irrespective of another head's missing labels.
    assert c.fit_model(**changed)['parameters']['activity_weights'][0] == original['parameters']['activity_weights'][0]
    assert c.fit_model(**changed)['parameters']['activity_bias'][0] == original['parameters']['activity_bias'][0]


@pytest.mark.parametrize('fault', ['VAL_clock', 'float_truth', 'float64_raw_logits', 'bad_shape',
                                  'nonfinite', 'side_not_active', 'one_class', 'zero_support'])
def test_invalid_real_fit_inputs_fail_closed(data, fault):
    if fault == 'VAL_clock': data['issue_ns'][-1] = c.TRAIN_END_NS
    elif fault == 'float_truth': data['truth']['side_up'] = data['truth']['side_up'].astype(np.float32)
    elif fault == 'float64_raw_logits': data['logits']['activity_logits'] = data['logits']['activity_logits'].astype(np.float64)
    elif fault == 'bad_shape': data['masks']['side'] = data['masks']['side'][:, :4]
    elif fault == 'nonfinite': data['logits']['activity_logits'][0, 0] = np.nan
    elif fault == 'side_not_active': data['masks']['side'][0, 0] = True
    elif fault == 'one_class': data['truth']['side_up'][:] = True
    else: data['masks']['side'][:, 0] = False
    with pytest.raises(ValueError): c.fit_model(**data)


def test_fixed_side_bracket_and_activity_singularity_fail_without_artifact(data):
    data['logits']['side_logits'][:] = 1000
    with pytest.raises(ValueError, match='SIDE_ROOT_NOT_BRACKETED'): c.fit_model(**data)
    data['logits']['side_logits'][:] = 0; data['logits']['activity_logits'][:] = 1000
    with pytest.raises(ValueError, match='ACTIVITY_SINGULAR'): c.fit_model(**data)


def test_artifact_and_input_producer_binding_is_enforced(data):
    model = c.identity_model(frozen_nn_checkpoint=data['frozen_nn_checkpoint'], train_archive=data['train_archive'])
    with pytest.raises(ValueError, match='INPUT_CHECKPOINT'):
        c.apply(model, data['logits'], frozen_nn_checkpoint=reference('different.json'))
    changed = copy.deepcopy(model); changed['parameters']['side_offsets'][0] = .1
    with pytest.raises(ValueError, match='MODEL_HASH'):
        c.apply(changed, data['logits'], frozen_nn_checkpoint=data['frozen_nn_checkpoint'])
    with pytest.raises(ValueError): c.identity_model(frozen_nn_checkpoint={'path': 'relative', 'sha256': 'x'}, train_archive=data['train_archive'])


def test_stable_side_loss_keeps_confident_positive_contribution():
    z = np.array([40., -40.]); y = np.array([True, False])
    assert c._nll(z, y) > 0
    assert c._nll(z, y) == pytest.approx(float(np.logaddexp(0., -40)), rel=1e-14)
