"""Synthetic239 probability mechanics; one shared fit, no market evidence."""
from copy import deepcopy
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from gx1.contracts import entry_direction_probability_reference_v1 as reference


def _case():
    x = np.array([[-3., 1.], [-2., 1.], [-1., 1.], [-.5, 1.],
        [.5, 1.], [1., 1.], [2., 1.], [3., 1.]], dtype=np.float64)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
    return x, y


@pytest.fixture(scope="module")
def fitted_case():
    x, y = _case()
    before_x, before_y = x.copy(), y.copy()
    state = reference.fit_direction_probability_reference(x, y, split="train")
    np.testing.assert_array_equal(x, before_x)
    np.testing.assert_array_equal(y, before_y)
    return x, y, state


def test_fixed_config_orientation_and_single_logit_api(fitted_case, monkeypatch):
    x, y, state = fitted_case
    assert state["class_order"] == (0, 1)
    assert state["class_counts"] == {"down": 4, "up": 4}
    assert state["library_version"] == "1.7.2"
    assert state["config"] == {"penalty": "l2", "C": 1., "solver": "lbfgs", "tol": 1e-4,
        "max_iter": 500, "fit_intercept": True, "class_weight": None,
        "warm_start": False, "random_state": 20260911}
    model = state["classifier"]
    original = model.decision_function
    calls = []
    def counted(value):
        calls.append(len(value))
        return original(value)
    monkeypatch.setattr(model, "decision_function", counted)
    prediction = reference.predict_direction_probability_reference(x, state)
    assert calls == [len(x)]
    np.testing.assert_array_equal(prediction["logit_up"], original(x))
    np.testing.assert_allclose(prediction["probability_up"], model.predict_proba(x)[:, 1], rtol=1e-15, atol=0)
    # This only checks orientation of an informative synthetic sign, not acceptance performance.
    assert model.coef_[0, 0] > 0
    assert prediction["logit_up"][0] < 0 < prediction["logit_up"][-1]
    assert prediction["probability_condition"] == "observed_nonzero_price_direction"
    changed = reference.fixed_direction_probability_config()
    changed["C"] = 2.
    assert reference.fixed_direction_probability_config()["C"] == 1.


def test_predictor_exact_zero_logit_is_half_probability_and_down(fitted_case, monkeypatch):
    x, _, original = fitted_case
    state = deepcopy(original)
    z = np.array([-0., 0., -1e-12, 1e-12], dtype=np.float64)
    monkeypatch.setattr(state["classifier"], "decision_function", lambda value: z.copy())
    result = reference.predict_direction_probability_reference(x[:4], state)
    np.testing.assert_array_equal(result["probability_up"][:2], [.5, .5])
    np.testing.assert_array_equal(result["direction_class"], [0, 0, 0, 1])
    assert result["nullscore_rows"] == 2


def test_stable_extreme_logits_exact_ties_confusion_and_bins():
    z = np.array([-1000., 1000., 0., -0., 1000., -1000.], dtype=np.float64)
    y = np.array([0, 1, 1, 0, 0, 1], dtype=np.int8)
    result = reference.direction_probability_metrics(y, z)
    np.testing.assert_allclose(result["logloss_by_row"], [0., 0., np.log(2), np.log(2), 1000., 1000.])
    np.testing.assert_array_equal(result["brier_by_row"], [0., 0., .25, .25, 1., 1.])
    assert np.isfinite(result["logloss"]) and result["nullscore_rows"] == 2
    assert result["confusion"] == {"TN": 2, "FP": 1, "FN": 2, "TP": 1}
    assert result["accuracy"] == result["balanced_accuracy"] == .5
    bins = result["reliability"]
    assert len(bins) == 10 and sum(row["rows"] for row in bins) == 6
    assert [bins[i]["rows"] for i in (0, 5, 9)] == [2, 2, 2]
    assert bins[9]["right_inclusive"] and bins[9]["mean_probability_up"] == 1.
    assert bins[1]["mean_probability_up"] is None
    assert result["ece_fixed10"] == pytest.approx(1 / 3)


def test_known_prior_logit_and_single_class_metric_without_fit():
    y = np.array([0, 1, 1, 1], dtype=np.int8)
    z = np.full(4, np.log(3.), dtype=np.float64)
    result = reference.direction_probability_metrics(y, z)
    assert result["brier"] == pytest.approx(3 / 16)
    assert result["logloss"] == pytest.approx(-(.25 * np.log(.25) + .75 * np.log(.75)))
    only_down = reference.direction_probability_metrics(np.zeros(2, dtype=np.int8), np.array([-2., 2.]))
    assert only_down["up_recall"] is None and only_down["balanced_accuracy"] is None
    assert only_down["down_recall"] == .5


@pytest.mark.parametrize("fault", ["split", "float32", "nonfinite", "noncontiguous",
    "matrix_shape", "labels_float", "labels_invalid", "labels_shape", "one_class"])
def test_invalid_fit_domains_reject_before_library_fit(monkeypatch, fault):
    x, y = _case()
    split = "train"
    if fault == "split": split = "control"
    elif fault == "float32": x = x.astype(np.float32)
    elif fault == "nonfinite": x[0, 0] = np.nan
    elif fault == "noncontiguous": x = x[:, ::-1]
    elif fault == "matrix_shape": x = x[:, 0]
    elif fault == "labels_float": y = y.astype(np.float64)
    elif fault == "labels_invalid": y[0] = -1
    elif fault == "labels_shape": y = y[:, None]
    elif fault == "one_class": y[:] = 0
    def forbidden(*args, **kwargs):
        pytest.fail("invalid input reached sklearn.fit")
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    with pytest.raises(RuntimeError, match="DIRECTION_PROBABILITY_REFERENCE_"):
        reference.fit_direction_probability_reference(x, y, split=split)


@pytest.mark.parametrize("warning_type", [ConvergenceWarning, RuntimeWarning])
def test_any_fit_warning_is_fatal_without_real_fit(monkeypatch, warning_type):
    x, y = _case()
    def warning_only(self, *args, **kwargs):
        warnings.warn("synthetic warning", warning_type)
        return self
    monkeypatch.setattr(LogisticRegression, "fit", warning_only)
    with pytest.raises(RuntimeError, match="FIT_WARNING"):
        reference.fit_direction_probability_reference(x, y, split="train")


@pytest.mark.parametrize("fault", ["config", "classes", "coefficient", "intercept", "counts"])
def test_mutated_state_rejects_without_refit(fitted_case, fault):
    x, _, original = fitted_case
    state = deepcopy(original)
    if fault == "config": state["classifier"].set_params(C=2.)
    elif fault == "classes": state["classifier"].classes_ = np.array([1, 0], dtype=np.int8)
    elif fault == "coefficient": state["classifier"].coef_[0, 0] = np.nan
    elif fault == "intercept": state["classifier"].intercept_[0] = np.inf
    elif fault == "counts": state["class_counts"]["up"] += 1
    with pytest.raises(RuntimeError, match="DIRECTION_PROBABILITY_REFERENCE_"):
        reference.predict_direction_probability_reference(x, state)


def test_nonfinite_prediction_logit_rejects(fitted_case, monkeypatch):
    x, _, original = fitted_case
    state = deepcopy(original)
    monkeypatch.setattr(state["classifier"], "decision_function", lambda value: np.full(len(value), np.nan))
    with pytest.raises(RuntimeError, match="LOGITS"):
        reference.predict_direction_probability_reference(x, state)


@pytest.mark.parametrize("fault", ["labels", "nan", "inf", "float32", "shape"])
def test_invalid_metrics_reject(fault):
    y = np.array([0, 1], dtype=np.int8)
    z = np.array([-1., 1.], dtype=np.float64)
    if fault == "labels": y[0] = -1
    elif fault == "nan": z[0] = np.nan
    elif fault == "inf": z[0] = np.inf
    elif fault == "float32": z = z.astype(np.float32)
    elif fault == "shape": y = y[:, None]
    with pytest.raises(RuntimeError, match="DIRECTION_PROBABILITY_REFERENCE_"):
        reference.direction_probability_metrics(y, z)


@pytest.mark.parametrize("scores,expected", [
    ([-2., -1., 1., 2.], (4, 0, 0, 1.)),
    ([2., 1., -1., -2.], (0, 4, 0, 0.)),
    ([0., 0., 0., 0.], (0, 0, 4, .5)),
])
def test_rank_exact_pairs(scores, expected):
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    result = reference.direction_rank_diagnostics(
        y, np.array(scores, dtype=np.float64), score_kind="logit_up")
    assert (result["concordant_pairs"], result["discordant_pairs"],
            result["tied_pairs"], result["auc"]) == expected
    assert result["up_down_pairs"] == 4
    assert result["untied_pairs"] + result["tied_pairs"] == 4


def test_rank_mixed_ties_and_signed_zero():
    result = reference.direction_rank_diagnostics(
        np.array([0, 1, 0, 1], dtype=np.int8),
        np.array([0., 0., 1., 2.]), score_kind="logit_up")
    assert result["distinct_scores"] == 3
    assert (result["concordant_pairs"], result["discordant_pairs"],
            result["tied_pairs"], result["auc"]) == (2, 1, 1, .625)
    zero = reference.direction_rank_diagnostics(
        np.array([0, 1], dtype=np.int8),
        np.array([-0., 0.]), score_kind="logit_up")
    assert zero["distinct_scores"] == zero["tied_pairs"] == 1
    assert zero["auc"] == .5


@pytest.mark.parametrize("labels", [[], [0, 0], [1, 1]])
def test_rank_empty_or_single_class_has_no_auc(labels):
    y = np.array(labels, dtype=np.int8)
    result = reference.direction_rank_diagnostics(
        y, np.zeros(len(y)), score_kind="logit_up")
    assert result["auc"] is None
    assert result["up_down_pairs"] == result["concordant_pairs"] == 0
    assert result["discordant_pairs"] == result["tied_pairs"] == 0


def test_rank_extreme_logits_and_readonly_inputs_remain_unchanged():
    limit = np.finfo(np.float64).max
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([-limit, -1000., 1000., limit])
    before_y, before_scores = y.copy(), scores.copy()
    y.setflags(write=False)
    scores.setflags(write=False)
    result = reference.direction_rank_diagnostics(
        y, scores, score_kind="logit_up")
    assert result["auc"] == 1.
    np.testing.assert_array_equal(y, before_y)
    np.testing.assert_array_equal(scores, before_scores)
    assert not y.flags.writeable and not scores.flags.writeable


@pytest.mark.parametrize("fault", [
    "float32", "nan", "inf", "score_shape", "labels_dtype",
    "labels_domain", "labels_shape", "score_kind", "probability_domain",
    "scores_noncontiguous", "labels_noncontiguous",
])
def test_rank_invalid_inputs_reject(fault):
    y = np.array([0, 1], dtype=np.int8)
    scores = np.array([0., 1.])
    kind = "probability_up"
    if fault == "float32": scores = scores.astype(np.float32)
    elif fault == "nan": scores[0] = np.nan
    elif fault == "inf": scores[0] = np.inf
    elif fault == "score_shape": scores = scores[:, None]
    elif fault == "labels_dtype": y = y.astype(np.float64)
    elif fault == "labels_domain": y[0] = 2
    elif fault == "labels_shape": y = y[:, None]
    elif fault == "score_kind": kind = "unknown"
    elif fault == "probability_domain": scores[0] = -1.
    elif fault == "scores_noncontiguous": scores = np.array([0., 0., 1., 1.])[::2]
    elif fault == "labels_noncontiguous": y = np.array([0, 0, 1, 1], dtype=np.int8)[::2]
    with pytest.raises(RuntimeError, match="DIRECTION_PROBABILITY_REFERENCE_"):
        reference.direction_rank_diagnostics(y, scores, score_kind=kind)


def test_crossfold_prior_auc_does_not_imply_within_fold_ranking():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1], dtype=np.int8)
    scores = np.array([.25] * 4 + [.75] * 4)
    folds = np.array([1] * 4 + [2] * 4, dtype=np.int8)
    before = (y.copy(), scores.copy(), folds.copy())
    result = reference.direction_within_fold_rank_diagnostics(
        y, scores, folds, score_kind="probability_up")
    assert result["pooled_crossfold_diagnostic"]["auc"] == .75
    assert result["pair_weighted_within_fold_auc"] == .5
    assert [x["diagnostics"]["auc"] for x in result["per_fold"]] == [.5, .5]
    assert result["within_fold_pair_counts"] == {
        "up_down_pairs": 6, "concordant_pairs": 0,
        "discordant_pairs": 0, "tied_pairs": 6}
    assert result["primary_scope"] == "per_fold"
    assert not result["pooled_crossfold_is_within_fold_evidence"]
    for actual, original in zip((y, scores, folds), before):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("folds", [
    np.array([1., 2.]), np.array([-1, 2]), np.array([1]),
    np.array([1, 0, 2, 0], dtype=np.int8)[::2],
])
def test_rank_invalid_fold_headers_reject(folds):
    with pytest.raises(RuntimeError, match="RANK_FOLD_HEADER"):
        reference.direction_within_fold_rank_diagnostics(
            np.array([0, 1], dtype=np.int8), np.array([0., 1.]),
            folds, score_kind="logit_up")


def test_rank_empty_within_fold_aggregation():
    result = reference.direction_within_fold_rank_diagnostics(
        np.array([], dtype=np.int8), np.array([], dtype=np.float64),
        np.array([], dtype=np.int8), score_kind="logit_up")
    assert result["per_fold"] == []
    assert result["pair_weighted_within_fold_auc"] is None
    assert result["pooled_crossfold_diagnostic"]["auc"] is None


def test_rank_single_class_folds_do_not_create_within_fold_evidence():
    result = reference.direction_within_fold_rank_diagnostics(
        np.array([0, 0, 1, 1], dtype=np.int8),
        np.array([.25, .25, .75, .75]),
        np.array([1, 1, 2, 2], dtype=np.int8), score_kind="probability_up")
    assert result["pooled_crossfold_diagnostic"]["auc"] == 1.
    assert result["pair_weighted_within_fold_auc"] is None
    assert all(x["diagnostics"]["auc"] is None for x in result["per_fold"])


def test_rank_unsorted_tie_pairs_are_permutation_invariant():
    y = np.array([0, 1, 0, 1], dtype=np.int8)
    scores = np.array([0., 0., 1., 2.])
    before = reference.direction_rank_diagnostics(y, scores, score_kind="logit_up")
    order = np.array([3, 0, 2, 1])
    after = reference.direction_rank_diagnostics(
        y[order], scores[order], score_kind="logit_up")
    assert before == after



def test_rank_within_fold_uses_opposite_pair_weights_not_fold_mean():
    result = reference.direction_within_fold_rank_diagnostics(
        np.array([0, 1, 0, 0, 1, 1], dtype=np.int8),
        np.array([0., 1., 1., 1., 0., 0.]),
        np.array([1, 1, 2, 2, 2, 2], dtype=np.int8), score_kind="logit_up")
    assert [x["diagnostics"]["auc"] for x in result["per_fold"]] == [1., 0.]
    assert result["within_fold_pair_counts"] == {
        "up_down_pairs": 5, "concordant_pairs": 1,
        "discordant_pairs": 4, "tied_pairs": 0}
    assert result["pair_weighted_within_fold_auc"] == .2


def test_rank_opposite_pair_counts_exceed_signed_int32_without_overflow():
    labels = np.repeat(np.array([0, 1], dtype=np.int8), 50_000)
    result = reference.direction_rank_diagnostics(
        labels, np.zeros(len(labels)), score_kind="logit_up")
    assert result["up_down_pairs"] == result["tied_pairs"] == 2_500_000_000
    assert type(result["up_down_pairs"]) is type(result["tied_pairs"]) is int
    assert result["concordant_pairs"] == result["discordant_pairs"] == 0
    assert result["auc"] == .5


def test_rank_within_fold_preserves_readonly_labels_scores_and_folds():
    labels = np.array([0, 1, 0, 1], dtype=np.int8)
    scores = np.array([0., 1., 1., 0.])
    folds = np.array([1, 1, 2, 2], dtype=np.int8)
    originals = [a.copy() for a in (labels, scores, folds)]
    for array in (labels, scores, folds):
        array.setflags(write=False)
    result = reference.direction_within_fold_rank_diagnostics(
        labels, scores, folds, score_kind="logit_up")
    assert result["pair_weighted_within_fold_auc"] == .5
    for array, original in zip((labels, scores, folds), originals):
        np.testing.assert_array_equal(array, original)
        assert not array.flags.writeable


def test_rank_single_class_fold_does_not_change_valid_fold_pair_denominator():
    result = reference.direction_within_fold_rank_diagnostics(
        np.array([0, 1, 1, 1], dtype=np.int8),
        np.array([0., 1., -10., 10.]),
        np.array([1, 1, 2, 2], dtype=np.int8), score_kind="logit_up")
    assert [x["diagnostics"]["auc"] for x in result["per_fold"]] == [1., None]
    assert result["within_fold_pair_counts"]["up_down_pairs"] == 1
    assert result["pair_weighted_within_fold_auc"] == 1.


class TestRawSignedFlowRank:
    """Synthetic raw-contract ranks only; no fit or probability scoring."""
    KIND = "raw_signed_flow_contracts"

    @pytest.mark.parametrize("scores,expected", [
        ([-120., -10., 10., 120.], (4, 0, 0, 1.)),
        ([120., 10., -10., -120.], (0, 4, 0, 0.)),
        ([0., -0., 0., -0.], (0, 0, 4, .5)),
    ])
    def test_raw_contract_pairs_keep_fixed_orientation_and_zero_ties(self, scores, expected):
        labels = np.array([0, 0, 1, 1], dtype=np.int8)
        result = reference.direction_rank_diagnostics(
            labels, np.array(scores, dtype=np.float64), score_kind=self.KIND)
        assert result["score_kind"] == self.KIND
        assert result["up_down_pairs"] == 4
        assert (result["concordant_pairs"], result["discordant_pairs"],
                result["tied_pairs"], result["auc"]) == expected

    def test_raw_mixed_negative_and_signed_zero_ties_preserve_readonly_inputs(self):
        labels = np.array([0, 1, 0, 1], dtype=np.int8)
        scores = np.array([-50., -0., 0., 20.], dtype=np.float64)
        originals = (labels.copy(), scores.copy())
        labels.setflags(write=False)
        scores.setflags(write=False)
        result = reference.direction_rank_diagnostics(labels, scores, score_kind=self.KIND)
        assert result["distinct_scores"] == 3
        assert (result["concordant_pairs"], result["discordant_pairs"],
                result["tied_pairs"], result["auc"]) == (3, 0, 1, .875)
        for actual, original in zip((labels, scores), originals):
            np.testing.assert_array_equal(actual, original)
            assert not actual.flags.writeable
        np.testing.assert_array_equal(np.signbit(scores), np.signbit(originals[1]))

    def test_raw_within_fold_pair_and_tie_weights_match_monotone_probability_ranks(self):
        labels = np.array([0, 1, 0, 0, 1, 1], dtype=np.int8)
        scores = np.array([-10., 10., 10., 0., 0., 0.], dtype=np.float64)
        folds = np.array([1, 1, 2, 2, 2, 2], dtype=np.int8)
        raw = reference.direction_within_fold_rank_diagnostics(
            labels, scores, folds, score_kind=self.KIND)
        probability_rank = reference.direction_within_fold_rank_diagnostics(
            labels, np.array([0., 1., 1., .5, .5, .5]), folds,
            score_kind="probability_up")
        assert raw["score_kind"] == self.KIND
        assert all(row["diagnostics"]["score_kind"] == self.KIND for row in raw["per_fold"])
        assert [row["diagnostics"]["auc"] for row in raw["per_fold"]] == [1., .25]
        assert raw["within_fold_pair_counts"] == probability_rank["within_fold_pair_counts"] == {
            "up_down_pairs": 5, "concordant_pairs": 1,
            "discordant_pairs": 2, "tied_pairs": 2}
        assert raw["pair_weighted_within_fold_auc"] == probability_rank["pair_weighted_within_fold_auc"] == .4
        assert raw["pooled_crossfold_diagnostic"]["auc"] == probability_rank["pooled_crossfold_diagnostic"]["auc"]
        assert not raw["pooled_crossfold_is_within_fold_evidence"]

    @pytest.mark.parametrize("nonfinite", [np.nan, np.inf])
    def test_raw_kind_does_not_bypass_finite_score_validation(self, nonfinite):
        with pytest.raises(RuntimeError, match="RANK_SCORE_NONFINITE"):
            reference.direction_rank_diagnostics(
                np.array([0, 1], dtype=np.int8), np.array([nonfinite, 10.]),
                score_kind=self.KIND)

    def test_raw_contracts_are_not_admitted_as_probability_kind(self):
        labels = np.array([0, 1], dtype=np.int8)
        scores = np.array([-10., 10.], dtype=np.float64)
        assert reference.direction_rank_diagnostics(labels, scores, score_kind=self.KIND)["auc"] == 1.
        with pytest.raises(RuntimeError, match="RANK_PROBABILITY_DOMAIN"):
            reference.direction_rank_diagnostics(labels, scores, score_kind="probability_up")


def _h4_contract(width=2, *, design_ref=None):
    return reference.h4_linear_contract(feature_width=width, view_contract_sha256='a'*64,
        normalization_contract_sha256='b'*64, input_binding_contract_sha256='c'*64,
        task_contract_sha256='d'*64, fit_prior_contract_sha256='e'*64,
        design_ref=reference.H4_LINEAR_DESIGN if design_ref is None else design_ref)


def _h4_case():
    matrix = np.array([[-3.,1.],[-2.,1.],[-1.,1.],[1.,1.],[2.,1.],[3.,1.],[1000.,-1000.],[-1000.,1000.]],np.float64)
    labels = np.array([0,1,2,0,1,2,-1,-1],np.int64)
    mask = np.array([True]*6+[False]*2,np.bool_)
    return matrix,labels,mask


@pytest.fixture(scope='module')
def h4_fitted_case():
    x,y,mask = _h4_case();spec = _h4_contract()
    state = reference.fit_h4_linear_reference(x,y,mask,contract=spec)
    return x,y,mask,spec,state


def test_h4_linear_contract_zero_initial_is_separate_from_native_prior_and_old_binary():
    spec=_h4_contract();zero=reference.h4_linear_zero_state(spec);x,_,_=_h4_case()
    assert spec['solver_config']==reference.fixed_direction_probability_config()
    assert spec['component_order']==['PREFERENCE_EVENT','UP_GIVEN_PREFERENCE_EVENT']
    assert spec['initial_component_logits_float32']==[0.,0.] and not spec['intercept_penalized']
    assert spec['solver_resume_authority'] is False
    prediction=reference.predict_h4_linear_reference(x,zero,contract=spec)
    assert prediction['h4_preference_component_logits'].dtype==np.float32
    np.testing.assert_array_equal(prediction['h4_preference_component_logits'].view(np.uint32),np.zeros((len(x),2),np.uint32))
    assert prediction['h4_preference_prediction_valid'].all()
    assert zero['FIT_support']['full_rows']==0 and not zero['n_iter_i64'].any()
    with pytest.raises(RuntimeError,match='FIT_STATE'):
        reference.predict_direction_probability_reference(x,zero)


def test_h4_linear_fit_uses_two_fresh_exact_binary_populations_and_f64_classifier_parity(monkeypatch):
    x,y,mask=_h4_case();before=(x.copy(),y.copy(),mask.copy());spec=_h4_contract();models=[];original=LogisticRegression.fit
    def counted(model,matrix,labels,*args,**kwargs):
        models.append((model,matrix.copy(),labels.copy(),kwargs))
        return original(model,matrix,labels,*args,**kwargs)
    monkeypatch.setattr(LogisticRegression,'fit',counted)
    state=reference.fit_h4_linear_reference(x,y,mask,contract=spec,split='train')
    assert len(models)==2 and models[0][0] is not models[1][0]
    np.testing.assert_array_equal(models[0][1],x[mask]);np.testing.assert_array_equal(models[0][2],y[mask]<2)
    side=mask&(y<2)
    np.testing.assert_array_equal(models[1][1],x[side]);np.testing.assert_array_equal(models[1][2],y[side]==0)
    assert all(not kwargs for _,_,_,kwargs in models)
    assert state['FIT_support']=={'full_rows':8,'known_rows':6,'unknown_rows':2,'class_counts':[2,2,2],
        'event_class_counts':[2,4],'side_class_counts':[2,2]}
    for j,(model,_,_,_)in enumerate(models):
        assert model.get_params()['warm_start'] is False and model.get_params()['C']==1.
        np.testing.assert_array_equal(state['coef_f64'][j],model.coef_[0])
        np.testing.assert_array_equal(reference._h4_linear_decision(x,state['coef_f64'][j],state['intercept_f64'][j:j+1]),model.decision_function(x))
    expected=np.column_stack([model.decision_function(x)for model,_,_,_ in models]).astype(np.float32)
    np.testing.assert_array_equal(reference.predict_h4_linear_reference(x,state,contract=spec)['h4_preference_component_logits'],expected)
    for actual,expected in zip((x,y,mask),before):np.testing.assert_array_equal(actual,expected)


def test_h4_linear_numeric_state_json_npz_readback_predicts_bitexact_without_solver(h4_fitted_case,tmp_path,monkeypatch):
    import json
    x,_,_,spec,state=h4_fitted_case
    arrays=('coef_f64','intercept_f64','n_iter_i64')
    header={k:v for k,v in state.items()if k not in arrays}
    (tmp_path/'header.json').write_text(json.dumps(header,sort_keys=True,allow_nan=False))
    np.savez(tmp_path/'state.npz',**{k:state[k]for k in arrays})
    restored=json.loads((tmp_path/'header.json').read_text())
    with np.load(tmp_path/'state.npz',allow_pickle=False)as saved:
        assert set(saved.files)==set(arrays);restored.update({k:saved[k]for k in saved.files})
    reference.require_h4_linear_state(restored,contract=spec)
    for k in arrays:np.testing.assert_array_equal(restored[k],state[k])
    before=reference.predict_h4_linear_reference(x,state,contract=spec)
    monkeypatch.setattr(LogisticRegression,'fit',lambda *a,**k:pytest.fail('frozen prediction refit'))
    after=reference.predict_h4_linear_reference(x,restored,contract=spec)
    for k in before:np.testing.assert_array_equal(before[k],after[k])
    assert restored['phase']=='FIT' and restored['n_iter_i64'].dtype==np.int64


@pytest.mark.parametrize('fault',['split','labels_dtype','mask_dtype','unknown_is_unres','known_invalid','missing_unres','missing_up','row_count','matrix_f32'])
def test_h4_linear_invalid_support_rejects_before_any_classifier_fit(monkeypatch,fault):
    x,y,mask=_h4_case();split='train'
    if fault=='split':split='CONTROL'
    if fault=='labels_dtype':y=y.astype(np.int8)
    if fault=='mask_dtype':mask=mask.astype(np.int8)
    if fault=='unknown_is_unres':y[-1]=2
    if fault=='known_invalid':y[0]=-1
    if fault=='missing_unres':y[y==2]=0
    if fault=='missing_up':y[y==0]=1
    if fault=='row_count':x=x[:-1].copy()
    if fault=='matrix_f32':x=x.astype(np.float32)
    monkeypatch.setattr(LogisticRegression,'fit',lambda *a,**k:pytest.fail('invalid domain reached fit'))
    with pytest.raises(RuntimeError,match='DIRECTION_PROBABILITY_REFERENCE_'):
        reference.fit_h4_linear_reference(x,y,mask,contract=_h4_contract(),split=split)


@pytest.mark.parametrize('fault',['extra_classifier','phase','coef_dtype','coef_shape','coef_nonfinite','intercept','n_iter','n_iter_dtype',
    'known_count','event_count','side_count','support_bool','contract_norm','contract_solver'])
def test_h4_linear_state_validation_rejects_wrong_header_or_numeric_state(h4_fitted_case,fault):
    x,_,_,spec,original=h4_fitted_case;state=deepcopy(original)
    if fault=='extra_classifier':state['classifier']='forbidden_opaque_state'
    if fault=='phase':state['phase']='old_binary'
    if fault=='coef_dtype':state['coef_f64']=state['coef_f64'].astype(np.float32)
    if fault=='coef_shape':state['coef_f64']=state['coef_f64'][:1].copy()
    if fault=='coef_nonfinite':state['coef_f64'][0,0]=np.nan
    if fault=='intercept':state['intercept_f64'][0]=np.inf
    if fault=='n_iter':state['n_iter_i64'][0]=501
    if fault=='n_iter_dtype':state['n_iter_i64']=state['n_iter_i64'].astype(np.float64)
    if fault=='known_count':state['FIT_support']['known_rows']+=1
    if fault=='event_count':state['FIT_support']['event_class_counts'].reverse()
    if fault=='side_count':state['FIT_support']['side_class_counts'][0]+=1
    if fault=='support_bool':state['FIT_support']['unknown_rows']=True
    if fault=='contract_norm':state['contract']['normalization_contract_sha256']='f'*64
    if fault=='contract_solver':state['contract']['solver_config']['C']=2.
    with pytest.raises(RuntimeError,match='H4_LINEAR_'):
        reference.predict_h4_linear_reference(x,state,contract=spec)


def test_h4_linear_old_fitted_state_is_never_relabelled(fitted_case):
    x,_,old=fitted_case
    with pytest.raises(RuntimeError,match='H4_LINEAR_STATE_IDENTITY'):
        reference.predict_h4_linear_reference(x,old,contract=_h4_contract())


@pytest.mark.parametrize('warning_type',[ConvergenceWarning,RuntimeWarning])
def test_h4_linear_any_fit_warning_is_fatal(monkeypatch,warning_type):
    x,y,mask=_h4_case()
    def warning_only(self,*args,**kwargs):
        warnings.warn('synthetic H4 warning',warning_type);return self
    monkeypatch.setattr(LogisticRegression,'fit',warning_only)
    with pytest.raises(RuntimeError,match='H4_LINEAR_FIT_WARNING'):
        reference.fit_h4_linear_reference(x,y,mask,contract=_h4_contract())


def test_h4_linear_nonfinite_f32_cast_is_rejected_without_clipping(h4_fitted_case):
    x,_,_,spec,original=h4_fitted_case;state=deepcopy(original);state['coef_f64'][0,0]=1e100
    with pytest.raises(RuntimeError,match='H4_LINEAR_F32_PRIMITIVE_NONFINITE'):
        reference.predict_h4_linear_reference(x,state,contract=spec)


def test_h4_linear_zero_initial_cannot_carry_fitted_parameters():
    spec=_h4_contract();state=reference.h4_linear_zero_state(spec);state['intercept_f64'][0]=.1
    with pytest.raises(RuntimeError,match='H4_LINEAR_EXACT_ZERO_INITIAL'):
        reference.require_h4_linear_state(state,contract=spec)


@pytest.mark.parametrize('component,available', [('event', True), ('event', False), ('side', True), ('side', False)])
@pytest.mark.parametrize('warning_type', [ConvergenceWarning, RuntimeWarning])
def test_h4_linear_warning_error_preserves_component_category_text_and_actual_iterations(monkeypatch, component, available, warning_type):
    import json
    x,y,mask=_h4_case();calls=[];message='synthetic LBFGS stopped before convergence: original diagnostic text'
    warning_call=1 if component=='event'else 2
    def fake_fit(model,matrix,labels):
        calls.append((id(model),len(matrix)))
        if len(calls)==warning_call:
            if available:model.n_iter_=np.array([500],np.int64)
            warnings.warn(message,warning_type)
            return model
        model.classes_=np.array([0,1],np.int64)
        model.coef_=np.zeros((1,matrix.shape[1]),np.float64);model.intercept_=np.zeros(1,np.float64)
        model.n_iter_=np.array([7],np.int64);model.n_features_in_=matrix.shape[1]
        return model
    monkeypatch.setattr(LogisticRegression,'fit',fake_fit)
    with pytest.raises(RuntimeError,match='H4_LINEAR_FIT_WARNING:')as raised:
        reference.fit_h4_linear_reference(x,y,mask,contract=_h4_contract())
    details=json.loads(str(raised.value).split('H4_LINEAR_FIT_WARNING:',1)[1])
    assert details['component']==component and details['warning_count']==1
    assert details['warnings']==[{'category':warning_type.__module__+'.'+warning_type.__qualname__,'message':message,'message_truncated':False}]
    if available:assert details['n_iter']==500
    else:assert 'n_iter'not in details
    assert len(calls)==warning_call and len({identity for identity,_ in calls})==warning_call


def test_h4_linear_warning_error_has_bounded_diagnostics_and_still_rejects(monkeypatch):
    import json
    x,y,mask=_h4_case()
    def warned(model,*args,**kwargs):
        model.n_iter_=np.array([500],np.int64)
        for index in range(10):warnings.warn(str(index)+':'+'x'*20000,ConvergenceWarning)
        return model
    monkeypatch.setattr(LogisticRegression,'fit',warned)
    with pytest.raises(RuntimeError,match='H4_LINEAR_FIT_WARNING:')as raised:
        reference.fit_h4_linear_reference(x,y,mask,contract=_h4_contract())
    details=json.loads(str(raised.value).split('H4_LINEAR_FIT_WARNING:',1)[1])
    assert details['warning_count']==10 and details['warnings_omitted']==7 and len(details['warnings'])==3
    assert [row['message'][:2]for row in details['warnings']]==['0:','1:','2:']
    assert all(len(row['message'])==768 and row['message_truncated'] for row in details['warnings']) and len(str(raised.value))<4096


def test_h4_linear_budget002_getter_has_one_fixed_override_and_returns_copies():
    old=reference.h4_linear_solver_config(reference.H4_LINEAR_DESIGN)
    new=reference.h4_linear_solver_config(reference.H4_LINEAR_DESIGN_002)
    assert old==reference.fixed_direction_probability_config() and old['max_iter']==500 and new['max_iter']==2000
    assert {k:v for k,v in old.items()if k!='max_iter'}=={k:v for k,v in new.items()if k!='max_iter'}
    new['C']=2.;new['max_iter']=1
    assert reference.h4_linear_solver_config(reference.H4_LINEAR_DESIGN_002)['C']==1.
    assert reference.h4_linear_solver_config(reference.H4_LINEAR_DESIGN_002)['max_iter']==2000
    assert reference.fixed_direction_probability_config()['max_iter']==500
    with pytest.raises(RuntimeError,match='H4_LINEAR_SOLVER_DESIGN'):
        reference.h4_linear_solver_config({'path':'/unadopted.json','sha256':'f'*64})


def test_h4_linear_budget002_is_fresh_contract_and_rejects_old_state():
    old=_h4_contract();new=_h4_contract(design_ref=reference.H4_LINEAR_DESIGN_002)
    changed={k for k in old if old[k]!=new[k]}
    assert changed=={'contract_sha256','solver_config','design_ref'}
    first=reference.h4_linear_zero_state(old);second=reference.h4_linear_zero_state(new)
    for key in ('coef_f64','intercept_f64','n_iter_i64'):
        np.testing.assert_array_equal(first[key],second[key]);assert first[key]is not second[key]
    assert new['initial_component_logits_float32']==[0.,0.]
    with pytest.raises(RuntimeError,match='H4_LINEAR_STATE_IDENTITY'):
        reference.require_h4_linear_state(first,contract=new)


def _fake_fitted_classifier(config, *, n_iter=1500, width=2):
    model=LogisticRegression(**config);model.classes_=np.array([0,1],np.int64)
    model.coef_=np.zeros((1,width),np.float64);model.intercept_=np.zeros(1,np.float64)
    model.n_iter_=np.array([n_iter],np.int64);model.n_features_in_=width
    return model


def test_h4_linear_budget002_explicit_validation_does_not_open_legacy_budget():
    config=reference.h4_linear_solver_config(reference.H4_LINEAR_DESIGN_002)
    new=_fake_fitted_classifier(config)
    assert reference._require_classifier(new,width=2,config=config)==1500
    with pytest.raises(RuntimeError,match='CLASSIFIER_CONFIG'):
        reference._require_classifier(new,width=2)
    old=_fake_fitted_classifier(reference.fixed_direction_probability_config(),n_iter=501)
    with pytest.raises(RuntimeError,match='ITERATIONS'):
        reference._require_classifier(old,width=2)
    new.n_iter_[0]=2001
    with pytest.raises(RuntimeError,match='ITERATIONS'):
        reference._require_classifier(new,width=2,config=config)


@pytest.mark.parametrize('fault',['max_iter','C','tol','class_weight','warm_start','typed_max_iter','extra'])
def test_h4_linear_budget002_validator_rejects_noncanonical_explicit_config(fault):
    canonical=reference.h4_linear_solver_config(reference.H4_LINEAR_DESIGN_002)
    model=_fake_fitted_classifier(canonical);bad=canonical.copy()
    if fault=='max_iter':bad['max_iter']=1000
    if fault=='C':bad['C']=2.
    if fault=='tol':bad['tol']=1e-3
    if fault=='class_weight':bad['class_weight']='balanced'
    if fault=='warm_start':bad['warm_start']=True
    if fault=='typed_max_iter':bad['max_iter']=2000.
    if fault=='extra':bad['another_option']=True
    with pytest.raises(RuntimeError,match='CLASSIFIER_EXPLICIT_CONFIG'):
        reference._require_classifier(model,width=2,config=bad)


def test_h4_linear_budget002_fit_passes_fixed_spec_config_to_two_fresh_classifiers(monkeypatch):
    x,y,mask=_h4_case();spec=_h4_contract(design_ref=reference.H4_LINEAR_DESIGN_002);calls=[]
    def fake_fit(model,matrix,labels):
        calls.append((id(model),model.get_params(deep=False),len(matrix)))
        assert model.get_params()['max_iter']==2000 and model.get_params()['C']==1.
        assert model.get_params()['warm_start']is False
        model.classes_=np.array([0,1],np.int64);model.coef_=np.zeros((1,matrix.shape[1]),np.float64)
        model.intercept_=np.zeros(1,np.float64);model.n_iter_=np.array([1500],np.int64);model.n_features_in_=matrix.shape[1]
        return model
    monkeypatch.setattr(LogisticRegression,'fit',fake_fit)
    state=reference.fit_h4_linear_reference(x,y,mask,contract=spec)
    assert len(calls)==2 and calls[0][0]!=calls[1][0]and[c[2]for c in calls]==[6,4]
    assert state['contract']==spec and state['n_iter_i64'].tolist()==[1500,1500]
    reference.require_h4_linear_state(state,contract=spec)
    prediction=reference.predict_h4_linear_reference(x,state,contract=spec)
    np.testing.assert_array_equal(prediction['h4_preference_component_logits'],np.zeros((len(x),2),np.float32))


def test_h4_linear_budget002_retains_hard_warning_failure_with_actual_details(monkeypatch):
    import json
    x,y,mask=_h4_case();spec=_h4_contract(design_ref=reference.H4_LINEAR_DESIGN_002)
    def warning_only(model,*args,**kwargs):
        assert model.get_params()['max_iter']==2000
        model.n_iter_=np.array([2000],np.int64)
        warnings.warn('synthetic fixed-budget stop',ConvergenceWarning);return model
    monkeypatch.setattr(LogisticRegression,'fit',warning_only)
    with pytest.raises(RuntimeError,match='H4_LINEAR_FIT_WARNING:')as raised:
        reference.fit_h4_linear_reference(x,y,mask,contract=spec)
    details=json.loads(str(raised.value).split('H4_LINEAR_FIT_WARNING:',1)[1])
    assert details['component']=='event'and details['n_iter']==2000
    assert details['warnings'][0]['category']=='sklearn.exceptions.ConvergenceWarning'



def _h4_frozen_contribution_case():
    x, y, mask = _h4_case()
    t = x[:, 0]
    x = np.ascontiguousarray(np.column_stack((t, np.ones(len(t)), t + np.arange(len(t)) % 2,
                                              np.ones(len(t)))), dtype=np.float64)
    spec = _h4_contract(width=4)
    state = {'schema_version': reference.H4_LINEAR_SCHEMA + '_state', 'contract': spec, 'phase': 'FIT',
        'FIT_support': reference._h4_linear_support(y, mask),
        'coef_f64': np.array([[1., .5, -.75, .25], [-2., 1., 2.5, -.5]], np.float64),
        'intercept_f64': np.array([.125, -.25], np.float64), 'n_iter_i64': np.array([1, 1], np.int64)}
    metadata = [('seq_x', 'M5', 'trend_ema_encoder', 0, None),
                ('seq_x', 'M5', 'trend_ema_encoder', 1, None),
                ('seq_h4', 'H4', 'smc_liquidity_encoder', 0, None),
                ('ctx_cat', None, 'session_regime_encoder', 0, 0)]
    columns = []
    for i, (surface, tf, owner, field, category) in enumerate(metadata):
        static = surface == 'ctx_cat'
        columns.append({'index': i, 'surface': surface, 'timeframe': tf,
            'landmark_position': None if static else 0, 'source_row': None if static else 3,
            'field_name': 'session_id' if static else 'synthetic_' + str(field), 'field_index': field,
            'encoded_name': surface + '.synthetic_' + str(field), 'category_value': category,
            'specialist': owner, 'native_xau_d1': False, 'ctx_cont_alias_index': None})
    lineage = {'schema_version': 'gx1_native_m5_price_path_research_v1_flat_column_lineage',
        'view_contract_sha256': spec['view_contract_sha256'],
        'profile_binding': {'name': 'synthetic_mechanics_only', 'contract_sha256': 'f' * 64},
        'flat_width': 4, 'columns': columns}
    lineage['contract_sha256'] = reference._h4_linear_sha(lineage)
    issues = np.array(['2021-01-03', '2021-01-04', '2021-01-05', '2021-02-03',
                       '2021-02-04', '2021-02-05', '2021-03-03', '2021-03-04'],
                      dtype='datetime64[ns]').astype(np.int64)
    saved = reference.predict_h4_linear_reference(x, state, contract=spec)['h4_preference_component_logits']
    args = dict(contract=spec, lineage=lineage, lineage_contract_sha256=lineage['contract_sha256'],
        preference_class_i64=y, preference_mask_bool=mask, issue_ns_i64=issues, saved_component_logits_f32=saved)
    return x, state, args


def test_h4_frozen_contribution_matches_independent_columns_groups_intercept_and_masks(monkeypatch):
    x, state, args = _h4_frozen_contribution_case()
    before = x.copy(), deepcopy(state), deepcopy(args)
    monkeypatch.setattr(LogisticRegression, 'fit', lambda *a, **k: pytest.fail('frozen attribution fitted a classifier'))
    report = reference.frozen_h4_linear_contribution_report(x, state, **args)
    assert report['canonical_saved_F32_logits_bitexact'] and not report['fit_or_model_selection_performed']
    assert not report['causal_feature_utility_or_economic_edge_proven']
    assert report['all_observed_UTC_months'] == ['2021-01', '2021-02', '2021-03']
    assert sorted(i for g in report['groups'] for i in g['column_indices']) == list(range(x.shape[1]))
    for column in report['input_columns']:
        i = column['index']
        assert column['normalized_input']['count'] == len(x)
        assert column['normalized_input']['mean'] == x[:, i].mean()
        for k, weighted in enumerate(column['weighted_components']):
            values = x[:, i] * state['coef_f64'][k, i]
            np.testing.assert_allclose([weighted['mean'], weighted['population_variance'], weighted['RMS'],
                weighted['mean_absolute'], weighted['min'], weighted['max']],
                [values.mean(), values.var(), np.sqrt(np.mean(values ** 2)), np.mean(np.abs(values)), values.min(), values.max()])
    for k, component in enumerate(report['components']):
        z = x @ state['coef_f64'][k] + state['intercept_f64'][k]
        known = args['preference_mask_bool'].copy()
        if k: known &= args['preference_class_i64'] < 2
        labels = (args['preference_class_i64'] < 2 if not k else args['preference_class_i64'] == 0).astype(np.float64)
        assert component['pooled']['known_component_rows'] == int(known.sum())
        assert component['pooled']['intercept']['moments']['population_variance'] == 0
        assert component['pooled']['intercept']['value'] == state['intercept_f64'][k]
        for metadata, group in zip(report['groups'], component['pooled']['groups']):
            values = np.sum(x[:, metadata['column_indices']] * state['coef_f64'][k, metadata['column_indices']], axis=1)
            np.testing.assert_allclose(group['moments']['mean'], values.mean())
            np.testing.assert_allclose(group['moments']['quantiles']['values'],
                np.quantile(values, [0, .5, .9, .95, .99, 1], method='linear'))
            expected = np.mean((values[known] - values[known].mean()) * (labels[known] - labels[known].mean()))
            measured = group['target_covariance']
            assert abs(measured['value'] - expected) <= measured['roundoff_bound']
        for identity in ('logit_target_covariance_identity', 'logit_variance_identity'):
            result = component['pooled'][identity]
            assert result['within_bound'] and abs(result['residual']) <= result['roundoff_bound']
        empty_month = component['per_UTC_month']['2021-03']
        assert empty_month['rows'] == 2 and empty_month['known_component_rows'] == 0
        assert empty_month['logit_target_covariance_identity'] == {'count': 0, 'defined': False}
        assert 'value' not in empty_month['groups'][0]['target_covariance']
    assert any(g['logit_variance_contribution']['value'] < 0 for g in report['components'][0]['pooled']['groups'])
    np.testing.assert_array_equal(x, before[0])
    for name in reference._H4_LINEAR_ARRAYS: np.testing.assert_array_equal(state[name], before[1][name])
    for name in ('preference_class_i64', 'preference_mask_bool', 'issue_ns_i64', 'saved_component_logits_f32'):
        np.testing.assert_array_equal(args[name], before[2][name])
    assert args['lineage'] == before[2]['lineage']


def test_h4_frozen_contribution_shifted_moments_preserve_large_offset_cancellation():
    a = np.array([1e12, 1e12 + 1, 1e12 + 2, 1e12 + 3, 1e12 + 4], np.float64)
    moments = reference._h4_contribution_moments(a)
    covariance = reference._h4_contribution_covariance(a, a)
    assert moments['population_variance'] == covariance['value'] == 2.0
    assert covariance['operations_bound'] == 6 * len(a) + 2
    assert covariance['roundoff_bound'] > 0
    constant = reference._h4_contribution_covariance(np.full(5, .125), a)
    assert constant['value'] == constant['roundoff_bound'] == 0


@pytest.mark.parametrize('fault', ['saved_logits', 'saved_dtype', 'lineage_binding', 'duplicate_column',
    'lineage_width', 'lineage_surface', 'state_phase', 'unknown_recoded', 'axis', 'matrix_nonfinite'])
def test_h4_frozen_contribution_rejects_drift_before_attribution(fault):
    x, state, args = _h4_frozen_contribution_case()
    if fault == 'saved_logits': args['saved_component_logits_f32'][0, 0] = np.nextafter(args['saved_component_logits_f32'][0, 0], np.float32(np.inf))
    elif fault == 'saved_dtype': args['saved_component_logits_f32'] = args['saved_component_logits_f32'].astype(np.float64)
    elif fault == 'lineage_binding': args['lineage_contract_sha256'] = '0' * 64
    elif fault in ('duplicate_column', 'lineage_width', 'lineage_surface'):
        if fault == 'duplicate_column': args['lineage']['columns'][1] = {**args['lineage']['columns'][0], 'index': 1}
        elif fault == 'lineage_width': args['lineage']['flat_width'] = 3
        else: args['lineage']['columns'][0]['timeframe'] = 'D1'
        args['lineage']['contract_sha256'] = reference._h4_linear_sha({k:v for k,v in args['lineage'].items() if k != 'contract_sha256'})
        args['lineage_contract_sha256'] = args['lineage']['contract_sha256']
    elif fault == 'state_phase': state['phase'] = 'INITIAL'
    elif fault == 'unknown_recoded': args['preference_class_i64'][-1] = 0
    elif fault == 'axis': args['issue_ns_i64'][1] = args['issue_ns_i64'][0]
    else: x[0, 0] = np.nan
    with pytest.raises(RuntimeError, match='H4_|MATRIX'):
        reference.frozen_h4_linear_contribution_report(x, state, **args)


def test_h4_frozen_contribution_rejects_nonfinite_moment_without_clipping():
    x, state, args = _h4_frozen_contribution_case()
    x[:, 0] = 1e200; state['coef_f64'][:, 0] = 0
    args['saved_component_logits_f32'] = reference.predict_h4_linear_reference(x, state,
        contract=args['contract'])['h4_preference_component_logits']
    with pytest.raises(RuntimeError, match='MOMENT_OVERFLOW'):
        reference.frozen_h4_linear_contribution_report(x, state, **args)


def test_h4_frozen_contribution_identity_rejects_exceeded_derived_bound():
    one = {'count': 5, 'defined': True, 'value': 1., 'roundoff_bound': 0.}
    zero = {**one, 'value': 0.}
    with pytest.raises(RuntimeError, match='COVARIANCE_IDENTITY'):
        reference._h4_contribution_identity(one, [zero], propagation_bound=0.)


# Synthetic dependency identities qualify mechanics only, never market signal.
def _independent_population_covariance(matrix):
    from fractions import Fraction
    rows, width = matrix.shape
    if not rows:
        return None
    values = [[Fraction.from_float(float(value)) for value in row] for row in matrix]
    means = [sum(row[column] for row in values) / rows for column in range(width)]
    return np.array([[float(sum((row[i] - means[i]) * (row[j] - means[j]) for row in values) / rows)
                      for j in range(width)] for i in range(width)], np.float64)


def test_h4_dependency_vectorized_covariance_bounds_exact_rational_large_offsets_and_constants():
    values = np.array([[1e12, -1e12, .125], [1e12 + 1, -1e12 + 3, .125],
                       [1e12 + 2, -1e12 + 1, .125], [1e12 + 5, -1e12 - 2, .125]], np.float64)
    statistics = reference._h4_dependency_statistics(values)
    exact = _independent_population_covariance(values)
    measured = statistics['population_covariance']
    assert np.all(np.abs(measured - exact) <= statistics['covariance_roundoff_bound'])
    assert statistics['covariance_operations_bound_per_nonconstant_pair'] == 6 * len(values) + 2
    assert statistics['mean_operations_bound_per_nonconstant_column'] == 2 * len(values) + 1
    assert statistics['symmetry_within_roundoff_bound']
    summary = reference._h4_dependency_summary(statistics, width=3)
    assert summary['constant_group_indices'] == [2]
    assert all(row[2] is None for row in summary['population_correlation'])
    assert summary['population_correlation'][2] == [None, None, None]
    assert summary['population_covariance'][2] == [0., 0., 0.]
    assert summary['covariance_roundoff_bound'][2] == [0., 0., 0.]


def test_h4_dependency_pair_correlations_match_exact_rational_moments_without_clipping():
    values = np.array([[0., 1., 3.], [1., 3., 1.], [2., 0., 4.], [4., 2., 2.]], np.float64)
    exact = _independent_population_covariance(values)
    expected = exact / np.sqrt(np.outer(np.diag(exact), np.diag(exact)))
    summary = reference._h4_dependency_summary(reference._h4_dependency_statistics(values), width=3)
    correlation = np.array(summary['population_correlation'])
    bound = np.array(summary['correlation_roundoff_bound'])
    assert np.all(np.abs(correlation - expected) <= bound)
    assert summary['undefined_correlation_pairs'] == 0
    assert summary['correlation_point_operations_bound_per_defined_pair'] == 3
    assert summary['covariance_symmetry_within_roundoff_bound']
    assert summary['correlation_symmetry_within_roundoff_bound']


def test_h4_dependency_full_report_all_groups_months_class_masks_and_no_fitting(monkeypatch):
    x, state, args = _h4_frozen_contribution_case()
    before = x.copy(), deepcopy(state), deepcopy(args)
    monkeypatch.setattr(LogisticRegression, 'fit', lambda *a, **k: pytest.fail('dependency diagnostic fitted'))
    monkeypatch.setattr(reference, 'frozen_h4_linear_contribution_report',
        lambda *a, **k: pytest.fail('dependency diagnostic repeated old full-column report'))
    report = reference.frozen_h4_linear_dependency_report(x, state, **args)
    assert report['canonical_saved_F32_logits_bitexact']
    assert not report['fit_or_model_selection_performed']
    assert not report['causal_feature_utility_or_economic_edge_proven']
    assert not report['roundoff_bounds_are_sampling_uncertainty']
    assert report['group_count'] == 3 and report['all_observed_UTC_months'] == ['2021-01', '2021-02', '2021-03']
    for k, component in enumerate(report['components']):
        group_values = np.column_stack([np.sum(x[:, group['column_indices']]
            * state['coef_f64'][k, group['column_indices']], axis=1) for group in report['groups']])
        known = args['preference_mask_bool'].copy()
        if k: known &= args['preference_class_i64'] < 2
        outcomes = (args['preference_class_i64'] < 2 if not k else args['preference_class_i64'] == 0).astype(np.float64)
        for name, cohort in [('pooled', component['pooled']), *component['per_UTC_month'].items()]:
            selected = np.ones(len(x), bool) if name == 'pooled' else args['issue_ns_i64'].astype('datetime64[ns]').astype('datetime64[M]') == np.datetime64(name)
            take = selected & known
            assert cohort['known_component_rows'] == int(take.sum())
            for scope, mask in [('all_issues', selected), ('component_known_issues', take)]:
                summary = cohort[scope]
                assert summary['count'] == int(mask.sum())
                if not mask.any():
                    assert summary == {'count': 0, 'defined': False,
                        'canonical_logit_variance_pair_sum_identity': {'count': 0, 'defined': False}}
                    continue
                pair_identity = summary['canonical_logit_variance_pair_sum_identity']
                assert pair_identity['within_roundoff_bound']
                assert abs(pair_identity['residual']) <= pair_identity['roundoff_bound']
                exact = _independent_population_covariance(group_values[mask])
                assert np.all(np.abs(np.array(summary['population_covariance']) - exact)
                    <= np.array(summary['covariance_roundoff_bound']))
            mixture = cohort['known_class_mixture']
            assert mixture['class_counts_binary_0_1'] == [int(np.sum(take & (outcomes == value))) for value in (0, 1)]
            if take.any():
                joined = np.column_stack((group_values[take], outcomes[take]))
                exact_target = _independent_population_covariance(joined)[:-1, -1]
                assert np.all(np.abs(np.array(mixture['known_group_target_covariance']) - exact_target)
                    <= np.array(mixture['known_group_target_covariance_roundoff_bound']))
            if mixture.get('both_classes_observed'):
                assert mixture['identities_within_roundoff_bound']
                assert np.all(np.abs(mixture['target_covariance_identity_residual']) <= np.array(mixture['target_covariance_identity_roundoff_bound']))
                assert np.all(np.abs(mixture['covariance_identity_residual']) <= np.array(mixture['covariance_identity_roundoff_bound']))
        assert component['known_logit_target_covariance_identity']['within_bound']
        month = component['pooled_known_target_month_mixture']
        assert month['identity_within_roundoff_bound']
        assert month['known_UTC_months'] == ['2021-01', '2021-02']
        assert sum(month['known_rows_by_UTC_month']) == int(known.sum())
        assert np.all(np.abs(month['identity_residual']) <= np.array(month['identity_roundoff_bound']))
    np.testing.assert_array_equal(x, before[0])
    for key in reference._H4_LINEAR_ARRAYS: np.testing.assert_array_equal(state[key], before[1][key])
    for key in ('preference_class_i64', 'preference_mask_bool', 'issue_ns_i64', 'saved_component_logits_f32'):
        np.testing.assert_array_equal(args[key], before[2][key])
    assert args['lineage'] == before[2]['lineage']


def test_h4_dependency_class_covariance_and_month_mixture_separate_pooled_association():
    # Each month has zero within-month association; changing means/priors creates pooled association.
    values = np.array([[0., 1.], [0., 2.], [4., 1.], [4., 2.]], np.float64)
    outcomes = np.array([0., 0., 1., 1.], np.float64)
    known = np.ones(4, bool)
    pooled_report, pooled = reference._h4_dependency_cohort(values, outcomes, known, known)
    monthly = {}
    for index, name in enumerate(('early', 'late')):
        _, monthly[name] = reference._h4_dependency_cohort(values, outcomes, known,
            np.array([index == 0, index == 0, index == 1, index == 1]))
    mixture = reference._h4_dependency_month_mixture(pooled, monthly, width=2)
    assert mixture['weighted_within_month_group_target_covariance'] == [0., 0.]
    assert mixture['between_month_group_mean_and_target_prior_covariance'] == [1., 0.]
    assert mixture['pooled_group_target_covariance'] == [1., 0.]
    classes = pooled_report['known_class_mixture']
    assert classes['conditional_mean_difference_1_minus_0'] == [4., 0.]
    assert classes['target_covariance_from_class_means'] == [1., 0.]
    assert classes['weighted_within_class_population_covariance'] == [[0., 0.], [0., .25]]
    assert classes['between_class_population_covariance'] == [[4., 0.], [0., 0.]]


@pytest.mark.parametrize('fault', ['saved_logits', 'saved_dtype', 'lineage_binding', 'state_phase',
    'unknown_recoded', 'axis', 'matrix_nonfinite'])
def test_h4_dependency_rejects_contract_axis_mask_or_saved_logit_drift(fault):
    x, state, args = _h4_frozen_contribution_case()
    if fault == 'saved_logits': args['saved_component_logits_f32'][0, 0] += 1.
    elif fault == 'saved_dtype': args['saved_component_logits_f32'] = args['saved_component_logits_f32'].astype(np.float64)
    elif fault == 'lineage_binding': args['lineage_contract_sha256'] = '0' * 64
    elif fault == 'state_phase': state['phase'] = 'INITIAL'
    elif fault == 'unknown_recoded': args['preference_class_i64'][-1] = 0
    elif fault == 'axis': args['issue_ns_i64'][1] = args['issue_ns_i64'][0]
    else: x[0, 0] = np.nan
    with pytest.raises(RuntimeError, match='H4_|MATRIX'):
        reference.frozen_h4_linear_dependency_report(x, state, **args)


def test_h4_dependency_empty_single_class_and_unresolved_variance_are_undefined_without_epsilon():
    empty = reference._h4_dependency_statistics(np.empty((0, 2), np.float64))
    assert reference._h4_dependency_summary(empty, width=2) == {'count': 0, 'defined': False}
    values = np.array([[1., 2.], [2., 4.]], np.float64)
    outcomes = np.zeros(2, np.float64)
    cohort, _ = reference._h4_dependency_cohort(values, outcomes, np.ones(2, bool), np.ones(2, bool))
    assert not cohort['known_class_mixture']['both_classes_observed']
    assert cohort['known_class_mixture']['known_group_target_covariance'] == [0., 0.]
    statistics = reference._h4_dependency_statistics(values)
    statistics['covariance_roundoff_bound'][0, 0] = statistics['population_covariance'][0, 0]
    summary = reference._h4_dependency_summary(statistics, width=2)
    assert summary['roundoff_unresolved_variance_group_indices'] == [0]
    assert summary['population_correlation'][0] == [None, None]


def test_h4_dependency_rejects_nonfinite_and_identity_outside_derived_bounds():
    with pytest.raises(RuntimeError, match='H4_DEPENDENCY_'):
        reference._h4_dependency_statistics(np.array([[1e200], [-1e200]], np.float64))
    values = np.array([[0.], [1.], [2.], [3.]], np.float64)
    outcomes = np.array([0., 0., 1., 1.], np.float64)
    joined = reference._h4_dependency_statistics(np.column_stack((values, outcomes)))
    conditional = [reference._h4_dependency_statistics(values[outcomes == value]) for value in (0, 1)]
    joined['population_covariance'][0, 1] += 1.
    with pytest.raises(RuntimeError, match='H4_DEPENDENCY_CLASS_MIXTURE_IDENTITY'):
        reference._h4_dependency_class_mixture(joined, conditional, [2, 2], width=1)


def test_h4_dependency_report_is_strict_json():
    import json
    x, state, args = _h4_frozen_contribution_case()
    report = reference.frozen_h4_linear_dependency_report(x, state, **args)
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_h4_dependency_pair_sum_rejects_exceeded_bound():
    values = np.array([[0.], [1.], [2.]], np.float64)
    summary = reference._h4_dependency_summary(reference._h4_dependency_statistics(values), width=1)
    with pytest.raises(RuntimeError, match='H4_DEPENDENCY_PAIR_SUM_VARIANCE_IDENTITY'):
        reference._h4_dependency_pair_sum_identity(summary, np.array([0., 1., 4.], np.float64), np.zeros(3))


def test_h4_dependency_all_unknown_targets_do_not_become_known_zero_covariances():
    x, state, args = _h4_frozen_contribution_case()
    args['preference_class_i64'][:] = -1
    args['preference_mask_bool'][:] = False
    report = reference.frozen_h4_linear_dependency_report(x, state, **args)
    for component in report['components']:
        assert component['pooled_known_target_month_mixture'] == {'count': 0, 'defined': False}
        assert component['known_logit_target_covariance_identity'] == {'count': 0, 'defined': False}
        for cohort in [component['pooled'], *component['per_UTC_month'].values()]:
            assert cohort['known_component_rows'] == 0
            assert not cohort['component_known_issues']['defined']
            assert cohort['known_class_mixture']['class_counts_binary_0_1'] == [0, 0]
            assert not cohort['known_class_mixture']['defined']
            assert 'known_group_target_covariance' not in cohort['known_class_mixture']


@pytest.mark.parametrize('rows,offset', [(3, 0.), (7, 2.**30), (13, -(2.**40))])
def test_h4_dependency_f64_bounds_cover_exact_rational_nontrivial_binary_mixtures(rows, offset):
    index = np.arange(rows, dtype=np.float64)
    values = np.column_stack((offset + index / 8, -offset + ((index * 3) % 7) / 4,
                              ((index * 5) % 11) / 16)).astype(np.float64)
    outcomes = ((index % 3) == 0).astype(np.float64)
    known = np.ones(rows, bool)
    report, joined = reference._h4_dependency_cohort(values, outcomes, known, known)
    exact = _independent_population_covariance(np.column_stack((values, outcomes)))
    measured = joined['population_covariance']
    assert np.all(np.abs(measured - exact) <= joined['covariance_roundoff_bound'])
    mixture = report['known_class_mixture']
    assert mixture['identities_within_roundoff_bound']
    assert np.all(np.abs(np.array(mixture['target_covariance_from_class_means']) - exact[:-1, -1])
        <= np.array(mixture['target_covariance_identity_roundoff_bound']))


def test_h4_dependency_fixed49_dense_group_matrix_keeps_every_pair_and_true_scope():
    row = np.arange(17, dtype=np.float64)[:, None]
    column = np.arange(1, 50, dtype=np.float64)[None, :]
    values = np.ascontiguousarray(((row * (column * 2 + 1) + row * row) % 101 - 50) / 8)
    outcomes = (np.arange(17) % 3 == 0).astype(np.float64)
    known = np.arange(17) % 5 != 0
    cohort, joined = reference._h4_dependency_cohort(values, outcomes, known, np.ones(17, bool))
    for scope in ('all_issues', 'component_known_issues'):
        matrix = np.asarray(cohort[scope]['population_covariance'])
        assert matrix.shape == (49, 49)
        assert np.asarray(cohort[scope]['covariance_roundoff_bound']).shape == matrix.shape
        assert np.asarray(cohort[scope]['population_correlation'], object).shape == matrix.shape
    exact = _independent_population_covariance(np.column_stack((values[known], outcomes[known])))
    assert np.all(np.abs(joined['population_covariance'] - exact) <= joined['covariance_roundoff_bound'])
    assert cohort['known_component_rows'] == int(known.sum())
    assert cohort['known_class_mixture']['identities_within_roundoff_bound']


# BEGIN GX1 H4 HORIZON REGULARIZATION METADATA TESTS 20261205

def test_h4_horizon_config_changes_only_fixed_C_from_budget002_and_returns_copies():
    from gx1.contracts import market_state_native_m5_targets_v1 as native
    old = reference.h4_linear_solver_config(reference.H4_LINEAR_DESIGN_002)
    new = reference.h4_linear_solver_config(reference.H4_HORIZON_REGULARIZATION_DESIGN)
    assert reference.h4_horizon_regularization_ratio() == native.contract()['tf_duration_ns']['H4'] // native.TICK_NS == 48
    assert new['C'] == old['C'] * native.TICK_NS / native.contract()['tf_duration_ns']['H4']
    assert {k for k in old if old[k] != new[k]} == {'C'}
    assert new['max_iter'] == 2000
    new['C'] = 2.
    assert reference.h4_linear_solver_config(reference.H4_HORIZON_REGULARIZATION_DESIGN)['C'] == 1. / 48
    assert reference.h4_linear_solver_config(reference.H4_LINEAR_DESIGN)['C'] == 1.
    assert reference.h4_linear_solver_config(reference.H4_LINEAR_DESIGN_002) == old
    assert reference.fixed_direction_probability_config()['max_iter'] == 500


@pytest.mark.parametrize('fault', ['zero_tick', 'bool_tick', 'M5_mismatch', 'nondivisible_H4', 'missing_H4'])
def test_h4_horizon_ratio_rejects_invalid_native_clock_contract(monkeypatch, fault):
    from gx1.contracts import market_state_native_m5_targets_v1 as native
    spec = deepcopy(native.contract())
    if fault == 'zero_tick': monkeypatch.setattr(native, 'TICK_NS', 0)
    elif fault == 'bool_tick': monkeypatch.setattr(native, 'TICK_NS', True)
    elif fault == 'M5_mismatch': spec['tf_duration_ns']['M5'] += 1
    elif fault == 'nondivisible_H4': spec['tf_duration_ns']['H4'] += 1
    else: spec['tf_duration_ns'].pop('H4')
    monkeypatch.setattr(native, 'contract', lambda: spec)
    with pytest.raises(RuntimeError, match='H4_HORIZON_CLOCK_CONTRACT'):
        reference.h4_horizon_regularization_ratio()


@pytest.mark.parametrize('field', ['path', 'sha256'])
def test_h4_horizon_rejects_unadopted_design_reference(field):
    changed = dict(reference.H4_HORIZON_REGULARIZATION_DESIGN)
    changed[field] = '/unadopted.json' if field == 'path' else 'f' * 64
    with pytest.raises(RuntimeError, match='H4_LINEAR_SOLVER_DESIGN'):
        reference.h4_linear_solver_config(changed)
    with pytest.raises(RuntimeError, match='H4_LINEAR_CONTRACT_BINDINGS'):
        _h4_contract(design_ref=changed)


def test_h4_horizon_new_contract_requires_own_INITIAL_and_rejects_old_state():
    old = _h4_contract(design_ref=reference.H4_LINEAR_DESIGN_002)
    new = _h4_contract(design_ref=reference.H4_HORIZON_REGULARIZATION_DESIGN)
    assert {k for k in old if old[k] != new[k]} == {'contract_sha256', 'solver_config', 'design_ref'}
    first = reference.h4_linear_zero_state(old); second = reference.h4_linear_zero_state(new)
    for key in ('coef_f64', 'intercept_f64', 'n_iter_i64'):
        np.testing.assert_array_equal(first[key], second[key])
        assert first[key] is not second[key]
    x, _, _ = _h4_case()
    result = reference.predict_h4_linear_reference(x, second, contract=new)
    np.testing.assert_array_equal(result['h4_preference_component_logits'], np.zeros((len(x), 2), np.float32))
    with pytest.raises(RuntimeError, match='H4_LINEAR_STATE_IDENTITY'):
        reference.require_h4_linear_state(first, contract=new)


def test_h4_horizon_synthetic_F64_state_roundtrip_keeps_F32_predictions_without_solver(tmp_path, monkeypatch):
    import json
    x, y, mask = _h4_case(); spec = _h4_contract(design_ref=reference.H4_HORIZON_REGULARIZATION_DESIGN)
    state = reference.h4_linear_zero_state(spec)
    state.update(phase='FIT', FIT_support=reference._h4_linear_support(y, mask),
        coef_f64=np.array([[.25, -.125], [-.5, .375]], np.float64),
        intercept_f64=np.array([.125, -.25], np.float64), n_iter_i64=np.array([1, 2], np.int64))
    def forbidden(*args, **kwargs):
        pytest.fail('metadata/state proof reached a classifier fit or construction')
    monkeypatch.setattr(reference, '_classifier_type', forbidden)
    before = reference.predict_h4_linear_reference(x, state, contract=spec)
    expected = np.column_stack([(x @ state['coef_f64'][j].reshape(-1, 1) + state['intercept_f64'][j]).reshape(-1)
        for j in range(2)]).astype(np.float32)
    np.testing.assert_array_equal(before['h4_preference_component_logits'], expected)
    keys = ('coef_f64', 'intercept_f64', 'n_iter_i64')
    path = tmp_path / 'synthetic_state.npz'; np.savez(path, **{k: state[k] for k in keys})
    restored = json.loads(json.dumps({k: v for k, v in state.items() if k not in keys}, allow_nan=False))
    with np.load(path, allow_pickle=False) as archive:
        restored.update({k: archive[k] for k in keys})
    after = reference.predict_h4_linear_reference(x, restored, contract=spec)
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_h4_horizon_classifier_validator_accepts_exact_metadata_and_keeps_iteration_guard():
    config = reference.h4_linear_solver_config(reference.H4_HORIZON_REGULARIZATION_DESIGN)
    model = _fake_fitted_classifier(config)
    assert reference._require_classifier(model, width=2, config=config) == 1500
    with pytest.raises(RuntimeError, match='CLASSIFIER_CONFIG'):
        reference._require_classifier(model, width=2)
    model.n_iter_[0] = 2001
    with pytest.raises(RuntimeError, match='ITERATIONS'):
        reference._require_classifier(model, width=2, config=config)


@pytest.mark.parametrize('fault', ['C', 'typed_C', 'max_iter', 'extra'])
def test_h4_horizon_classifier_validator_rejects_noncanonical_config(fault):
    config = reference.h4_linear_solver_config(reference.H4_HORIZON_REGULARIZATION_DESIGN)
    model = _fake_fitted_classifier(config); changed = dict(config)
    if fault == 'C': changed['C'] = .5
    elif fault == 'typed_C': changed['C'] = np.float64(changed['C'])
    elif fault == 'max_iter': changed['max_iter'] = 1000
    else: changed['unexpected'] = True
    with pytest.raises(RuntimeError, match='CLASSIFIER_EXPLICIT_CONFIG'):
        reference._require_classifier(model, width=2, config=changed)


def test_h4_horizon_source_projection_reconstructs_entire_prior_file_and_numeric_bodies():
    import ast
    import hashlib
    from pathlib import Path
    source = reference.h4_support_source_projection(
        reference.h4_full_prefix_source_projection(Path(reference.__file__).read_text()))
    prior = reference.h4_horizon_source_projection(source)
    assert hashlib.sha256(prior.encode()).hexdigest() == '0bbe49b87ff8a04e8cc65535ebe598c574ac121c77054aedfd2b806d50f410cd'
    assert reference.h4_horizon_source_projection(prior) == prior
    names = {'fit_h4_linear_reference', 'predict_h4_linear_reference', '_h4_linear_decision',
        'h4_linear_zero_state', 'require_h4_linear_state'}
    def bodies(raw):
        return {node.name: ast.get_source_segment(raw, node) for node in ast.parse(raw).body
            if isinstance(node, ast.FunctionDef) and node.name in names}
    assert set(bodies(source)) == names and bodies(source) == bodies(prior)


@pytest.mark.parametrize('fault', ['metadata', 'numeric', 'missing_marker', 'duplicate_marker'])
def test_h4_horizon_source_projection_rejects_unlisted_edits(fault):
    from pathlib import Path
    source = reference.h4_support_source_projection(
        reference.h4_full_prefix_source_projection(Path(reference.__file__).read_text()))
    if fault == 'metadata':
        source = source.replace("        config['C'] /= h4_horizon_regularization_ratio()", "        config['C'] /= 2", 1)
    elif fault == 'numeric':
        source = source.replace('def predict_h4_linear_reference(', 'def altered_predict_h4_linear_reference(', 1)
    elif fault == 'missing_marker':
        source = source.replace('# END GX1 H4 HORIZON REGULARIZATION METADATA 20261205\n', '', 1)
    else:
        source += '\n\n# BEGIN GX1 H4 HORIZON REGULARIZATION METADATA 20261205\n'
    with pytest.raises(RuntimeError, match='H4_HORIZON_SOURCE_'):
        reference.h4_horizon_source_projection(source)

# END GX1 H4 HORIZON REGULARIZATION METADATA TESTS 20261205


def _h4_support_signal_case():
    x, state, args = _h4_frozen_contribution_case()
    args['preference_available_ns_i64'] = np.where(args['preference_mask_bool'],
        args['issue_ns_i64'] + 240 * 60 * 10**9, -1).astype(np.int64)
    return x, state, args


def test_h4_support_signal_all_columns_true_masks_means_covariances_and_no_fit(monkeypatch):
    x, state, args = _h4_support_signal_case()
    before = x.copy(), deepcopy(state), deepcopy(args)
    monkeypatch.setattr(LogisticRegression, 'fit', lambda *a, **k: pytest.fail('signal diagnostic fitted'))
    report = reference.frozen_h4_linear_support_signal_report(x, state, **args)
    assert report['canonical_saved_F32_logits_bitexact']
    assert report['column_count'] == x.shape[1] and report['column_axis'] == args['lineage']['columns']
    assert not report['fit_or_model_selection_performed'] and not report['effective_sample_size_estimated']
    for component, output in enumerate(report['components']):
        assert output['reconstruction']['within_bound']
        known = args['preference_mask_bool'].copy()
        if component: known &= args['preference_class_i64'] < 2
        labels = (args['preference_class_i64'] < 2 if not component else args['preference_class_i64'] == 0).astype(np.float64)
        for month, cohort in [('pooled', output['pooled']), *output['per_UTC_month'].items()]:
            selected = np.ones(len(x), bool) if month == 'pooled' else args['issue_ns_i64'].astype('datetime64[ns]').astype('datetime64[M]') == np.datetime64(month)
            take = selected & known; y = labels[take]; v = cohort['column_vectors_in_axis_order']
            assert cohort['known_component_rows'] == int(take.sum())
            assert cohort['binary_class_counts_0_1'] == [int(np.count_nonzero(y == value)) for value in (0, 1)]
            for column in range(x.shape[1]):
                if not take.any():
                    assert all(values[column] is None for values in v.values())
                    continue
                values = x[take, column]
                exact = _independent_population_covariance(np.column_stack((values, y)))
                assert abs(v['input_target_covariance'][column] - exact[0, 1]) <= v['input_target_covariance_roundoff_bound'][column]
                assert abs(v['known_input_population_variance'][column] - exact[0, 0]) <= v['input_variance_roundoff_bound'][column]
                for value in (0, 1):
                    if np.any(y == value):
                        assert abs(v['mean'+str(value)][column] - values[y == value].mean()) <= v['mean'+str(value)+'_roundoff_bound'][column]
                    else:
                        assert v['mean'+str(value)][column] is None
                expected = state['coef_f64'][component, column] * exact[0, 1]
                assert abs(v['weighted_input_target_covariance'][column] - expected) <= v['weighted_input_target_covariance_roundoff_bound'][column]
            if take.any():
                assert cohort['canonical_logit_target_covariance_identity']['within_roundoff_bound']
                assert all(g['target_covariance_identity']['within_roundoff_bound'] for g in cohort['groups_in_canonical_order'])
    np.testing.assert_array_equal(x, before[0])
    for key in reference._H4_LINEAR_ARRAYS: np.testing.assert_array_equal(state[key], before[1][key])
    for key in ('preference_class_i64', 'preference_mask_bool', 'issue_ns_i64',
                'saved_component_logits_f32', 'preference_available_ns_i64'):
        np.testing.assert_array_equal(args[key], before[2][key])


def test_h4_support_signal_zero_weights_constants_and_compensating_groups_preserve_raw_signal():
    x, state, args = _h4_support_signal_case()
    x[:, 2] = x[:, 0]
    state['coef_f64'][:] = [[1., 0., -1., 0.], [0., 1., 0., -1.]]
    args['saved_component_logits_f32'] = reference.predict_h4_linear_reference(x, state, contract=args['contract'])['h4_preference_component_logits']
    report = reference.frozen_h4_linear_support_signal_report(x, state, **args)
    event, side = report['components']
    v = event['pooled']['column_vectors_in_axis_order']
    assert v['input_target_covariance'][0] == v['input_target_covariance'][2] != 0
    assert v['weighted_input_target_covariance'][0] == -v['weighted_input_target_covariance'][2]
    assert event['pooled']['canonical_logit_target_covariance_identity']['reference'] == 0
    for component in (event, side):
        vectors = component['pooled']['column_vectors_in_axis_order']
        assert vectors['known_input_population_variance'][1] == 0
        assert vectors['input_target_correlation'][1] is None
        for i in component['exact_zero_weight_column_indices']:
            assert vectors['weighted_input_target_covariance'][i] == 0
            assert vectors['weighted_input_target_covariance_roundoff_bound'][i] == 0
    assert side['pooled']['column_vectors_in_axis_order']['input_target_covariance'][0] != 0
    assert side['pooled']['column_vectors_in_axis_order']['weighted_input_target_covariance'][0] == 0


def test_h4_support_signal_weighted_delta_and_covariance_bridges_cover_every_month():
    x, state, args = _h4_support_signal_case()
    report = reference.frozen_h4_linear_support_signal_report(x, state, **args)
    for component in report['components']:
        for cohort in [component['pooled'], *component['per_UTC_month'].values()]:
            if not all(cohort['binary_class_counts_0_1']):
                assert not cohort['canonical_logit_class_mean_difference_identity']['defined']
                continue
            for identity in [cohort['canonical_logit_class_mean_difference_identity'],
                             *[g['class_mean_difference_identity'] for g in cohort['groups_in_canonical_order']]]:
                assert identity['within_roundoff_bound']
                assert abs(identity['residual']) <= identity['roundoff_bound']


def test_h4_support_signal_keeps_true_unweighted_monthly_association_sign_reversal():
    x, state, args = _h4_support_signal_case()
    # Each reported month's raw known input moves with opposite binary-side ordering.
    y = args['preference_class_i64']; known = args['preference_mask_bool'] & (y < 2)
    x[:3, 0] = (y[:3] == 0).astype(float)
    x[3:6, 0] = -(y[3:6] == 0).astype(float)
    args['saved_component_logits_f32'] = reference.predict_h4_linear_reference(x, state, contract=args['contract'])['h4_preference_component_logits']
    report = reference.frozen_h4_linear_support_signal_report(x, state, **args)
    side = report['components'][1]['per_UTC_month']
    assert side['2021-01']['column_vectors_in_axis_order']['input_target_covariance'][0] > 0
    assert side['2021-02']['column_vectors_in_axis_order']['input_target_covariance'][0] < 0
    assert not side['2021-03']['canonical_logit_target_covariance_identity']['defined']


@pytest.mark.parametrize('fault', ['matrix_dtype', 'label_dtype', 'mask_dtype', 'issue_dtype', 'issue_axis',
    'available_dtype', 'available_axis', 'saved_dtype', 'saved_values'])
def test_h4_support_signal_rejects_dtype_axis_or_saved_parity_drift(fault):
    x, state, args = _h4_support_signal_case()
    if fault == 'matrix_dtype': x = x.astype(np.float32)
    elif fault == 'label_dtype': args['preference_class_i64'] = args['preference_class_i64'].astype(np.int32)
    elif fault == 'mask_dtype': args['preference_mask_bool'] = args['preference_mask_bool'].astype(np.int8)
    elif fault == 'issue_dtype': args['issue_ns_i64'] = args['issue_ns_i64'].astype(np.float64)
    elif fault == 'issue_axis': args['issue_ns_i64'][1] = args['issue_ns_i64'][0]
    elif fault == 'available_dtype': args['preference_available_ns_i64'] = args['preference_available_ns_i64'].astype(np.float64)
    elif fault == 'available_axis': args['preference_available_ns_i64'] = args['preference_available_ns_i64'][:-1]
    elif fault == 'saved_dtype': args['saved_component_logits_f32'] = args['saved_component_logits_f32'].astype(np.float64)
    else: args['saved_component_logits_f32'][0, 0] += 1.
    with pytest.raises((RuntimeError, ValueError), match='H4_|MATRIX'):
        reference.frozen_h4_linear_support_signal_report(x, state, **args)


def test_h4_support_signal_counts_actual_F64_replays_separately_from_one_frozen_prediction(monkeypatch):
    import inspect
    x, state, args = _h4_support_signal_case()
    original = reference._h4_linear_decision; calls = []
    def spy(*values, **kwargs):
        calls.append(inspect.currentframe().f_back.f_code.co_name)
        return original(*values, **kwargs)
    monkeypatch.setattr(reference, '_h4_linear_decision', spy)
    report = reference.frozen_h4_linear_support_signal_report(x, state, **args)
    assert len(calls) == 6
    assert calls.count('<listcomp>') == 2  # one existing frozen prediction, two primitives.
    assert calls.count('frozen_h4_linear_dependency_report') == 2
    assert calls.count('frozen_h4_linear_support_signal_report') == 2
    assert report['canonical_frozen_prediction_calls_per_population'] == 1
    assert report['delegated_dependency_additional_F64_component_decision_replays_per_population'] == 2
    assert report['additional_F64_component_decision_replays_for_column_bridge_per_population'] == 2


def test_h4_support_signal_additive_bridge_rejects_exceeded_derived_bound():
    with pytest.raises(RuntimeError, match='H4_SUPPORT_ADDITIVE_IDENTITY'):
        reference._h4_support_sum_identity(1., 0., [0.], [0.], propagation_bound=0.)


# Append to the existing pure-owner test module after integration.
# These tests import only pure source/contract metadata; no real payload or model.
import itertools
import numpy as np
import pytest
from gx1.contracts import entry_direction_probability_reference_v1 as nominal_owner


def _nominal_test_packet(times, labels):
    from gx1.contracts import market_state_native_m5_targets_v1 as target_owner
    spec = target_owner.issue_path_contract()
    horizon = int(spec['horizon_minutes'][spec['timeframes'].index('H4')]) * 60_000_000_000
    issue = np.asarray(times, np.int64)
    labels = np.asarray(labels, np.int64)
    known = labels != -1
    return dict(issue_ns_i64=issue, preference_class_i64=labels,
        preference_mask_bool=known, preference_available_ns_i64=np.where(known, issue + horizon, -1))


@pytest.mark.parametrize('starts,pairs,touches,degree,packing,union', [
    ([0, 5, 10], 3, 0, {'2': 3}, 1, 250),
    ([0, 240, 480], 0, 2, {'0': 3}, 3, 720),
    ([0, 5, 240], 2, 1, {'1': 2, '2': 1}, 2, 480),
    ([], 0, 0, {}, 0, 0),
])
def test_h4_nominal_geometry_positive_overlap_touch_and_maxpacking(starts, pairs, touches, degree, packing, union):
    minute = 60_000_000_000
    v = nominal_owner._h4_nominal_interval_geometry(np.asarray(starts, np.int64) * minute, 240 * minute)
    assert v['positive_overlap_pairs'] == pairs
    assert v['endpoint_touch_pairs'] == touches
    assert v['degree_histogram'] == degree
    assert v['greedy_maximum_nonoverlap_count'] == packing
    assert v['nominal_union_ns'] == union * minute
    assert sum(int(k) * n for k, n in v['degree_histogram'].items()) == 2 * pairs
    assert sum(int(k) * n for k, n in v['covered_clock_concurrency_duration_ns'].items()) == len(starts) * 240 * minute


def test_h4_nominal_maxpacking_matches_exhaustive_small_subsets():
    # Irregular support: greedy cardinality, not a chosen fixed phase.
    starts = np.asarray([0, 1, 3, 6, 7, 10], np.int64)
    horizon = 4
    legal = [subset for size in range(len(starts) + 1)
        for subset in itertools.combinations(starts.tolist(), size)
        if all(b >= a + horizon for a, b in zip(subset, subset[1:]))]
    v = nominal_owner._h4_nominal_interval_geometry(starts, horizon)
    assert v['greedy_maximum_nonoverlap_count'] == max(map(len, legal))
    expected_pairs = sum(0 < b - a < horizon for a, b in itertools.combinations(starts.tolist(), 2))
    expected_exposure = sum(max(0, horizon - (b - a)) for a, b in itertools.combinations(starts.tolist(), 2))
    assert v['positive_overlap_pairs'] == expected_pairs
    assert v['pairwise_nominal_overlap_exposure_ns'] == expected_exposure


def test_h4_nominal_nanosecond_totals_use_exact_python_int_beyond_int64():
    issue = np.asarray([0, 10**18, 2 * 10**18], np.int64)
    result = nominal_owner._h4_nominal_interval_geometry(issue, 6 * 10**18)
    assert result['nominal_union_ns'] == 8 * 10**18
    assert result['nominal_window_exposure_ns'] == 18 * 10**18
    assert result['pairwise_nominal_overlap_exposure_ns'] == 14 * 10**18
    assert type(result['pairwise_nominal_overlap_exposure_ns']) is int


def test_h4_nominal_month_crossing_windows_unclipped_and_local_counts_not_additive():
    issue = np.asarray(['2021-01-31T23:55', '2021-02-01T00:00'], dtype='datetime64[ns]').astype(np.int64)
    result = nominal_owner.h4_nominal_support_report(**_nominal_test_packet(issue, [0, 0]))
    pooled = result['pooled']['geometry']['all_issues']
    months = result['per_UTC_month']
    assert pooled['positive_overlap_pairs'] == 1
    assert pooled['greedy_maximum_nonoverlap_count'] == 1
    assert pooled['nominal_union_ns'] == 245 * 60_000_000_000
    assert sum(m['geometry']['all_issues']['positive_overlap_pairs'] for m in months.values()) == 0
    assert sum(m['geometry']['all_issues']['greedy_maximum_nonoverlap_count'] for m in months.values()) == 2
    assert result['cross_month_pairs']['all_issues']['positive_overlap_pairs'] == 1
    assert months['2021-01']['binary_outcome_runs']['side']['right_continuation_outside_cohort'] == 1
    assert months['2021-02']['binary_outcome_runs']['side']['left_continuation_outside_cohort'] == 1


def test_h4_nominal_binary_runs_preserve_event_vs_side_unknown_UNRES_and_clock_gap():
    tick = 300_000_000_000
    origin = int(np.datetime64('2021-01-01', 'ns').astype(np.int64))
    issue = origin + np.asarray([0, 1, 2, 3, 4, 6], np.int64) * tick
    result = nominal_owner.h4_nominal_support_report(**_nominal_test_packet(issue, [0, 1, 2, -1, 0, 0]))
    event, side = (result['pooled']['binary_outcome_runs'][k] for k in ('event', 'side'))
    assert event['by_binary_class']['1']['length_rows_histogram'] == {'2': 1, '1': 2}
    assert event['by_binary_class']['0']['length_rows_histogram'] == {'1': 1}
    assert side['by_binary_class']['1']['length_rows_histogram'] == {'1': 3}
    assert side['by_binary_class']['0']['length_rows_histogram'] == {'1': 1}
    assert side['adjacent_boundary_flags_nonexclusive']['before']['original_UNKNOWN'] == 1
    assert side['adjacent_boundary_flags_nonexclusive']['after']['known_UNRES_excluded_from_side'] == 1
    assert side['adjacent_boundary_flags_nonexclusive']['before']['clock_gap'] == 1
    assert result['pooled']['original_UNKNOWN_rows'] == 1


@pytest.mark.parametrize('labels', [[-1, -1, -1], [2, 2, 2], [0, 0, 0]])
def test_h4_nominal_empty_side_all_UNKNOWN_and_constant_components_remain_honest(labels):
    origin = int(np.datetime64('2021-01-01', 'ns').astype(np.int64))
    issue = origin + np.arange(3, dtype=np.int64) * 300_000_000_000
    result = nominal_owner.h4_nominal_support_report(**_nominal_test_packet(issue, labels))
    for key in ['statistical_independence_claimed', 'effective_sample_size_estimated',
            'physical_source_bar_overlap_measured', 'actual_price_path_sharing_measured',
            'market_event_identity_measured', 'existing_phase_and_leave_week_scores_recomputed']:
        assert result[key] is False
    side = result['pooled']['binary_outcome_runs']['side']
    if labels[0] in (-1, 2):
        assert side['known_component_rows'] == side['run_fragments'] == 0
        assert result['pooled']['geometry']['side_known']['defined'] is False
    else:
        assert side['run_fragments'] == 1
        assert side['by_binary_class']['1']['maximum_length_rows'] == 3


@pytest.mark.parametrize('fault', ['unknown_zero', 'known_early', 'not_grid', 'overflow'])
def test_h4_nominal_rejects_unknown_zero_early_availability_invalid_clock_or_overflow(fault):
    origin = int(np.datetime64('2021-01-01', 'ns').astype(np.int64))
    packet = _nominal_test_packet([origin, origin + 300_000_000_000], [0, -1])
    if fault == 'unknown_zero': packet['preference_available_ns_i64'][1] = 0
    elif fault == 'known_early': packet['preference_available_ns_i64'][0] -= 300_000_000_000
    elif fault == 'not_grid': packet['issue_ns_i64'][0] += 1
    else:
        packet['issue_ns_i64'][-1] = (np.iinfo(np.int64).max // 300_000_000_000) * 300_000_000_000
    with pytest.raises(RuntimeError, match='H4_NOMINAL_'):
        nominal_owner.h4_nominal_support_report(**packet)


def test_h4_support_signal_source_projection_restores_exact_qualified_prior_prefix():
    import hashlib
    from pathlib import Path
    source = reference.h4_full_prefix_source_projection(Path(reference.__file__).read_text())
    prior = reference.h4_support_source_projection(source)
    assert source.startswith(prior)
    assert hashlib.sha256(prior.encode()).hexdigest() == '40e4329dd13fdf32e6a9d8e39178314c1d561012ddb14df0994ef6a395a86f87'
    assert reference.h4_support_source_projection(prior) == prior
    assert hashlib.sha256(reference.h4_horizon_source_projection(prior).encode()).hexdigest() == '0bbe49b87ff8a04e8cc65535ebe598c574ac121c77054aedfd2b806d50f410cd'


@pytest.mark.parametrize('fault', ['type', 'prior_edit', 'missing_marker', 'duplicate_marker', 'trailing_bytes'])
def test_h4_support_signal_source_projection_rejects_unlisted_prefix_or_boundary_drift(fault):
    from pathlib import Path
    source = reference.h4_full_prefix_source_projection(Path(reference.__file__).read_text())
    if fault == 'type': source = source.encode()
    elif fault == 'prior_edit': source = source.replace('def predict_h4_linear_reference(', 'def changed_predict_h4_linear_reference(', 1)
    elif fault == 'missing_marker': source = source.replace('# END GX1 H4 SUPPORT SIGNAL DIAGNOSTICS 20261205\n', '', 1)
    elif fault == 'duplicate_marker': source += '\n\n# BEGIN GX1 H4 SUPPORT SIGNAL DIAGNOSTICS 20261205\n'
    else: source += '# unexpected trailing bytes\n'
    with pytest.raises(RuntimeError, match='H4_SUPPORT_SOURCE_'):
        reference.h4_support_source_projection(source)


def _h4_full_prefix_contract(*, width=2):
    return reference.h4_linear_contract(feature_width=width,
        view_contract_sha256='1' * 64, normalization_contract_sha256='2' * 64,
        input_binding_contract_sha256='3' * 64, task_contract_sha256='4' * 64,
        fit_prior_contract_sha256='5' * 64, design_ref=reference.H4_FULL_PREFIX_LINEAR_DESIGN)


def test_h4_full_prefix_metadata_keeps_exact_existing_horizon_solver_and_fresh_copies():
    old = reference.h4_linear_solver_config(reference.H4_HORIZON_REGULARIZATION_DESIGN)
    current = reference.h4_linear_solver_config(reference.H4_FULL_PREFIX_LINEAR_DESIGN)
    assert current == old and all(type(current[k]) is type(old[k]) for k in old)
    assert current['C'] == 1 / 48 and current['max_iter'] == 2000
    current['C'] = 3.; current['max_iter'] = 1
    assert reference.h4_linear_solver_config(reference.H4_FULL_PREFIX_LINEAR_DESIGN) == old


@pytest.mark.parametrize('field', ['path', 'sha256'])
def test_h4_full_prefix_metadata_rejects_unknown_exact_design(field):
    ref = dict(reference.H4_FULL_PREFIX_LINEAR_DESIGN)
    ref[field] = '/unadopted.json' if field == 'path' else 'f' * 64
    with pytest.raises(RuntimeError, match='H4_LINEAR_SOLVER_DESIGN'):
        reference.h4_linear_solver_config(ref)
    with pytest.raises(RuntimeError, match='H4_LINEAR_CONTRACT_BINDINGS'):
        reference.h4_linear_contract(feature_width=2,
            **{k: 'a' * 64 for k in reference._H4_LINEAR_BINDINGS}, design_ref=ref)


def test_h4_full_prefix_metadata_own_contract_bindings_and_old_states_fail_closed(monkeypatch):
    from copy import deepcopy
    def forbidden(*args, **kwargs): pytest.fail('metadata preparation reached classifier construction or fit')
    monkeypatch.setattr(reference, '_classifier_type', forbidden)
    spec = _h4_full_prefix_contract(); old = _h4_contract(design_ref=reference.H4_HORIZON_REGULARIZATION_DESIGN)
    state = reference.h4_linear_zero_state(spec)
    assert state['phase'] == 'INITIAL' and state['FIT_support']['full_rows'] == 0
    assert spec['design_ref'] == reference.H4_FULL_PREFIX_LINEAR_DESIGN
    assert [spec[k] for k in reference._H4_LINEAR_BINDINGS] == [str(i) * 64 for i in range(1, 6)]
    assert spec['contract_sha256'] != old['contract_sha256']
    with pytest.raises(RuntimeError, match='H4_LINEAR_STATE_IDENTITY'):
        reference.require_h4_linear_state(reference.h4_linear_zero_state(old), contract=spec)
    for binding in reference._H4_LINEAR_BINDINGS:
        changed = reference.h4_linear_contract(feature_width=2,
            **{k: ('f' * 64 if k == binding else spec[k]) for k in reference._H4_LINEAR_BINDINGS},
            design_ref=reference.H4_FULL_PREFIX_LINEAR_DESIGN)
        assert changed['contract_sha256'] != spec['contract_sha256']
        with pytest.raises(RuntimeError, match='H4_LINEAR_STATE_IDENTITY'):
            reference.require_h4_linear_state(state, contract=changed)
    x = np.array([[.25, -.5], [2., -1.]], np.float64)
    expected = reference.predict_h4_linear_reference(x, state, contract=spec)
    np.testing.assert_array_equal(expected['h4_preference_component_logits'], np.zeros((2, 2), np.float32))


def test_h4_full_prefix_metadata_unchanged_classifier_validator_accepts_same_exact_config():
    config = reference.h4_linear_solver_config(reference.H4_FULL_PREFIX_LINEAR_DESIGN)
    model = _fake_fitted_classifier(config, n_iter=1500)
    assert reference._require_classifier(model, width=2, config=config) == 1500
    changed = dict(config); changed['C'] = .5
    with pytest.raises(RuntimeError, match='CLASSIFIER_EXPLICIT_CONFIG'):
        reference._require_classifier(model, width=2, config=changed)


def test_h4_full_prefix_metadata_projection_restores_entire_prior_and_numeric_functions():
    import ast
    import hashlib
    from pathlib import Path
    current = Path(reference.__file__).read_text()
    prior = reference.h4_full_prefix_source_projection(current)
    assert hashlib.sha256(prior.encode()).hexdigest() == 'd0aa198a4569921cde35fde308f125e975cf6fba9eaa486cbb990a40551842e7'
    assert reference.h4_full_prefix_source_projection(prior) == prior
    old = {node.name: ast.get_source_segment(prior, node) for node in ast.parse(prior).body if isinstance(node, ast.FunctionDef)}
    new = {node.name: ast.get_source_segment(current, node) for node in ast.parse(current).body if isinstance(node, ast.FunctionDef)}
    assert {name for name in old if old[name] != new[name]} == {'h4_linear_solver_config', 'h4_linear_contract'}
    assert new['_require_classifier'] == old['_require_classifier']
    supported = reference.h4_support_source_projection(prior)
    assert hashlib.sha256(supported.encode()).hexdigest() == '40e4329dd13fdf32e6a9d8e39178314c1d561012ddb14df0994ef6a395a86f87'
    restored = reference.h4_horizon_source_projection(supported)
    assert hashlib.sha256(restored.encode()).hexdigest() == '0bbe49b87ff8a04e8cc65535ebe598c574ac121c77054aedfd2b806d50f410cd'


@pytest.mark.parametrize('fault', ['type', 'numeric', 'metadata', 'missing_marker', 'duplicate_marker', 'trailing_bytes'])
def test_h4_full_prefix_metadata_projection_rejects_unlisted_source_changes(fault):
    from pathlib import Path
    source = Path(reference.__file__).read_text()
    if fault == 'type': source = source.encode()
    elif fault == 'numeric': source = source.replace('def predict_h4_linear_reference(', 'def altered_predict_h4_linear_reference(', 1)
    elif fault == 'metadata': source = source.replace('H4_FULL_PREFIX_LINEAR_DESIGN):', 'H4_FULL_PREFIX_LINEAR_DESIGN, None):', 1)
    elif fault == 'missing_marker': source = source.replace('# END GX1 H4 FULL PREFIX METADATA 20261205\n', '', 1)
    elif fault == 'duplicate_marker': source += '\n\n# BEGIN GX1 H4 FULL PREFIX METADATA 20261205\n'
    else: source += '# unexpected trailing bytes\n'
    with pytest.raises(RuntimeError, match='H4_FULL_PREFIX_SOURCE_'):
        reference.h4_full_prefix_source_projection(source)
