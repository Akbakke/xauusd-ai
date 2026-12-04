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
