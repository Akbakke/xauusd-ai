"""LightGBM and CatBoost with small trees and strong brakes, put on the same scale before they are joined."""

from functools import partial
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

CATBOOST = Path("/home/andre2/pylibs/catboost")  # version 1.2.10, kept apart from the project environment and searched last
if CATBOOST.is_dir() and str(CATBOOST) not in sys.path:
    sys.path.append(str(CATBOOST))


def one_thread(model):
    """After every fit CatBoost works out how much each field matters, on all cores, whatever number of threads the model was given. The guarded
    runner allows 64 threads in all, and when none are left CatBoost crashes or waits for ever. The fitted model is the same."""
    model.get_feature_importance = partial(model.get_feature_importance, thread_count=1)
    return model


class Trees:
    """One fitted model of either kind. `score` is log odds, or the expected move when `cfg.target` is MOVE. `shap` is one value per row and field."""

    def __init__(self, kind, cfg):
        self.kind, self.cfg = kind, cfg

    def fit(self, x, y, w, x_tune, y_tune, w_tune):
        if self.kind == "LIGHTGBM":
            import lightgbm

            made, how, loss = (lightgbm.LGBMRegressor, dict(self.cfg.lightgbm, objective="regression"), "l2") if self.cfg.target == "MOVE" else (lightgbm.LGBMClassifier, self.cfg.lightgbm, "binary_logloss")
            self.model = made(**how, random_state=self.cfg.seed, n_jobs=1, deterministic=True, verbose=-1)
            self.model.fit(x, y, sample_weight=w, eval_set=[(x_tune, y_tune)], eval_sample_weight=[w_tune], eval_metric=loss,
                           callbacks=[lightgbm.early_stopping(self.cfg.patience, verbose=False)])
            self.rounds = self.model.best_iteration_
        else:
            import catboost

            made, how = (catboost.CatBoostRegressor, dict(self.cfg.catboost, loss_function="RMSE")) if self.cfg.target == "MOVE" else (catboost.CatBoostClassifier, self.cfg.catboost)
            self.model = one_thread(made(**how, random_seed=self.cfg.seed, thread_count=1, verbose=False, allow_writing_files=False))
            learn, tune = catboost.Pool(x, y, weight=w, thread_count=1), catboost.Pool(x_tune, y_tune, weight=w_tune, thread_count=1)
            self.model.fit(learn, eval_set=tune, early_stopping_rounds=self.cfg.patience)
            self.rounds = self.model.tree_count_
        return self

    def score(self, x):
        if self.kind == "LIGHTGBM":
            return self.model.booster_.predict(x, raw_score=True, num_iteration=self.rounds, num_threads=1)
        return self.model.predict(x, prediction_type="RawFormulaVal", thread_count=1)

    def shap(self, x):
        if self.kind == "LIGHTGBM":
            return self.model.booster_.predict(x, pred_contrib=True, num_iteration=self.rounds, num_threads=1)[:, :-1]
        import catboost

        return self.model.get_feature_importance(catboost.Pool(x, thread_count=1), type="ShapValues", thread_count=1)[:, :-1]


class Ranks:
    """Score to its place, 0 to 1, among the scores of the months before the test. Two models with different spread then weigh the same.

    Every score counts with both signs, so a score of zero is exactly one half and up and down stay mirror images.
    """

    def __init__(self, scores):
        self.scores = np.sort(np.r_[scores, -np.asarray(scores, float)])

    def __call__(self, score):
        return (np.searchsorted(self.scores, score, "left") + np.searchsorted(self.scores, score, "right")) / (2 * len(self.scores))


class Slope:
    """One number from score to probability. No constant, so three months of rising prices do not become a belief in up.

    The slope cannot be negative: a model that was wrong gives no opinion, not the opposite one.
    """

    def fit(self, score, y, w):
        w, wide = w / w.sum(), max(float(np.std(score)), 1e-9)
        z = score / wide
        found = minimize_scalar(lambda v: (w * (np.logaddexp(0, v * z) - y * v * z)).sum(), bounds=(0, 20), method="bounded", options=dict(xatol=1e-6))
        self.slope = found.x / wide if found.x > 1e-4 else 0.0
        return self

    def chance_up(self, score):
        return expit(self.slope * score)
