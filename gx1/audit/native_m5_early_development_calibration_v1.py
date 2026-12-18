"""One maturity-purged chronological calibration of the M15 residual."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from gx1.audit import native_m5_early_development_model_v1 as model


START = int(np.datetime64("2019-10-01", "ns").astype(np.int64))
M15 = model.TIMEFRAMES.index("M15")
METHOD = "M15_2019_Q4_RESIDUAL_SHRINKAGE_TOWARD_PERSISTENCE"


def scale_factor(base, candidate, up):
    residual = candidate - base
    model._need(len(up) > 0 and up.any() and (~up).any() and np.isfinite(residual).all(),
                "CALIBRATION_BOTH_KNOWN_SIDES")

    def gradient(scale):
        return float(np.mean((expit(base + scale * residual) - up) * residual))

    lower, upper = gradient(0.), gradient(1.)
    scale = 0. if lower >= 0 else 1. if upper <= 0 else float(brentq(gradient, 0., 1.))
    gradient_at_scale = gradient(scale)
    model._need((scale == 0. and gradient_at_scale >= 0.)
                or (scale == 1. and gradient_at_scale <= 0.)
                or abs(gradient_at_scale) < 1e-10, "CALIBRATION_CONVEX_OPTIMUM")

    def nll(a):
        z = base + a * residual
        return float(np.mean(np.logaddexp(0., np.where(up, -z, z))))

    return {"scale": scale, "derivative_at_scale": gradient_at_scale,
            "NLL_before": nll(1.), "NLL_after": nll(scale), "NLL_persistence": nll(0.)}


def fit(values, labels, full_fit):
    issue, source = (labels[key] for key in model.LABEL_KEYS[:2])
    model._need(full_fit["fit_axis"] == model._axis_report(issue, source)
                and full_fit["frozen_sha256"] == model._seal({k: v for k, v in full_fit.items() if k != "frozen_sha256"}),
                "MATCHED_ORIGINAL_2019_FROZEN_FIT")
    prefix = issue + model.MATURITY_NS < START
    calibration = (issue >= START) & (issue + model.MATURITY_NS < model.FIT_CUTOFF_NS)
    prefix_fit = model.fit(values[prefix], {key: value[prefix] for key, value in labels.items()})
    model._need(prefix_fit["fit_axis"]["last_target_maturity_ns"] < START, "PURGED_FIRST_3_QUARTERS")
    _, _, states, masks = model._inputs(values[calibration], {key: value[calibration] for key, value in labels.items()})
    observed = masks[M15][2]
    up = masks[M15][3][observed]
    task = prefix_fit["tasks"]["side"]
    _, persistence = model._offsets(task["reference"], states)
    design = model._scaled(values[calibration], prefix_fit["scaler"])
    candidate = model.residual.predict_residual(design, persistence, np.array(task["coefficients"], dtype=np.float64))
    calibrated = scale_factor(persistence[observed, M15], candidate[observed, M15], up)
    document = {"method": METHOD, "base_frozen_sha256": full_fit["frozen_sha256"],
                "prefix_frozen_sha256": prefix_fit["frozen_sha256"], "prefix_fit_axis": prefix_fit["fit_axis"],
                "calibration_axis": model._axis_report(issue[calibration], source[calibration]),
                "purged_boundary_rows": int((~prefix & ~calibration).sum()),
                "calibration_known_M15": int(observed.sum()), "calibration_UP": int(up.sum()), **calibrated,
                "test_data_used": False}
    return {**document, "calibration_sha256": model._seal(document)}


def verify(calibration, frozen):
    model._need(calibration["method"] == METHOD and calibration["base_frozen_sha256"] == frozen["frozen_sha256"]
                and calibration["calibration_sha256"] == model._seal({k: v for k, v in calibration.items()
                                                                      if k != "calibration_sha256"})
                and 0. <= calibration["scale"] <= 1.
                and calibration["prefix_fit_axis"]["last_target_maturity_ns"] < START
                and calibration["calibration_axis"]["last_target_maturity_ns"] < model.FIT_CUTOFF_NS
                and calibration["test_data_used"] is False, "FROZEN_2019_CALIBRATION")
