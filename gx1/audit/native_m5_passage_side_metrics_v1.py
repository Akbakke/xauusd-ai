"""Frozen TRAIN diagnostics for the shared-time, four-outcome passage model.

Each issue has a +5 reference. Sign counts use only the issue's declared
clock, whereas scores require an observed, unambiguous first side. No model,
fit, policy mutation, IO, or threshold selection occurs here.
"""

import numpy as np
import torch

from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc
from gx1.models import native_m5_first_passage_risk_v1 as risk


MINUTES = (10, 15, 30, 60, 240, 1440)
INDEX = tuple(risk.HORIZONS.index(m) for m in MINUTES)
CHUNK = 256  # memory cap, no change to the unit of scoring


def _need(ok, reason):
    if not ok:
        raise ValueError("PASSAGE_SIDE_" + reason)


def _ratio(n, d):
    return float(n / d) if d else None


def _signs(x):
    return dict(
        rows=len(x),
        up=int((x > 0).sum()),
        down=int((x < 0).sum()),
        ties=int((x == 0).sum()),
    )


def _distribution(x):
    return dict(
        **_signs(x),
        minimum=float(x.min()),
        maximum=float(x.max()),
        mean=float(x.mean()),
        std=float(x.std()),
        quantiles_05_50_95=np.quantile(x, [0.05, 0.50, 0.95]).tolist(),
    )


def _gap(x, base, bias):
    # Infer the hidden term from emitted scores, including affine rounding.
    return dict(
        prior=base,
        bias=bias,
        intercept=base + bias,
        full=_distribution(x),
        hidden_residual=_distribution(x - base - bias),
        without_prior=_signs(x - base),
        without_bias=_signs(x - bias),
    )


def _parts(logits, use, y, end, outcome, clock):
    return components(logits, use, y, end, outcome, clock).numpy()


def components(logits, use, y, end, outcome, clock):
    """Factorize each scored risk cell, conserving the native log score."""
    z = logits[use].double()
    hit = y != 0
    side = (y == 1) | (y == 2)
    total = torch.logsumexp(z, 1)
    crossed = torch.logsumexp(z[:, 1:], 1)
    directed = torch.logsumexp(z[:, 1:3], 1)
    timing = total - torch.where(hit, crossed, z[:, 0])
    ambiguity = (crossed - torch.where(side, directed, z[:, 3]))[hit]
    direction = directed[side] - z[side, y[side]]
    check = risk.prefix_nll(
        logits, end, outcome, clock, nominal_batch_rows=len(end)
    ) * len(end)
    sums = torch.stack([timing.sum(), ambiguity.sum(), direction.sum(), check])
    _need(
        torch.isfinite(sums).all()
        and torch.isclose(sums[:3].sum(), check, rtol=1e-11, atol=1e-9),
        "NLL_CONSERVATION",
    )
    return sums


def _loss(sums, counts, rows):
    timing, ambiguous, side, total = map(float, sums)
    _need(
        np.isclose(timing + ambiguous + side, total, rtol=1e-11, atol=1e-9), "TOTAL_NLL"
    )
    return dict(
        prefix_nll_sum=total,
        prefix_nll_per_issue=total / rows,
        timing_sum=timing,
        timing_per_cell=_ratio(timing, counts[0]),
        ambiguity_sum=ambiguous,
        ambiguity_per_hit=_ratio(ambiguous, counts[1]),
        side_sum=side,
        side_per_directional_hit=_ratio(side, counts[2]),
    )


def readout_gap(logits, side):
    """Use the conditional coordinate before adding timing and ambiguity terms."""
    gap = logits[:, :, 1].double() - logits[:, :, 2].double()
    if side is None:
        _need(logits.dtype == torch.float32, "JOINT_LOGITS")
        return gap
    _need(
        isinstance(side, torch.Tensor)
        and side.dtype == logits.dtype == torch.float64
        and side.device == logits.device
        and side.shape == gap.shape
        and torch.isfinite(side).all(),
        "SIDE_AXIS",
    )
    _need((torch.logsumexp(logits, -1).abs() < 1e-11).all(), "NORMALIZED_MASS")
    # Roundoff bound checks consistency only. Ranking uses exact equality.
    bound = 8 * torch.finfo(logits.dtype).eps * (1 + logits[:, :, 1:3].abs().sum(-1))
    _need(((side - gap).abs() <= bound).all(), "SIDE_BINDING")
    return side


def constant_gap(gap, clock, k):
    """Exact side log odds when every open risk step through k has the same gap.

    Both cumulative masses then share a factor regardless of survival or clock.
    Subtracting their separately rounded logs can invent rank differences.
    NaN marks rows without a constant forecast ratio. No tolerance.
    """
    _need(1 <= k < risk.H, "HORIZON")
    opened = risk._clock(clock)[:, :k]
    gap = gap[:, :k]
    lo = gap.masked_fill(~opened, torch.inf).amin(1)
    hi = gap.masked_fill(~opened, -torch.inf).amax(1)
    return lo.masked_fill(lo != hi, torch.nan).numpy()


def side_log_odds(up, down, constant):
    _need((up > 0).all() and (down > 0).all(), "SIDE_MASS")
    return np.where(np.isnan(constant), np.log(up) - np.log(down), constant)


def _side_values(up, down, constant):
    """Use the same conditional UP odds before and after the outcome is known."""
    log_odds = side_log_odds(up, down, constant)
    probability = np.where(
        np.isnan(constant), up / (up + down), np.exp(-np.logaddexp(0.0, -log_odds))
    )
    signal = np.where(np.isnan(constant), up - down, constant)
    return log_odds, probability, signal


def _side_metrics(up, down, positive, last, constant, *, include_separation=False):
    """Rank conditional UP odds, separating the occurrence probability."""
    log_odds, probability, signal = _side_values(up, down, constant)
    n = len(positive)
    tp = int(((signal > 0) & positive).sum())
    tn = int(((signal < 0) & ~positive).sum())
    real_up = int(positive.sum())
    real_down = n - real_up
    auc = exact_auc(log_odds, positive)
    rho = None
    if real_up and real_down and np.ptp(log_odds) > 0:
        # Midranks for exact ties. The rank of a binary outcome is affine in it.
        _, inverse, counts = np.unique(
            log_odds, return_inverse=True, return_counts=True
        )
        rank = (counts.cumsum() - (counts - 1) / 2)[inverse]
        rho = float(np.corrcoef(rank, positive)[0, 1])
    loss = np.logaddexp(0.0, np.where(positive, -log_odds, log_odds))
    out = dict(
        **_signs(signal),
        actual_up=real_up,
        actual_down=real_down,
        correct_up=tp,
        correct_down=tn,
        accuracy=_ratio(tp + tn, n),
        balanced_accuracy=(tp / real_up + tn / real_down) / 2
        if real_up and real_down
        else None,
        auc=auc,
        rank_spearman=rho,
        log_loss=_ratio(loss.sum(), n),
        brier=_ratio(np.square(probability - positive).sum(), n),
        mean_p_up=_ratio(probability.sum(), n),
        always_up_accuracy=_ratio(real_up, n),
    )
    if include_separation:
        out["separation"] = (
            float(probability[positive].mean() - probability[~positive].mean())
            if real_up and real_down
            else None
        )
    if last is not None:
        _need(len(last) == n and (np.abs(last) == 1).all(), "LAST_AXIS")
        out["last_accuracy"] = _ratio((last == np.where(positive, 1, -1)).sum(), n)
        out["last_auc"] = exact_auc(last, positive)
    return out


def summary(logits, end, outcome, clock, prior, last, bias):
    """Original joint readout only. Keep its shape and dtype contract strict."""
    return _summary(logits, end, outcome, clock, prior, last, bias, side=None)


def conditional_summary(log_mass, end, outcome, clock, prior, last, bias, *, side):
    """Synthetic conditional readout only. No training or checkpoint admission."""
    _need(
        isinstance(side, torch.Tensor) and side.shape == log_mass.shape[:2], "SIDE_AXIS"
    )
    return _summary(log_mass, end, outcome, clock, prior, last, bias, side=side)


@torch.no_grad()
def _summary(logits, end, outcome, clock, prior, last, bias, *, side):
    """Return JSON-ready sums and conditional scores. Null denotes no support.

    All inputs are CPU tensors. 'last' is pack.current_sign minus one.
    The prior and bias are taken directly from this arm's readout.
    """
    _need(
        all(
            isinstance(v, torch.Tensor) and v.device.type == "cpu"
            for v in (logits, end, outcome, clock, prior, last, bias)
        ),
        "CPU",
    )
    conditional = side is not None
    _need(
        logits.ndim == 3
        and len(logits) > 0
        and logits.shape[1:] == (risk.H - 1, 4)
        and prior.shape == (4,)
        and bias.shape == ((6,) if conditional else (8,))
        and prior.dtype == bias.dtype == torch.float32
        and logits.dtype == (torch.float64 if conditional else torch.float32)
        and torch.isfinite(prior).all()
        and torch.isfinite(bias).all(),
        "READOUT",
    )
    n = len(logits)
    _need(
        end.shape == outcome.shape == last.shape == (n,)
        and end.dtype == outcome.dtype == last.dtype == torch.int64
        and ((last >= -1) & (last <= 2)).all()
        and clock.dtype == torch.bool
        and clock.shape == (n, risk.H),
        "AXES",
    )
    counts = np.zeros(4, dtype=np.int64)
    sums = {k: np.zeros(4) for k in ("model", "prior")}
    # Retain only the selected UP and DOWN masses, and two raw margin vectors.
    curves = np.empty((n, len(INDEX), 2), dtype=np.float64)
    valid = np.empty((n, len(INDEX)), dtype=bool)
    constant = np.empty_like(valid, dtype=np.float64)
    gaps = np.empty((n, 2), dtype=np.float64)
    for start in range(0, n, CHUNK):
        sl = slice(start, start + CHUNK)
        z, e, y, c = logits[sl], end[sl], outcome[sl], clock[sl]
        _need(torch.isfinite(z).all(), "NONFINITE_LOGITS")
        gap = readout_gap(z, side[sl] if conditional else None)
        use, labels = risk._observed(e, y, c)
        actual = labels[use]
        counts += torch.bincount(actual, minlength=4).numpy()
        for key, v in (("model", z), ("prior", prior.expand_as(z))):
            sums[key] += _parts(v, use, actual, e, y, c)
        curves[sl] = risk.cumulative(z, c)[:, INDEX, 1:3].numpy()
        for i, k in enumerate(INDEX):
            constant[sl, i] = constant_gap(gap, c, k)
        valid[sl] = torch.stack(
            [c[:, 0] & c[:, 1 : j + 1].any(1) for j in INDEX], 1
        ).numpy()
        gaps[sl] = gap[:, [0, -1]].numpy()
    denominators = [int(counts.sum()), int(counts[1:].sum()), int(counts[1:3].sum())]
    nll = {k: _loss(v, denominators, n) for k, v in sums.items()}
    nll.update(
        cells_by_class=counts.tolist(),
        observed_cells=denominators[0],
        hits=denominators[1],
        directional_hits=denominators[2],
    )
    first, final = gaps.T
    # Age j=287 uses 1/j of the first and (1−1/j) of the late endpoint.
    j = risk.H - 1
    late = (j * final - first) / (j - 1)
    base = float(prior[1]) - float(prior[2])
    _need(abs(base) < np.log(np.finfo(np.float64).max), "PRIOR_LOG_ODDS")
    if conditional:
        early_bias, late_bias = float(bias[2]), float(bias[5])
    else:
        early_bias = float(bias[1]) - float(bias[2])
        late_bias = float(bias[5]) - float(bias[6])
    margins = dict(
        first=_gap(first, base, early_bias),
        inferred_late=_gap(late, base, late_bias),
        both_positive=int(((first > 0) & (late > 0)).sum()),
        both_negative=int(((first < 0) & (late < 0)).sum()),
    )
    by_minute = {}
    observed = outcome.numpy()
    previous = last.numpy()
    for i, (minute, k) in enumerate(zip(MINUTES, INDEX, strict=True)):
        active = valid[:, i]
        up, down = curves[:, i, :].T
        known = ((observed == 1) | (observed == 2)) & (end.numpy() <= k + 1)
        common = known & (np.abs(previous) == 1)
        _need((~known | active).all() and not curves[~active, i].any(), "CLOCK")
        report = dict(
            all_valid=_signs(
                np.where(np.isnan(constant[:, i]), up - down, constant[:, i])[active]
            ),
            ineligible_clock=int((~active).sum()),
        )
        for name, take in (("known_side", known), ("common", common)):
            positive = observed[take] == 1
            prev = previous[take] if name == "common" else None
            report[name] = _side_metrics(
                up[take], down[take], positive, prev, constant[take, i]
            )
            # Constant prior conditional odds are common to all open leads.
            report[name]["prior"] = _side_metrics(
                np.full(len(positive), np.exp(base)),
                np.ones(len(positive)),
                positive,
                None,
                np.full(len(positive), base),
            )
        by_minute[str(minute)] = report
    return dict(rows=n, nll=nll, gaps=margins, by_minute=by_minute)
