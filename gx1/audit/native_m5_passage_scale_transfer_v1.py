"""Frozen M5 score ranks against unit M15/H1 TRAIN passages. No fit or I/O."""

import numpy as np
import pandas as pd
import torch

from gx1.audit import native_m5_first_passage_training_v1 as w
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc

a, need = w.a, w.need
SCALES = ("M15", "H1")
LEADS = (*w.LEADS, 24, 48)
PARTS = ("visited", "unvisited")


def _bind(tape, pack, clock, index, logits):
    issue = pack["issue_ns"]
    n = len(issue)
    need(
        tape.cutoff_ns == a.base.FIT_END
        and tape.issue_ns[-1] < a.base.FIT_END
        and n > 0
        and any(
            lo <= issue[0] <= issue[-1] < hi
            for lo, hi, _ in map(a.base.year_bounds, a.TRAIN)
        )
        and int(issue[-1]) + a.base.H * a.base.BAR < a.base.FIT_END
        and clock.dtype == torch.bool
        and clock.device.type == "cpu"
        and clock.shape == (n, a.base.H),
        "TRANSFER_TRAIN_CLOCK",
    )
    at = np.searchsorted(tape.issue_ns, issue)
    before = np.maximum(at - 1, 0)
    need(
        np.all(at < len(tape.issue_ns)) and np.array_equal(tape.issue_ns[at], issue),
        "TRANSFER_JOIN",
    )
    adjacent = (at > 0) & (tape.issue_ns[before] + a.base.BAR == issue)
    last = np.where(adjacent, np.sign(tape.ohlc[at, 3] - tape.ohlc[before, 3]), 2)
    need(np.array_equal(pack["current_sign"], last + 1), "TRANSFER_LAST")
    need(set(index) == set(logits) == set(PARTS), "TRANSFER_PARTS")
    for part in PARTS:
        ids, scores = index[part], logits[part]
        need(
            isinstance(ids, np.ndarray)
            and ids.dtype == np.int64
            and ids.ndim == 1
            and len(ids) > 0
            and 0 <= ids[0] <= ids[-1] < n
            and np.all(np.diff(ids) > 0),
            "TRANSFER_INDEX",
        )
        need(set(scores) == set(w.ARMS), "TRANSFER_ARMS")
        for x in scores.values():
            need(
                isinstance(x, torch.Tensor)
                and x.device.type == "cpu"
                and x.dtype == torch.float32
                and x.shape == (len(ids), a.base.H - 1, a.risk.K)
                and torch.isfinite(x).all(),
                "TRANSFER_LOGITS",
            )
    need(
        not np.intersect1d(index["visited"], index["unvisited"]).size,
        "TRANSFER_OVERLAP",
    )


def _reconcile(tape, pack, clock, control, expected):
    # Reuse the authenticated M5 target. No forecast enters label reconstruction.
    labels = {"control": control}
    support = {}
    for name in ("control", *SCALES):
        if name != "control":
            labels[name] = a.first.competing_passage(
                tape, pack, a.base.FIT_END, delay=1, unit_atr_tf=name
            )
        z = labels[name]
        need(np.array_equal(z["anchor_known"], control["anchor_known"]), "SAME_ANCHOR")
        report = a.scale_summary(pack, z, clock)
        need(report == expected[name], "TRANSFER_SUPPORT_" + name)
        support[name] = dict(
            **a.ledger_report(z),
            unsupported_atr=report["unsupported_atr"],
            row_masks_sha256=report["row_masks_sha256"],
            ordered_targets_sha256=w.digest(
                dict(
                    issue_ns=pack["issue_ns"],
                    source_rows=pack["source_rows"],
                    outcome=z["outcome"],
                    event_lead=z["event_lead"],
                    risk_end_lead=z["risk_end_lead"],
                    atr_asof=z["atr_asof"],
                )
            ),
        )
    return labels, support


def _curves(logits, clock):
    """Keep only the specified endpoints. T is the original lead, starting at 2."""
    columns = [j - 1 for j in LEADS]
    curves = []
    for sl in a.batches(len(clock)):
        law = a.risk.cumulative(logits[sl], clock[sl])
        # E[min(T,j)] = 1 + sum_{k=1}^{j-1} P(T>k), including the +5 anchor.
        wait = 1 + law[:, :, 0].cumsum(1)[:, [j - 2 for j in LEADS]]
        curves.append(torch.cat((law[:, columns], wait[:, :, None]), dim=2).numpy())
    values = np.concatenate(curves)
    mass = values[:, :, :4]
    need(
        np.isfinite(values).all()
        and (mass >= 0).all()
        and np.allclose(mass.sum(2), 1, rtol=0, atol=1e-10),
        "TRANSFER_LAW",
    )
    return values


def _rho(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    ranks = [pd.Series(v).rank().to_numpy() for v in (x, y)]
    return float(np.corrcoef(*ranks)[0, 1])


def _score(z, last, opened, lead, peak, curves):
    code, when = z["outcome"], z["event_lead"]
    event = (code > 0) & (when <= lead)
    known = event | (z["risk_end_lead"] >= lead)
    unique = event & np.isin(code, (1, 2))
    common = unique & (np.abs(last) == 1)
    forecastable = opened[:, 0] & opened[:, 1:lead].any(1)
    complete = np.isfinite(peak)
    need(
        forecastable[known].all()
        and known[complete].all()
        and np.array_equal(peak[complete] >= 1.0, event[complete]),
        "TRANSFER_UNIT_EXCURSION",
    )
    up = code == 1
    truth = np.where(up, 1, -1)
    scores = {}
    for arm, curve in curves.items():
        remaining, pos, neg, _, wait = curve.T
        side_mass = pos + neg
        need((side_mass[forecastable] > 0).all(), "TRANSFER_SIDE_MASS")
        q = np.divide(pos, side_mass, out=np.zeros_like(pos), where=forecastable)
        sign = np.sign(pos - neg)
        # -S has the same order as 1-S without rounding late hit scores to one.
        speed = -remaining
        scores[arm] = dict(
            forecast_up=int((forecastable & (sign > 0)).sum()),
            forecast_down=int((forecastable & (sign < 0)).sum()),
            forecast_ties=int((forecastable & (sign == 0)).sum()),
            common_correct=int((common & (sign == truth)).sum()),
            common_up=int((common & (sign > 0)).sum()),
            common_ties=int((common & (sign == 0)).sum()),
            unique_side_auc=exact_auc(q[unique], up[unique]),
            common_side_auc=exact_auc(q[common], up[common]),
            hit_auc=exact_auc(speed[known], event[known]),
            peak_atr_spearman=_rho(speed[complete], peak[complete]),
            hit_time_spearman=_rho(wait[event], when[event]),
        )
    return dict(
        rows=len(code),
        forecastable=int(forecastable.sum()),
        unknown=int((~known).sum()),
        no_hit=int((known & ~event).sum()),
        same_bar=int((event & (code == 3)).sum()),
        up=int((unique & up).sum()),
        down=int((unique & ~up).sum()),
        common=int(common.sum()),
        always_up=int((common & up).sum()),
        always_down=int((common & ~up).sum()),
        last=int((common & (last == truth)).sum()),
        peak_rows=int(complete.sum()),
        timed_hits=int(event.sum()),
        scores=scores,
    )


@torch.no_grad()
def transfer(tape, pack, clock, control, expected, index, logits):
    """Reconcile the whole TRAIN year before scoring disjoint preselected rows.

    The issue-time model still predicts 0.5 M5 ATR. Side rank conditions on a
    unique hit, hit rank includes same-bar events, and peak needs a gap-free
    path. Timing compares restricted mean lead against observed hit leads.
    Unvisited TRAIN rows share the TRAIN prior and normalization.
    """
    _bind(tape, pack, clock, index, logits)
    labels, support = _reconcile(tape, pack, clock, control, expected)
    out = dict(support=support)
    for part in PARTS:
        ids = index[part]
        opened = clock[ids]
        curves = {arm: _curves(logits[part][arm], opened) for arm in w.ARMS}
        last = pack["current_sign"][ids] - 1
        out[part] = {}
        for tf in SCALES:
            z = {k: v[ids] for k, v in labels[tf].items()}
            z["issue_ns"] = pack["issue_ns"][ids]
            out[part][tf] = {
                str(lead * 5): _score(
                    z,
                    last,
                    opened.numpy(),
                    lead,
                    w.peak_move(tape, z, lead),
                    {arm: v[:, j] for arm, v in curves.items()},
                )
                for j, lead in enumerate(LEADS)
            }
    return out
