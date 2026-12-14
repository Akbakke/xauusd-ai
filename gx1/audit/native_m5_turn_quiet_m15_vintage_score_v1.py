"""Paired M15 first-turn and QUIET scores for crossed frozen fit vintages."""

import numpy as np

from gx1.audit import native_m5_turn_m15_block_score_v1 as block
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


SOURCE = "gx1/audit/native_m5_turn_quiet_m15_vintage_score_v1.py"
SCHEMA = "gx1_native_m5_turn_quiet_m15_vintage_score_v1"
TIMEFRAME = block.TIMEFRAME
TF_INDEX = block.TF_INDEX
HORIZONS = score.HORIZONS
NATIVE_LEAD = score.NATIVE_LEADS[TIMEFRAME]
NATIVE = HORIZONS.index(NATIVE_LEAD)
SCORE_KEYS = score.SCORE_KEYS
VINTAGES = ("2024", "2025")
CUTOFFS = {"2024": 1704067200000000000, "2025": 1735689600000000000}
FIT_ROWS = {"2024": 141_565, "2025": 212_508}
HEADS = {"first_turn": "turn_hazard", "QUIET": "quiet"}
CROSS = {f"ref_{r}_residual_{e}": (r, e) for r in VINTAGES for e in VINTAGES}
REFS = ("prefix_prior_2025", "own_state_2025")
ARMS = (*CROSS, *REFS)
ORIGINAL_ARMS = {"ref_2025_residual_2025": "candidate", **dict(zip(REFS, score.ARMS[:-1]))}


def _need(ok, tag):
    if not ok:
        raise ValueError("TURN_QUIET_M15_VINTAGE_SCORE_" + tag)


def _inputs(labels, cells, eta_by_vintage):
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and len(issue) > 0 and issue[0] > 0 and np.all(issue[1:] > issue[:-1])
          and np.all(issue % score.prior.TICK_NS == 0)
          and issue[-1] <= np.iinfo(np.int64).max - score.LEADS_NS[-1], "EXACT_ISSUE_AXIS")
    first, last = issue[[0, -1]].astype("datetime64[ns]").astype("datetime64[M]")
    upper = int((first + np.timedelta64(1, "M")).astype("datetime64[ns]").astype(np.int64))
    _need(first == last and issue[-1] + score.LEADS_NS[-1] < upper, "SINGLE_MATURE_MONTH")
    for key in SCORE_KEYS:
        score.existing._array(labels, key, score.targets._direction_path_shape(key, len(issue)),
                              score.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
    source = labels["source_rows"]
    _need(source[0] >= 0 and np.all(np.diff(source) > 0)
          and np.array_equal(labels["issue_direction_known"], labels["current_direction_known"]),
          "EXACT_SOURCE_AND_ISSUE_MODE_AXES")

    _need(set(cells) == set(eta_by_vintage) == set(VINTAGES), "EXACT_VINTAGES")
    references = {}
    for year in VINTAGES:
        cell, eta = cells[year], eta_by_vintage[year]
        ref = cell["reference"]
        axis = ref["fit_axis"]
        _need(axis["last_target_maturity_ns"] < axis["fit_cutoff_ns"] == cell["cutoff_ns"] == CUTOFFS[year] <= issue[0]
              and axis["common_mature_issue_rows"] == cell["fit_rows"] == cell["fit"]["prefix"]["rows"] == FIT_ROWS[year],
              "EXACT_FROZEN_PREFIX:" + year)
        _need(set(eta) == set(HEADS.values()), "EXACT_RESIDUAL_HEADS:" + year)
        for head in HEADS.values():
            status = cell["fit"]["fit"]["heads"][head][TIMEFRAME]
            _need(status["supported"] is True and status["converged"] is True, "CONVERGED_M15_HEAD:" + year + ":" + head)
            z = score.existing._array(eta, head, (len(issue),), np.float64)
            _need(np.isfinite(z).all(), "FINITE_RESIDUAL:" + year + ":" + head)
        references[year] = {head: (prefix[TF_INDEX], own[TF_INDEX])
                            for head, (prefix, own) in score._reference_tables(ref).items()}
    return issue, str(first), references


def _probability(logits):
    return np.exp(-np.logaddexp(0.0, -logits))


def _proper(n, terms):
    nll, brier, probability = terms
    return {**score._proper(n, nll, brier),
            "probability_sum": float(probability) if n else None,
            "mean_probability": float(probability / n) if n else None}


def _proper_report(n, y, rows, scores, unknown_mode):
    support = (score._support(rows, n, y) if unknown_mode is None else
               block._support(rows, n, y, unknown_mode))
    return {"support": support, "arms": {arm: _proper(n, totals) for arm, totals in zip(ARMS, scores)}}


def _rank_report(logits, known, positive):
    report = score._rank_report(logits, known, positive)
    n = report["support"]["known_count"]
    for arm, z in logits.items():
        p = float(_probability(z[known]).sum()) if n else None
        report["arms"][arm].update(probability_sum=p, mean_probability=p / n if n else None)
    return report


def _reduce(known, positive, curves, mode, up, *, turn):
    rows, width = known.shape
    counts = np.count_nonzero(known, axis=0)
    positives = np.count_nonzero(known & positive, axis=0)
    native_logits = {arm: np.empty(rows, dtype=np.float64) for arm in ARMS}
    losses = np.zeros((len(ARMS), 3, width), dtype=np.float64)
    for start in range(0, rows, score.prior.CHUNK):
        take = slice(start, min(start + score.prior.CHUNK, rows))
        observed, hit = known[take], positive[take]
        for j, (arm, logits) in enumerate(curves(take)):
            _need(np.isfinite(logits).all(), "FINITE_CURVE:" + arm)
            native_logits[arm][take] = logits[:, NATIVE]
            safe = np.where(observed, logits, 0.0)
            p = _probability(safe)
            nll = np.logaddexp(0.0, np.where(hit, -safe, safe))
            for k, values in enumerate((nll, np.square(p - hit), p)):
                losses[j, k] += np.sum(values, axis=0, where=observed, dtype=np.float64)

    unknown = int((~mode).sum()) if turn else None
    leads = {str(lead): _proper_report(int(counts[k]), int(positives[k]), rows, losses[:, :, k], unknown)
             for k, lead in enumerate(HORIZONS)}
    pooled = _proper_report(int(counts.sum()), int(positives.sum()), rows * width,
                            losses.sum(axis=2), None if unknown is None else unknown * width)
    native_known, native_positive = known[:, NATIVE], positive[:, NATIVE]
    native = _rank_report(native_logits, native_known, native_positive)
    lead_support = leads[str(NATIVE_LEAD)]["support"]
    _need(all(native["support"][key] == lead_support[key] for key in native["support"]), "EXACT_NATIVE_SUPPORT")
    native["support"] = lead_support
    native["by_issue_mode"] = {
        name: _rank_report({arm: z[selected] for arm, z in native_logits.items()},
                           native_known[selected], native_positive[selected])
        for name, selected in (("UP", mode & up), ("DOWN", mode & ~up), ("UNKNOWN", ~mode))
    }
    return {"pooled": pooled, "by_lead_minutes": leads, "native_query": native}


def _turn_head(labels, issue, references, eta, states, mode, up):
    _, observed, event, _, through = score._event_vector(labels, TF_INDEX, issue)
    known, positive = score._first_turn_known(issue[:, None], score.LEADS_NS, mode[:, None],
                                               observed[:, None], event[:, None], through[:, None])
    prefix, latest = references["2025"]["turn_hazard"]
    prefix_curve = score.loss.turn_curve_logits(np.zeros(1), np.zeros(1, dtype=np.int8),
                                                np.broadcast_to(prefix, latest.shape))

    def curves(take):
        codes = states[take]
        for arm, (ref, vintage) in CROSS.items():
            yield arm, score.loss.turn_curve_logits(eta[vintage]["turn_hazard"][take], codes,
                                                     references[ref]["turn_hazard"][1])
        yield REFS[0], np.broadcast_to(prefix_curve, (len(codes), len(HORIZONS)))
        yield REFS[1], score.loss.turn_curve_logits(np.zeros(len(codes)), codes, latest)

    return _reduce(known, positive, curves, mode, up, turn=True)


def _quiet_head(labels, references, eta, states, mode, up):
    known = labels["state_activity_known"][:, TF_INDEX]
    active = labels["state_activity"][:, TF_INDEX]
    _need(not np.any(active & ~known) and not np.any(known & (labels["endpoint_source_rows"] < 0)), "EXACT_QUIET_MASK")
    prefix, latest = references["2025"]["quiet"]

    def curves(take):
        codes = states[take]
        for arm, (ref, vintage) in CROSS.items():
            yield arm, references[ref]["quiet"][1][codes] + eta[vintage]["quiet"][take, None]
        yield REFS[0], np.broadcast_to(prefix, (len(codes), len(HORIZONS)))
        yield REFS[1], latest[codes]

    return _reduce(known, ~active, curves, mode, up, turn=False)


def score_month(labels, cells, eta_by_vintage):
    """Score four crossed arms and unchanged latest references on one matched month."""
    issue, month, references = _inputs(labels, cells, eta_by_vintage)
    mode = labels["issue_direction_known"][:, TF_INDEX]
    up = labels["current_up"][:, TF_INDEX]
    states = score.prior.own_state(labels, TF_INDEX)
    return {"schema_version": SCHEMA, "rows": len(issue), "month": month, "timeframes": {TIMEFRAME: {
        "native_query_minutes": NATIVE_LEAD,
        "first_turn": _turn_head(labels, issue, references, eta_by_vintage, states, mode, up),
        "QUIET": _quiet_head(labels, references, eta_by_vintage, states, mode, up),
    }}}


def _parity(actual, old, fields, label):
    _need(actual["support"] == old["support"], "ARCHIVED_SUPPORT:" + label)
    checks = 0
    for arm, original in ORIGINAL_ARMS.items():
        for metric in fields:
            a, b = actual["arms"][arm][metric], old["arms"][original][metric]
            if metric.endswith("_sum") and a is not None and b is not None:
                same = np.isclose(a, b, rtol=1e-11, atol=1e-10)
            else:
                same = a == b
            _need(same, "ARCHIVED_SCORE:" + label + ":" + arm + ":" + metric)
            checks += 1
    return checks


def verify_archived(report, archived):
    """Fail closed unless latest/latest and the latest reference scores replay."""
    _need(report["rows"] == archived["rows"], "ARCHIVED_MONTH_ROWS")
    new, old = (obj["timeframes"][TIMEFRAME] for obj in (report, archived))
    _need(new["native_query_minutes"] == old["native_query_minutes"] == NATIVE_LEAD, "ARCHIVED_NATIVE_LEAD")
    proper = ("NLL_sum", "Brier_sum")
    native = (*proper, "AUC", "positive_AP", "negative_AP")
    checks = 0
    for head in HEADS:
        got, expected = new[head], old[head]
        gl, ex = got["by_lead_minutes"], expected["by_lead_minutes"]
        _need(set(gl) == set(ex) == {str(lead) for lead in HORIZONS}, "ARCHIVED_LEADS:" + head)
        for name, cell in (("pooled", got["pooled"]), *gl.items()):
            checks += _parity(cell, expected["pooled"] if name == "pooled" else ex[name], proper, head + ":" + name)
        gq, eq = got["native_query"], expected["native_query"]
        checks += _parity(gq, eq, native, head + ":native")
        if head == "first_turn":
            for side in ("UP", "DOWN"):
                checks += _parity(gq["by_issue_mode"][side], eq["by_issue_mode"][side], native, head + ":" + side)
    return checks
