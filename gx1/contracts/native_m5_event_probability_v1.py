"""Observable event labels and evidence requirements. No fit, trading or clock authority."""

import numpy as np
from gx1.contracts import native_m5_first_hit_opportunity_targets_v1 as hit

UNKNOWN = -1
HORIZONS = tuple(range(5, 1441, 5))
ORDER = ("first_high", "first_low", "same_M5_unknown_intrabar")
ADVERSE = ("strictly_below", "straddles", "at_or_above")
BINARY = ("no", "yes")
COMPARABLE = (
    "fit_lower_ns",
    "fit_cutoff_ns",
    "fit_rows",
    "visit_axis_sha256",
    "issue_ns_sha256",
    "source_rows_sha256",
    "calendar_sha256",
    "technical_inputs_sha256",
    "target_support_sha256",
    "reference_scores_sha256",
    "target_sha256",
    "timeframes",
    "horizons",
    "epochs",
    "batch_rows",
    "updates",
    "seed",
    "objective_sha256",
    "optimizer_sha256",
    "stopping_rule_sha256",
    "tuning_budget_sha256",
    "compute_budget_sha256",
    "common_evaluation_sha256",
)


def need(ok, why):
    if not ok:
        raise ValueError("M5_EVENT_" + why)


def specification():
    return hit.source._seal(
        dict(
            schema="native_m5_event_probabilities_v1",
            horizon_minutes=list(HORIZONS),
            canonical_source=hit.source.contract(HORIZONS)["contract_sha256"],
            clock="manifest weekly closure only, no daily or holiday restoration",
            first_passage=hit._definition(HORIZONS),
            threshold_atr=hit.THRESHOLD,
            order=list(ORDER),
            order_mask="full known horizon, canonical first occurrences, same bar retained as distinct outcome",
            late=list(BINARY),
            late_mask="known bar in each half, first maximum or minimum after floor(h/2)",
            hazard=list(BINARY),
            hazard_mask="each side on declared open known prefixes through exact hit inclusive, censor on first unknown",
            adverse=list(ADVERSE),
            adverse_mask="full path, per side before first extreme, separate at first exact hit",
            adverse_probability_bounds="P(lower >= x) <= P(actual >= x) <= P(upper >= x) at x=0.5 issue ATR14",
            unknown=UNKNOWN,
            loss="conditional categorical log score and Brier on observed cells, report each head and lead separately; hazard log score summed per at-risk path",
            future_information_as_input=False,
            training_authorized=False,
            TEST_authorized=False,
        )
    )


def bounds(lower, upper, known, x=hit.THRESHOLD):
    """Class 1 deliberately leaves the unobservable interval unresolved."""
    need(
        np.isfinite(x)
        and x > 0
        and lower.shape == upper.shape == known.shape
        and known.dtype == np.bool_,
        "BOUND_AXES",
    )
    need(
        (
            np.isfinite(upper[known])
            & (upper[known] >= lower[known])
            & (lower[known] >= 0)
        ).all(),
        "ADVERSE_INTERVAL",
    )
    return np.where(
        known, np.where(upper < x, 0, np.where(lower >= x, 2, 1)), UNKNOWN
    ).astype(np.int8)


def classify(facts, opened):
    y = facts["target_atr"]
    known = facts["target_mask"][..., 1]
    peak = facts["first_peak_available_ns"]
    issue = facts["issue_ns"]
    need(
        y.shape == (len(issue), len(HORIZONS), 7)
        and peak.shape == (*known.shape, 2)
        and opened.shape == known.shape
        and opened.dtype == np.bool_,
        "AXES",
    )
    need(
        np.array_equal(
            facts["target_mask"][..., 1:],
            np.broadcast_to(known[..., None], y[..., 1:].shape),
        ),
        "COMMON_SUPPORT",
    )
    need(
        (facts["atr_asof_available_ns"][known.any(1)] <= issue[known.any(1)]).all(),
        "ASOF_ATR",
    )
    k = np.arange(1, len(HORIZONS) + 1) // 2
    before = np.maximum(k - 1, 0)
    obs = facts["observed_bars"]
    split = issue[:, None] + k * hit.TICK_NS
    mature = (
        known
        & (k > 0)
        & known[:, before]
        & (obs[:, before] > 0)
        & (obs > obs[:, before])
    )
    need(
        (
            (peak[known] > np.broadcast_to(issue[:, None], known.shape)[known, None])
            & (peak[known] <= facts["endpoint_ns"][known, None])
        ).all(),
        "EXTREME_CLOCK",
    )
    order = np.where(
        known,
        np.where(
            peak[..., 0] < peak[..., 1], 0, np.where(peak[..., 0] > peak[..., 1], 1, 2)
        ),
        UNKNOWN,
    ).astype(np.int8)
    ledger = hit.derive_prefix_ledger_arrays(
        facts, horizon_minutes=HORIZONS, declared_open=opened
    )
    result = {"order": order}
    lead = np.arange(1, len(HORIZONS) + 1)
    for i, side in enumerate(("up", "down")):
        c = 1 + 3 * i
        result["late_" + side] = np.where(mature, peak[..., i] > split, UNKNOWN).astype(
            np.int8
        )
        result["adverse_" + side] = bounds(y[..., c + 1], y[..., c + 2], known)
        event = ledger["event_lead"][:, i]
        risk = opened & (lead <= ledger["risk_end_lead"][:, i, None])
        need(not (risk & ~known).any(), "UNOBSERVED_EXPOSURE")
        hazard = np.where(risk, lead == event[:, None], UNKNOWN).astype(np.int8)
        need(
            np.array_equal((hazard == 1).sum(1), (event > 0).astype(int)), "HIT_IN_RISK"
        )
        result["hazard_" + side] = hazard
        mark = ledger["risk_mark_atr"][:, i]
        result["at_hit_" + side] = bounds(mark[:, 0], mark[:, 1], event > 0)
    return result, ledger


def conditional_scores(labels, probabilities):
    """Proper scores for the observed outcome classes only. Last axis holds classes."""
    p = np.asarray(probabilities, dtype=np.float64)
    need(
        p.shape[:-1] == labels.shape
        and p.shape[-1] in (2, 3)
        and np.issubdtype(labels.dtype, np.integer)
        and ((labels >= UNKNOWN) & (labels < p.shape[-1])).all(),
        "CLASS_DOMAIN",
    )
    need(
        np.isfinite(p).all()
        and (p >= 0).all()
        and (p <= 1).all()
        and np.allclose(p.sum(-1), 1, rtol=0, atol=1e-7),
        "PROBABILITIES",
    )
    use = labels != UNKNOWN
    actual = labels[use]
    forecast = p[use]
    log = np.zeros(labels.shape, float)
    brier = np.zeros_like(log)
    with np.errstate(divide="ignore"):
        log[use] = -np.log(forecast[np.arange(len(actual)), actual])
    brier[use] = ((forecast - np.eye(p.shape[-1])[actual]) ** 2).sum(1)
    return use, log, brier


def _sha256(v):
    return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _executed_schedule(arm):
    """Reconcile measured counters for complete chronological TRAIN passes.

    The caller authenticates the source receipts. Each partition keeps its tail.
    Skips are zero-based indices of batches without support in the fixed visit
    order of one pass. There is one update per supported batch.
    """
    keys = (
        "epochs",
        "updates",
        "fit_rows",
        "batch_rows",
        "epochs_completed",
        "batch_visits",
        "optimizer_updates",
    )
    if any(type(arm.get(k)) is not int or arm[k] <= 0 for k in keys):
        return None
    rows = arm.get("rows_per_partition")
    if (
        type(rows) is not list
        or not rows
        or any(type(n) is not int or n <= 0 for n in rows)
        or sum(rows) != arm["fit_rows"]
    ):
        return None
    batch = arm["batch_rows"]
    visits = sum((n + batch - 1) // batch for n in rows)
    skipped = arm.get("skipped_unsupported_batches")
    if (
        type(skipped) is not list
        or any(type(i) is not int or not 0 <= i < visits for i in skipped)
        or skipped != sorted(set(skipped))
    ):
        return None
    epochs = arm["epochs_completed"]
    steps = epochs * (visits - len(skipped))
    if (
        epochs != arm["epochs"]
        or arm["batch_visits"] != epochs * visits
        or steps != arm["optimizer_updates"]
        or steps != arm["updates"]
    ):
        return None
    if "optimizer_steps" in arm and (
        type(arm["optimizer_steps"]) is not int or arm["optimizer_steps"] != steps
    ):
        return None
    return tuple(rows), tuple(skipped)


def comparison(a, b):
    """Training equality only. Different arms still need their own controls."""

    def valid(k, v):
        if k.endswith("_sha256"):
            return _sha256(v)
        if k == "timeframes":
            return type(v) is list and v == ["M5", "M15", "H1", "H4", "D1"]
        if k == "horizons":
            return (
                type(v) is list
                and all(type(t) is int for t in v)
                and v == list(HORIZONS)
            )
        return type(v) is int and v > 0

    for x in (a, b):
        # Missing metadata in the other arm must never suppress this check.
        lower, upper = x.get("fit_lower_ns"), x.get("fit_cutoff_ns")
        if type(upper) is int:
            need(upper <= hit.TEST_START_NS, "PRETEST_ONLY")
        if type(lower) is int:
            need(lower < hit.TEST_START_NS, "PRETEST_ONLY")
            if type(upper) is int:
                need(lower < upper, "PRETEST_ONLY")
    missing = [k for k in COMPARABLE if any(not valid(k, x.get(k)) for x in (a, b))]
    mismatch = [k for k in COMPARABLE if k not in missing and a[k] != b[k]]
    first, second = _executed_schedule(a), _executed_schedule(b)
    if first is None or second is None:
        missing.append("executed_schedule")
    elif first != second:
        mismatch.append("executed_schedule")
    return dict(eligible=not (missing or mismatch), missing=missing, different=mismatch)


def require_matched_training(a, b):
    status = comparison(a, b)
    need(status["eligible"], "UNMATCHED_TRAINING_OR_BUDGET")
    return status


def _paired_controls(a, b):
    """Metadata from authenticated receipts. Never equate a common protocol with a shared INITIAL."""
    status = comparison(a, b)
    blockers = [] if status["eligible"] else ["unmatched_training"]
    seen = set()
    for key in (
        "model_function_sha256",
        "initial_receipt_sha256",
        "mechanics_receipt_sha256",
        "fit_receipt_sha256",
    ):
        pair = (a.get(key), b.get(key))
        if (
            not all(_sha256(v) for v in pair)
            or len(set(pair)) != 2
            or seen.intersection(pair)
        ):
            blockers.append("missing_or_reused_" + key)
        else:
            seen.update(pair)
    return dict(status, eligible=not blockers, blockers=blockers)


def gc_comparison(control, augmented):
    """Check a same-backbone GC pair. Inputs must come from authenticated evidence.

    Monthly summaries refer to observed GC entering the model on the common issue
    axis, never to source file counts. This checks eligibility, not added value.
    """
    from gx1.contracts import gc_source_disposition_v1 as timing
    from gx1.contracts.entry_gc_mtf_history_v1 import native_gc_mtf_history_layout
    from gx1.features import entry_specialist_feature_groups_v1 as owners

    tech = owners.compile_technical_only_entry_execution_profile()
    layout = native_gc_mtf_history_layout()
    start = np.datetime64(timing.STUDY_START_NS, "ns").astype("datetime64[M]")
    end = np.datetime64(timing.WINDOW_END_NS, "ns").astype("datetime64[M]")
    months = [str(m) for m in np.arange(start, end)]
    status = _paired_controls(control, augmented)
    blockers = status["blockers"]
    if not (
        control.get("architecture") in ("compact", "sequence")
        and control["architecture"] == augmented.get("architecture")
        and _sha256(control.get("backbone_sha256"))
        and control["backbone_sha256"] == augmented.get("backbone_sha256")
    ):
        blockers.append("unmatched_backbone")
    if any(
        x.get("ta_profile_sha256") != tech["contract_sha256"]
        for x in (control, augmented)
    ):
        blockers.append("different_technical_or_macro_inputs")
    if (
        control.get("gc_inputs_consumed") is not False
        or augmented.get("gc_inputs_consumed") is not True
    ):
        blockers.append("unproved_gc_off_on")
    if (
        augmented.get("native_field_catalog_sha256")
        != layout["native_field_catalog_sha256"]
        or augmented.get("gc_layout_sha256") != layout["contract_sha256"]
    ):
        blockers.append("missing_or_stale_gc_catalog_or_layout")
    for key in ("gc_roll_sha256", "gc_basis_sha256", "gc_consumption_sha256"):
        if not _sha256(augmented.get(key)):
            blockers.append("missing_" + key)
    support = augmented.get("monthly_consumption")
    missing = []
    if type(support) is not dict or not set(support) <= set(months):
        blockers.append("missing_or_out_of_scope_gc_months")
        support = {}
    for month in months:
        counts = support.get(month)
        if (
            type(counts) is not dict
            or type(counts.get("observed_rows")) is not int
            or counts["observed_rows"] <= 0
            or type(counts.get("max_available_minus_issue_ns")) is not int
            or counts["max_available_minus_issue_ns"] > 0
        ):
            missing.append(month)
    if missing:
        blockers.append("unproved_causal_monthly_gc_consumption")
    elif augmented.get("gc_consumption_sha256") != hit.source._sha(
        {
            k: augmented.get(k)
            for k in (
                "monthly_consumption",
                "native_field_catalog_sha256",
                "gc_layout_sha256",
                "gc_roll_sha256",
                "gc_basis_sha256",
                "model_function_sha256",
                "issue_ns_sha256",
                "common_evaluation_sha256",
            )
        }
    ):
        blockers.append("gc_consumption_not_bound_to_arm")
    return dict(
        status,
        eligible=not blockers,
        months_required=len(months),
        months_unproved=missing,
        catalog_sha256=layout["native_field_catalog_sha256"],
        history_widths=layout["widths"],
    )


def matched_evidence(compact, sequence):
    """Current comparison and static GC confound. No packet, model or dataset access."""
    from gx1.features import entry_specialist_feature_groups_v1 as owners

    tech = owners.compile_technical_only_entry_execution_profile()
    # compile_native_m5_full_gc_entry_execution_profile appends GC to full TA.
    full = owners.compile_full_ta_entry_execution_profile()
    external = set(full["physical_field_names"]["ctx_cont"]) - set(
        tech["physical_field_names"]["ctx_cont"]
    )
    need(external == set(tech["deferred_external_context_fields"]), "MACRO_INVENTORY")
    native = list(tech["native_xau_d1_context_fields"])
    architecture = _paired_controls(compact, sequence)
    if (
        compact.get("architecture") != "compact"
        or sequence.get("architecture") != "sequence"
    ):
        architecture["blockers"].append("unproved_compact_sequence_roles")
        architecture["eligible"] = False
    if any(
        x.get("ta_profile_sha256") != tech["contract_sha256"]
        or x.get("gc_inputs_consumed") is not False
        for x in (compact, sequence)
    ):
        architecture["blockers"].append("unproved_technical_only_pair")
        architecture["eligible"] = False
    # Only source-level identities are known. Do not manufacture consumption or fit receipts.
    gc = gc_comparison(
        dict(ta_profile_sha256=tech["contract_sha256"]),
        dict(ta_profile_sha256=full["contract_sha256"]),
    )
    gc.update(
        external_macro_added=len(external),
        native_d1_fields=native,
        native_d1_source_preserved=full.get("own_d1_value_authority")
        == tech["own_d1_value_authority"],
    )
    return dict(architecture=architecture, gc=gc)


def net_gate(candidate, flat, hold, long):
    numbers = np.asarray([candidate, flat, hold, long], dtype=float)
    need(np.isfinite(numbers).all() and flat == 0, "NET_COMPARATORS")
    deltas = dict(
        zip(("FLAT", "HOLD", "LONG"), (numbers[0] - numbers[1:]).tolist(), strict=True)
    )
    return dict(net=float(candidate), increment=deltas, passes=min(deltas.values()) > 0)
