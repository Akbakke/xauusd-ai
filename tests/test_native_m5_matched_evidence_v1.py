"""Synthetic control metadata plus code-owned inventory, no GC input access."""

import json

import numpy as np
import pytest

from gx1.contracts import native_m5_event_probability_v1 as event
from gx1.contracts.entry_gc_mtf_history_v1 import native_gc_mtf_history_layout
from gx1.features import entry_specialist_feature_groups_v1 as owners


def arms():
    common = {k: "a" * 64 if k.endswith("_sha256") else 1 for k in event.COMPARABLE}
    common.update(
        fit_lower_ns=int(np.datetime64("2024-05-01", "ns").astype(np.int64)),
        fit_cutoff_ns=int(np.datetime64("2025-01-01", "ns").astype(np.int64)),
        epochs_completed=1,
        optimizer_updates=1,
        batch_visits=1,
        rows_per_partition=[1],
        skipped_unsupported_batches=[],
        timeframes=["M5", "M15", "H1", "H4", "D1"],
        horizons=list(event.HORIZONS),
        ta_profile_sha256=owners.compile_technical_only_entry_execution_profile()[
            "contract_sha256"
        ],
        gc_inputs_consumed=False,
    )
    return (
        dict(
            common,
            architecture="compact",
            model_function_sha256="b" * 64,
            initial_receipt_sha256="c" * 64,
            mechanics_receipt_sha256="d" * 64,
            fit_receipt_sha256="2" * 64,
        ),
        dict(
            common,
            architecture="sequence",
            model_function_sha256="e" * 64,
            initial_receipt_sha256="f" * 64,
            mechanics_receipt_sha256="1" * 64,
            fit_receipt_sha256="3" * 64,
        ),
    )


def test_peer_missing_metadata_cannot_bypass_pretest_boundary():
    for x in (
        dict(fit_cutoff_ns=event.hit.TEST_START_NS + 1),
        dict(fit_lower_ns=event.hit.TEST_START_NS),
        dict(fit_lower_ns=2, fit_cutoff_ns=1),
    ):
        with pytest.raises(ValueError, match="PRETEST_ONLY"):
            event.comparison({}, x)
    a, b = arms()
    b["horizons"] = [float(t) for t in event.HORIZONS]
    assert event.comparison(a, b)["missing"] == ["horizons"]


def test_own_controls_and_source_macro_confound():
    a, b = arms()
    report = event.matched_evidence(a, b)
    json.dumps(report, allow_nan=False)
    assert report["architecture"]["eligible"]
    gc = report["gc"]
    assert (
        not gc["eligible"] and "different_technical_or_macro_inputs" in gc["blockers"]
    )
    assert gc["external_macro_added"] == 57 and len(gc["native_d1_fields"]) == 4
    assert not gc["native_d1_source_preserved"]
    assert gc["months_required"] == len(gc["months_unproved"]) == 26
    assert sum(gc["history_widths"].values()) == 2435
    for field in (
        "initial_receipt_sha256",
        "mechanics_receipt_sha256",
        "fit_receipt_sha256",
        "model_function_sha256",
        "architecture",
    ):
        bad = {**b, field: a[field]}
        assert not event.matched_evidence(a, bad)["architecture"]["eligible"]
    for field in (
        "calendar_sha256",
        "technical_inputs_sha256",
        "target_support_sha256",
        "reference_scores_sha256",
        "issue_ns_sha256",
        "source_rows_sha256",
    ):
        assert event.comparison(a, {**b, field: "0" * 64})["different"] == [field]


def test_gc_pair_controls_monthly_clocks_and_coverage():
    a, b = arms()
    a["backbone_sha256"] = b["backbone_sha256"] = "5" * 64
    layout = native_gc_mtf_history_layout()
    coverage = {
        str(m): dict(observed_rows=1, max_available_minus_issue_ns=0)
        for m in np.arange(np.datetime64("2024-05"), np.datetime64("2026-07"))
    }
    b.update(
        architecture="compact",
        gc_inputs_consumed=True,
        gc_roll_sha256="6" * 64,
        gc_basis_sha256="7" * 64,
        gc_layout_sha256=layout["contract_sha256"],
        native_field_catalog_sha256=layout["native_field_catalog_sha256"],
        monthly_consumption=coverage,
    )
    b["gc_consumption_sha256"] = event.hit.source._sha(
        {
            key: b[key]
            for key in (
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
    )
    assert event.gc_comparison(a, b)["eligible"]
    for key, value in (
        ("architecture", "sequence"),
        ("gc_layout_sha256", "0" * 64),
        ("gc_roll_sha256", None),
        ("gc_inputs_consumed", 1),
        ("backbone_sha256", "8" * 64),
        (
            "ta_profile_sha256",
            owners.compile_full_ta_entry_execution_profile()["contract_sha256"],
        ),
        ("gc_basis_sha256", "9" * 64),
    ):
        assert not event.gc_comparison(a, {**b, key: value})["eligible"]
    for field, value in (("observed_rows", 0), ("max_available_minus_issue_ns", 1)):
        copy = {**coverage, "2026-06": {**coverage["2026-06"], field: value}}
        r = event.gc_comparison(a, {**b, "monthly_consumption": copy})
        assert not r["eligible"] and r["months_unproved"] == ["2026-06"]
    coverage["2026-07"] = coverage["2026-06"]
    assert not event.gc_comparison(a, b)["eligible"]


def test_isolated_gc_projection_preserves_technical_prefix_and_shared_masks():
    tech = owners.compile_technical_only_entry_execution_profile()
    projection = owners.native_m5_gc_comparison_projection(
        ta_profile_sha256=tech["contract_sha256"]
    )
    assert json.loads(json.dumps(projection, allow_nan=False)) == projection
    assert projection["technical_widths"] == tech["physical_widths"]
    assert projection["projected_widths"] == dict(
        signal=2691, ctx_cont=2505, ctx_cat=1, mtf=256
    )
    assert projection["local_gc_value_mask_pairs"] == 1215
    assert projection["native_d1_fields"] == list(tech["native_xau_d1_context_fields"])
    assert (
        projection["shared_support_masks"] == 5
        and projection["external_macro_added"] == 0
    )
    assert projection["months_required"] == 26 and not projection["eligible"]
    assert projection["gc_inputs_consumed"] is False
    assert (
        projection["gc_layout_sha256"]
        == native_gc_mtf_history_layout()["contract_sha256"]
    )
    full = owners.compile_full_ta_entry_execution_profile()
    with pytest.raises(ValueError, match="TECHNICAL_PROFILE"):
        owners.native_m5_gc_comparison_projection(
            ta_profile_sha256=full["contract_sha256"]
        )


def test_gc_comparison_detects_reassigned_shared_gate_even_if_layout_resealed(
    monkeypatch,
):
    from gx1.contracts import entry_gc_mtf_history_v1 as history

    layout = history.native_gc_mtf_history_layout()
    value, gate = layout["value_mask_pairs"]["M5"][-1]
    slots = layout["family_indices"]["M5"]
    assert value in slots["momentum_flow_encoder"]
    slots["session_regime_encoder"].remove(gate)
    slots["momentum_flow_encoder"].append(gate)
    layout.pop("contract_sha256")
    layout["contract_sha256"] = owners._canonical_sha256(layout)
    monkeypatch.setattr(history, "native_gc_mtf_history_layout", lambda: layout)
    with pytest.raises(ValueError, match="HISTORY_MASK_OWNER"):
        owners.native_m5_gc_comparison_projection(
            ta_profile_sha256=owners.compile_technical_only_entry_execution_profile()[
                "contract_sha256"
            ]
        )


def test_matching_claims_cannot_turn_initial_or_one_epoch_into_thirty():
    a, b = arms()
    for v in (a, b):
        v.update(
            fit_rows=283363,
            batch_rows=256,
            rows_per_partition=[70855, 70881, 70684, 70943],
            epochs=1,
            epochs_completed=1,
            updates=1109,
            optimizer_updates=1109,
            batch_visits=1109,
        )
    assert event.matched_evidence(a, b)["architecture"]["eligible"]
    for bad in (
        dict(epochs=30, epochs_completed=0, optimizer_updates=0),
        dict(epochs=30),
        dict(epochs=30, epochs_completed=30),
        dict(epochs_completed=True),
        dict(optimizer_steps=0),
        dict(optimizer_updates=0, updates=0),
        dict(rows_per_partition=[283363]),
        dict(batch_visits=1107, optimizer_updates=1107, updates=1107),
        dict(batch_visits=1105, optimizer_updates=1105, updates=1105),
        dict(skipped_unsupported_batches=[True]),
        dict(skipped_unsupported_batches=[0, 0]),
        dict(skipped_unsupported_batches=[1109]),
    ):
        pair = [{**x, **bad} for x in (a, b)]
        assert "executed_schedule" in event.comparison(*pair)["missing"]
        assert not event.matched_evidence(*pair)["architecture"]["eligible"]
    for x in (a, b):
        x.update(
            epochs=30,
            epochs_completed=30,
            updates=33270,
            optimizer_updates=33270,
            batch_visits=33270,
        )
    assert event.matched_evidence(a, b)["architecture"]["eligible"]


def test_skips_tail_partitions_and_independent_receipts():
    a, b = arms()
    for x in (a, b):
        x.update(
            fit_rows=7,
            batch_rows=3,
            rows_per_partition=[4, 3],
            batch_visits=3,
            skipped_unsupported_batches=[1],
            updates=2,
            optimizer_updates=2,
        )
    assert event.require_matched_training(a, b)["eligible"]
    for diff in (
        dict(skipped_unsupported_batches=[2]),
        dict(rows_per_partition=[3, 4]),
    ):
        assert event.comparison(a, {**b, **diff})["different"] == ["executed_schedule"]
    for k in (
        "batch_visits",
        "optimizer_updates",
        "epochs_completed",
        "rows_per_partition",
        "skipped_unsupported_batches",
        "fit_receipt_sha256",
    ):
        assert not event.matched_evidence(a, {i: v for i, v in b.items() if i != k})[
            "architecture"
        ]["eligible"]
    for value in (a["initial_receipt_sha256"], b["mechanics_receipt_sha256"], [], None):
        blocked = event.matched_evidence(a, {**b, "fit_receipt_sha256": value})[
            "architecture"
        ]
        assert "missing_or_reused_fit_receipt_sha256" in blocked["blockers"]


def test_same_wrong_passage_cohort_is_not_a_match(monkeypatch):
    from gx1.audit import native_m5_first_passage_initial_v1 as audit

    a, b = arms()
    basis = {
        k: a[k]
        for k in (
            "fit_rows",
            "rows_per_partition",
            "skipped_unsupported_batches",
            "issue_ns_sha256",
            "source_rows_sha256",
            "visit_axis_sha256",
            "target_sha256",
            "target_support_sha256",
            "calendar_sha256",
            "seed",
            "common_evaluation_sha256",
            "reference_scores_sha256",
        )
    }
    monkeypatch.setattr(
        audit,
        "matched_train_basis",
        lambda: dict(basis, compact_initial_receipt_sha256=a["initial_receipt_sha256"]),
    )
    monkeypatch.setattr(
        audit, "sequence_initial_receipt", lambda *_: b["initial_receipt_sha256"]
    )
    monkeypatch.setattr(audit, "matched_train_masks", lambda _: "9" * 64)
    with pytest.raises(ValueError, match="UNBOUND_PASSAGE_COHORT"):
        audit.matched_passage_evidence(a, b)
    for arm in (a, b):
        arm["train_row_masks_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="UNBOUND_PASSAGE_COHORT"):
        audit.matched_passage_evidence(a, b)
    for arm in (a, b):
        arm["train_row_masks_sha256"] = "9" * 64
    wrong_sequence = dict(b, initial_receipt_sha256="8" * 64)
    assert event.matched_evidence(a, wrong_sequence)["architecture"]["eligible"]
    with pytest.raises(ValueError, match="UNBOUND_SEQUENCE_INITIAL"):
        audit.matched_passage_evidence(a, wrong_sequence)
    wrong_initial = dict(a, initial_receipt_sha256="8" * 64)
    assert event.matched_evidence(wrong_initial, b)["architecture"]["eligible"]
    with pytest.raises(ValueError, match="UNBOUND_COMPACT_INITIAL"):
        audit.matched_passage_evidence(wrong_initial, b)
    with pytest.raises(ValueError, match="UNBOUND_PASSAGE_COHORT"):
        audit.matched_passage_evidence(dict(a, seed=2), dict(b, seed=2))
    assert audit.matched_passage_evidence(a, b)["architecture"]["eligible"]
    for field in (key for key in basis if key.endswith("_sha256")):
        left, right = ({**x, field: "0" * 64} for x in (a, b))
        assert event.matched_evidence(left, right)["architecture"]["eligible"]
        for pair in ((left, right), (a, right), (left, b)):
            with pytest.raises(ValueError, match="UNBOUND_PASSAGE_COHORT"):
                audit.matched_passage_evidence(*pair)
    # Verified axes cannot promote a zero-update INITIAL to trained evidence.
    assert not audit.matched_passage_evidence(a, {**b, "updates": 0})["architecture"][
        "eligible"
    ]


def test_references_keep_closed_steps_censoring_and_ties_separate():
    import torch
    from gx1.audit import native_m5_first_passage_initial_v1 as audit

    # One exposure of each class. After +10, the survivor reaches only closed
    # slots before censoring. Its cumulative label stays known until then.
    z = dict(
        risk_end_lead=np.array([3, 2, 2, 2, 0]),
        event_lead=np.array([0, 2, 2, 2, 0]),
        outcome=np.array([-1, 1, 2, 3, -1]),
    )
    pack = dict(current_sign=np.array([2, 2, 1, 0, 3]))
    side = audit.score_first(pack, z, np.ones((5, audit.base.H)))["by_lead"]
    opened = torch.zeros((5, audit.base.H), dtype=torch.bool)
    opened[:4, :2] = True
    logits = audit.risk.pooled_prior(torch.ones(4, dtype=torch.int64)).log().float()
    cumulative = audit.cumulative_scores(
        logits.expand(5, audit.base.H - 1, 4), *audit.tensors(z), opened
    ).tolist()
    loss = float(-torch.log_softmax(logits.double(), -1).sum())
    steps = [[1] * 4] + [[0] * 4 for _ in range(audit.base.H - 2)]
    score = dict(
        rows=5,
        counts=[1] * 4,
        by_lead=steps,
        prefix_nll_sum=loss,
        prefix_nll_per_issue=loss / 5,
        cumulative_n_nll_brier_sums=cumulative,
    )
    audit._reference_year(score, logits, side)
    assert [r[0] for r in cumulative[:3]] == [4, 4, 3]
    assert side[1]["common"] == 1 and side[1]["known_side"] == 2
    for bad in (
        dict(minutes=5),
        dict(LONG=2),
        dict(last=2),
        dict(same_bar=0),
        dict(remaining=0),
        dict(unknown=0),
        dict(common=3),
    ):
        with pytest.raises(ValueError, match="REFERENCE_SIDE"):
            audit._reference_year(
                score, logits, [side[0], dict(side[1], **bad), *side[2:]]
            )
    with pytest.raises(ValueError, match="REFERENCE_LEADS"):
        audit._reference_year(score, logits, side[:-1])
    with pytest.raises(ValueError, match="REFERENCE_PRIOR"):
        audit._reference_year(dict(score, prefix_nll_sum=0), logits, side)
    with pytest.raises(ValueError, match="REFERENCE_SUPPORT"):
        audit._reference_year(dict(score, by_lead=steps[:-1]), logits, side)
    with pytest.raises(ValueError, match="REFERENCE_SIDE"):
        audit._reference_year(
            dict(score, by_lead=[steps[1], steps[0], *steps[2:]]), logits, side
        )
