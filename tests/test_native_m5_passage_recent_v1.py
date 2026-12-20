"""Reused DEV never grants training, TEST, or changes to the original observations."""

import pytest

from gx1.audit import native_m5_passage_recent_v1 as job


def test_reused_development_scope():
    entry = dict(
        evaluate_reused_dev=True,
        integrator_qualifies_each_plan=True,
        train_on_dev=False,
        test_authorized=False,
        deploy_or_trade=False,
    )
    job.require_dev(dict(automatic_offline=entry))
    for key, v in entry.items():
        with pytest.raises(ValueError, match="RECENT_AUTHORITY"):
            job.require_dev(dict(automatic_offline={**entry, key: not v}))


def test_monthly_integrity():
    issued = dict(rows=4, up=1, down=2, ties=1, ineligible_clock=1)
    side = dict(
        rows=3, up=1, ties=1, actual_up=1, actual_down=2, correct_up=1, correct_down=0
    )
    split = dict(rows=5, issued_side=issued.copy(), conditional_side=side)
    score = dict(
        issued_side=issued,
        by_issue_month={"2026-06": split},
        correct_up=1,
        correct_down=0,
        ties=1,
        up_calls=1,
    )
    view = dict(common=3, always_up=1, always_down=2, scores={"compact": score})
    job.check_months(view, ["2026-06"], 5)
    with pytest.raises(ValueError, match="RECENT_MONTHS"):
        job.check_months(view, ["2026-05"], 5)
    for key in side:
        side[key] += 1
        with pytest.raises(ValueError, match="RECENT_HITS"):
            job.check_months(view, ["2026-06"], 5)
        side[key] -= 1
    for key in issued:
        issued[key] += 1
        with pytest.raises(ValueError, match="RECENT_ISSUES"):
            job.check_months(view, ["2026-06"], 5)
        issued[key] -= 1


def test_result_requires_correct_budget_and_both_years(monkeypatch):
    def fake(y):
        return dict(rows=1, by_minute={"60": {"year": y}})

    dev = {k: fake(k) for k in job.MONTHS}

    def compare(actual, expected):
        assert actual == expected

    def monthly(view, month_keys, n):
        assert month_keys == job.MONTHS[view["year"]] and n == 1

    monkeypatch.setattr(job, "read", lambda _: dict(final_sha256="frozen", dev=dev))
    monkeypatch.setattr(job.w, "_check_original_year", compare)
    monkeypatch.setattr(job, "check_months", monthly)
    p = dict(long_result={}, maximum_native_forwards=413, maximum_sequence_forwards=413)
    out = dict(
        optimizer_updates=0,
        gradient_calls=0,
        native_forwards=413,
        checkpoint_sha256="frozen",
        dev_scored=True,
        model_weights_unchanged=True,
        dev_fit=False,
        training_authorized=False,
        test_data_used=False,
        selection=False,
        economic_edge_proven=False,
        dev=dev,
    )
    assert job.check_result(out, p)
    for k, v in out.items():
        with pytest.raises(ValueError, match="RECENT_FROZEN"):
            job.check_result(
                {**out, k: {"2025": dev["2025"]} if k == "dev" else not v}, p
            )
