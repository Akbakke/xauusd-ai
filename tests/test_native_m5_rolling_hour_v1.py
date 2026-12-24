import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_rolling_hour_v1 as a

task = a.task
B = task.BAR


def path(n=13, start="2024-01-03T00:00"):
    return int(np.datetime64(start, "ns").astype(np.int64)) + np.arange(n) * B, np.full(
        (n, 4), 100.0
    )


def labels(t, x, rows=(0,)):
    return task.targets(
        t, x, np.array(rows), np.full(len(rows), 2.0), cutoff=int(t[rows[-1]] + 13 * B)
    )


def test_current_first_m5_and_opposite_at_end_have_honest_adverse_bounds():
    t, x = path(14)
    x[1] = [99.0, 102.0, 98.5, 101.0]
    x[12] = [100.0, 100.0, 98.0, 99.0]
    z = labels(t, x, (0, 1))
    assert z["first"].tolist() == [[1, 12], [0, 11]] and z["state"].tolist() == [3, 2]
    assert z["adverse"][0].tolist() == [[0.5, 0.75], [1.0, 1.0]]
    x[1, 2] = 98.0
    assert labels(t, x)["state"][0] == 5
    x[1, 1] = 101.0
    x[2, 1] = 102.0
    assert labels(t, x)["state"][0] == 4


def test_gap_censors_order_not_earlier_touch_or_later_occurrence():
    t, x = path()
    x[1, 1] = 102.0
    x[3, 2] = 98.0
    z = labels(np.delete(t, 2), np.delete(x, 2, axis=0))
    assert z["first"].tolist() == [[1, -1]] and z["observed"].tolist() == [[1, 3]]
    assert z["state"][0] == -1 and np.isnan(z["adverse"][0, 1]).all()
    assert labels(t[:-1], x[:-1])["state"][0] == 3
    assert labels(t[:1], x[:1])["first"].tolist() == [[-1, -1]]


def test_closure_is_not_missing_and_cutoff_is_strict():
    t, x = path(3, "2024-01-05T21:55")
    z = labels(t[:2], x[:2], (0, 1))
    assert z["opened"].sum(1).tolist() == [1, 0]
    assert z["first"].tolist() == [[0, 0], [-1, -1]]
    with pytest.raises(ValueError, match="CLOSED_BAR"):
        labels(t, x)
    with pytest.raises(ValueError, match="MATURITY"):
        task.targets(t, x, np.array([0]), np.array([2.0]), cutoff=int(t[0] + 12 * B))


def test_native_oracle_matches_all_prefixes_and_catches_mark_or_clock_change():
    t, x = path(480)
    rng = np.random.default_rng(76)
    x[:, 3] += rng.normal(size=len(x))
    x[:, 1] = x.max(1) + rng.uniform(0, 6, len(t))
    x[:, 2] = x.min(1) - rng.uniform(0, 6, len(t))
    rows = np.arange(23, 450)
    t[212:] += 2 * B
    cut = int(t[-1] + B)
    tape = a.source.native.build_native_m5_targets(
        t - B, x, source_ref=dict(path="/synthetic", sha256="a" * 64), cutoff_ns=cut
    )
    import pandas as pd

    atr = a.source.native.wilder_atr(
        *(pd.Series(x[:, k]) for k in (1, 2, 3)), 14
    ).to_numpy()[rows]
    z = task.targets(t, x, rows, atr, cutoff=cut)
    a.compare(tape, rows, atr, z, cut)
    assert z["seen"].all(1).sum() == len(rows) - 12
    assert (z["first"] > 0).any()
    z["adverse"][z["first"] > 0] += 1
    with pytest.raises(ValueError, match="HIT_PARITY"):
        a.compare(tape, rows, atr, z, cut)
    z = dict(z, opened=z["opened"].copy())
    z["opened"][0, 0] = False
    with pytest.raises(ValueError, match="CLOCK_PARITY"):
        a.compare(tape, rows, atr, z, cut)


@pytest.mark.parametrize("direction", [1, -1])
def test_round_trip_keeps_both_legs_and_resets_after_thirty_minutes(direction):
    t, x = path(19)
    end = 100.0 + direction * np.r_[np.arange(7), np.arange(5, -1, -1), np.zeros(6)]
    x[:, 3] = end
    x[1:, 0] = end[:-1]
    x[:, 1] = np.maximum(x[:, 0], end)
    x[:, 2] = np.minimum(x[:, 0], end)
    rows = np.arange(7)
    z = labels(t, x, rows)
    side = int(direction < 0)
    assert z["state"][0] == side + 1 and z["order"][0] == 3 + side
    assert z["leg"][0].tolist() == [1, 1] and z["legs"][0, 1 - side].tolist() == [8, 8]
    assert z["first"][6, 1 - side] == 2
    summary = a.refresh(z, rows, t[rows], x, np.full(len(t), 2.0), slice(None), 6)
    assert summary[("up_down", "down_up")[side]] == dict(
        outbound=1, by_60=1, fresh_hour=1, small_net=1, missed_from_start=1
    )
    for k in (1, 2, 3):
        report = a.refresh(z, rows, t[rows], x, np.full(len(t), 2.0), slice(None), k)
        assert report["pairs"] == 7 - k
        assert report[("up_down", "down_up")[side]]["fresh_hour"] == (
            7 - k if k >= 2 else 0
        )
    # A local reversal may take longer than the first hour.
    x[7:13] = end[6]
    z = labels(t, x, rows)
    summary = a.refresh(z, rows, t[rows], x, np.full(len(t), 2.0), slice(None), 6)
    out = summary[("up_down", "down_up")[side]]
    assert out["by_60"] == 0 and out["fresh_hour"] == 1


def test_ambiguous_intrabar_leg_is_not_scored_as_reversal_or_negative():
    t, x = path()
    x[1] = [100.0, 101.2, 98.8, 100.0]
    z = labels(t, x)
    assert z["leg"][0].tolist() == [-1, -1] and z["order"][0] == -1
    x[1] = [100.0, 102.0, 98.0, 100.0]
    z = labels(t, x)
    assert z["leg"][0].tolist() == [1, 1] and z["order"][0] == 5
    z = labels(np.delete(t, 1), np.delete(x, 1, axis=0))
    assert z["leg"][0].tolist() == [-1, -1]
    t, x = path()
    x[1, 1] = 102.0
    z = labels(t, x)
    assert z["leg"][0].tolist() == [1, 1] and z["order"][0] == 5
    assert z["state"][0] == 1
    assert labels(t, np.full_like(x, 100.0))["leg"][0].tolist() == [0, 0]


def test_rread_fit_masks_incomplete_combines_both_and_keeps_prior_ties():
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    rng = np.random.default_rng(891)
    x = rng.normal(size=(4100, 129))
    s = rng.choice(6, len(x), p=[0.035, 0.34, 0.34, 0.14, 0.14, 0.005])
    s[:11] = -1
    ck, trace = v.fit(x[:4000], s[:4000])
    assert all(
        arm["max_gradient"] < 1e-9 for pair in trace.values() for arm in pair.values()
    )
    q = v.predict(x, ck)
    assert q.shape == (len(x), 2, 6)
    np.testing.assert_allclose(q[:, :, 5], (s[:4000] == 5).sum() / 3989)
    np.testing.assert_allclose(q.sum(2), 1)
    slots = np.arange(len(s)) // 190
    report = v.panel(s, q, slots, ck["frequency"], *v.EVENTS["up"])
    yes = (s == 1) | (s >= 3)
    p = 1 - q[:, :, 0] - q[:, :, 2]
    assert report["n"] == 4089 and report["positive"] == yes.sum()
    np.testing.assert_allclose(report["mean"], p[11:].mean(0))
    np.testing.assert_allclose(
        report["brier"]["trial"], ((p[11:, 1] - yes[11:]) ** 2).mean()
    )
    assert (
        v.panel(s, q, slots, ck["frequency"], *v.EVENTS["first"])["n"]
        == ((s > 0) & (s < 5)).sum()
    )
    x[:11] = np.nan
    x[4000:] += 1.0
    s[4000:] = 3
    fit = s[:4000]
    missing = np.where(fit == 5, -1, fit)
    with pytest.raises(ValueError, match="RREAD_SUPPORT"):
        v.fit(x[:4000], missing)
    for state in (fit, missing):
        again, safe_trace = v.fit(x[:4000], state, smooth_same=True)
        assert safe_trace == trace
        counts = np.bincount(state[state >= 0], minlength=6)
        n = counts.sum()
        same = (counts[5] + 1) / (n + 2)
        # All four conditional fits stay identical, including when a tie is unknown.
        expected = dict(ck, frequency=counts / n, same_probability=np.array([same]))
        assert v.r.w.digest(again) == v.r.w.digest(expected)
        pred = v.predict(x[11:], again)
        np.testing.assert_array_equal(pred[:, :, 5], same)
        up = v.panel(s[11:], pred, slots[11:], again["frequency"], *v.EVENTS["up"])
        assert up["base"] == pytest.approx(counts[[1, 3, 4, 5]].sum() / n)


def test_rread_fresh_15_uses_earlier_atr_excludes_gap_and_boundary():
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    t, x = path(12)
    x[:, 3] = np.array([100, 100, 100, 102, 97, 102, 99, 98, 102, 102, 103, 100])
    t[6:] += B
    atr = np.full(len(x), 2.0)
    atr[[3, 7]] = 6.0
    z = v.previous_move(t, np.arange(12), x, atr)
    back, group = v.previous_move(t, np.arange(12), x, atr, with_group=True)
    assert z.tolist() == [0, 0, 0, 1, -1, 1, 0, 0, 0, 1, 0, -1]
    np.testing.assert_array_equal(back, z)
    assert group.tolist() == [-1, -1, -1, 1, 1, 1, -1, -1, -1, 1, 0, 1]
    x[9:, 3] = 0
    assert (v.previous_move(t, np.arange(12), x, atr)[:9] == z[:9]).all()


def test_h1read_shortens_only_the_overshooting_newton_step():
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    # Six of 200 UP-first hours turn down, all in a group of twelve.
    state = np.repeat([3, 1, 4, 2, 0, 5], [6, 194, 100, 100, 100, 2])
    i = np.arange(len(state))
    x = np.broadcast_to((i % 2)[:, None], (len(i), 129)).astype(float)
    x[:, 0] = (i < 12) | ((i >= 200) & (i < 204))
    with pytest.raises(ValueError, match="RESIDUAL_DESCENT"):
        v.fit(x, state)
    _, trace = v.fit(x, state, smooth_same=True)
    for arm in ("control", "trial"):
        fit = trace["down_after_up"][arm]
        (step,) = fit["backtracks"]
        assert (step["step"], step["trials"], step["fraction"]) == (1, 2, 0.5)
        assert step["rejected"] > step["before"] + 1e-12 and step["slope"] < 0
        assert step["after"] <= step["before"] + 1e-4 * step["fraction"] * step["slope"]
        assert fit["objective"][:2] == [step["before"], step["after"]]
        assert len(fit["objective"]) == 13 and fit["max_gradient"] < 1e-9


def test_h1read_requires_only_same_bar_missing_before_any_fit():
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    full = {y: [1] * 6 for y in ("2022", "2023", "2024")}
    valid = {**full, "2022": [1] * 5 + [0]}
    v.h1_support(valid)
    for bad in (full, {"2022": valid["2022"]}, {**valid, "2023": [1] * 5}):
        with pytest.raises(ValueError, match="H1READ_SUPPORT"):
            v.h1_support(bad)
    for i in range(5):
        counts = [1] * 6
        counts[i] = 0
        with pytest.raises(ValueError, match="H1READ_SUPPORT"):
            v.h1_support({**valid, "2024": counts})


def test_h1read_preserves_rread_inputs_fit_and_gates():
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    base, h1 = v.recipe(), v.r.recipe("h1read")
    assert v.r.run.ROLES["h1read"] == "M5_FIRST_PASSAGE_H1READ_20261223_003"
    assert h1 == v.recipe("h1read") and h1["role"] == "h1read"
    initial = v.recipe("h1read", initial=True)
    change = ("role", "scope", "target", "primary")
    assert initial == dict(base, **{k: initial[k] for k in change})
    second = v.recipe("h1read", second=True)
    assert second == dict(initial, scope=second["scope"], control=second["control"])
    assert h1 == dict(second, scope=h1["scope"], control=h1["control"])
    target = h1["target"]
    assert "last closed H1 Wilder ATR14" in target["anchor"]
    assert target["contract_sha256"] != base["target"]["contract_sha256"]
    assert target == dict(
        base["target"],
        anchor=target["anchor"],
        contract_sha256=target["contract_sha256"],
    )

    _, prices = path(5)
    prices[[1, 4], 1:3] = [[102, 99], [103, 97]]
    hidden = np.arange(256, dtype=float).reshape(2, 128)
    x = v.input_matrix(np.array([1, 4]), prices, np.arange(1, 6, dtype=float), hidden)
    np.testing.assert_array_equal(x[:, 0], [3 / 2, 6 / 5])
    np.testing.assert_array_equal(x[:, 1:], hidden)


def test_h1read_reset_uses_prior_quarter_scale_and_fresh_hour_atr():
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    t, x = path(17, "2024-01-03T13:40")
    rows, later = np.arange(5), slice(1, None)
    x[4] = [100, 102, 100, 102]
    x[5:16] = 102
    x[16] = [102, 102, 98, 98]
    atr = np.where(t < t[4], 2.0, 4.0)
    z = task.targets(t, x, rows, atr[rows], cutoff=int(t[-1] + B))
    report = v.h1_expected(z, rows, t[rows], x, atr, later, count_events=True)
    assert report["multiplicity"].tolist() == [3, 3, 3, 1]
    altered = z["first"].copy()
    altered[1, 0] -= 1
    with pytest.raises(ValueError, match="H1READ_FIRST_CLOCK"):
        v.h1_expected(dict(z, first=altered), rows, t[rows], x, atr, later, count_events=True)
    assert report["full_states"] == [0, 3, 1, 0, 0, 0]
    turn = report["refresh"]["15"]["up_down"]
    assert (turn["outbound"], turn["by_60"], turn["fresh_hour"]) == (1, 0, 1)
    assert v.previous_move(t[rows[later]], rows[later], x, atr).tolist() == [0, 0, 0, 1]
    z["state"][-1] = 1
    with pytest.raises(ValueError, match="H1READ_STATES"):
        v.h1_expected(z, rows, t[rows], x, atr, later)


def test_h1cal_matches_earlier_frequency_for_both_arms_and_preserves_first_and_turn():
    from gx1.audit import native_m5_post_hit_hour_calibration_v1 as cal
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    assert v.r.run.ROLES["h1cal"] == "M5_FIRST_PASSAGE_H1CAL_20261223_004"
    state = np.tile([-1, 0, 0, 1, 2, 3, 4, 5], 101)
    x = np.random.default_rng(142).normal(size=(len(state), 129))
    x[:, 0] += state > 0
    fit = slice(0, 800)
    ck, _ = v.fit(x[fit], state[fit], smooth_same=True)
    digest = v.r.w.digest(ck)
    old = v.predict(x, ck)
    common, stats = cal.fit(x[fit], ck, state[fit])
    assert (stats["n"], stats["positive"], stats["rate"]) == (600, 400, 2 / 3)
    shared = cal.predict(x, ck, old, common)
    np.testing.assert_array_equal(
        cal.predict_split(x, ck, old, np.stack([common] * 2), state % 2), shared
    )
    group = np.tile([0, 0, 1, 0, 1, 1, 1, 1], 101)
    group[6::16] = -1
    delta, report = cal.fit_split(x[fit], ck, state[fit], group[fit])
    assert delta.shape == (2, 2) and report["missing"] == 50
    assert (delta[:, 0] != delta[:, 1]).all()
    zero = cal.predict_split(x, ck, old, np.zeros_like(delta), group)
    np.testing.assert_allclose(zero, old, rtol=0, atol=1e-14)
    new = cal.predict_split(x, ck, old, delta, group)
    np.testing.assert_array_equal(new[group < 0], old[group < 0])
    assert v.r.w.digest(ck) == digest
    np.testing.assert_array_equal(new[:, :, 5], old[:, :, 5])
    # The joint distribution given a unique first also fixes each reversal rate.
    a, b = (q[:, :, 1:5].sum(2) for q in (old, new))
    np.testing.assert_allclose(
        old[:, :, 1:5] / a[:, :, None], new[:, :, 1:5] / b[:, :, None]
    )
    log_change = np.log(b / new[:, :, 0]) - np.log(a / old[:, :, 0])
    known = group >= 0
    np.testing.assert_allclose(log_change[known], delta[group[known]], atol=1e-12)
    mask = (state >= 0) & (state < 5) & (np.arange(len(state)) < 800)
    p = b / (b + new[:, :, 0])
    for i, key, n, hits in ((0, "quiet", 200, 100), (1, "large", 350, 250)):
        r = report[key]
        assert (r["n"], r["positive"], r["rate"]) == (n, hits, hits / n)
        np.testing.assert_allclose(
            p[mask & (group == i)].mean(0), hits / n, rtol=0, atol=1e-12
        )
    x[~mask] += 1
    state[800:] = 0
    np.testing.assert_array_equal(
        cal.fit_split(x[fit], ck, state[fit], group[fit])[0], delta
    )
    with pytest.raises(ValueError, match="H1CAL_FIT_CHECKPOINT"):
        cal.fit_split(x, ck, state, group)
    with pytest.raises(ValueError, match="H1CAL_GROUP"):
        cal.fit_split(x[fit], ck, state[fit], group[fit] + 1)
    with pytest.raises(ValueError, match="H1CAL_FIT_SUPPORT"):
        cal.fit_split(x[fit], ck, state[fit], (state[fit] > 0).astype(int))


def test_h1cal_first_uses_only_unique_rows_for_fit_and_all_five_scales_at_issue():
    from gx1.audit import native_m5_post_hit_hour_calibration_v1 as cal

    rng = np.random.default_rng(412)
    state = np.tile(np.arange(-1, 6, dtype=np.int8), 128)
    context = rng.uniform(-1, 1, (len(state), 5, 3)).astype(np.float32)
    di = cal.direct_input(context)
    assert di.dtype == np.float64
    np.testing.assert_array_equal(di, context[:, :, 0])
    original = rng.dirichlet(np.full(6, 2.0), size=(len(di), 2))
    frozen = original.copy()
    use = (state >= 1) & (state <= 4)
    coeff, trace = cal.fit_first(di, state, original)
    assert coeff.shape == (2, 15)
    for row, arm in zip(coeff, ("control", "trial"), strict=True):
        assert trace[arm]["rows"] == use.sum()
        np.testing.assert_allclose(row[:5], di[use].mean(0))
        np.testing.assert_allclose(row[5:10], di[use].std(0))
    masked = di.copy()
    masked[~use] *= -1
    np.testing.assert_array_equal(cal.fit_first(masked, state, original)[0], coeff)

    zero = coeff.copy()
    zero[:, 10:] = 0
    np.testing.assert_allclose(
        cal.predict_first(di, original, zero), frozen, atol=1e-14, rtol=0
    )
    new = cal.predict_first(di, original, coeff)
    np.testing.assert_array_equal(original, frozen)
    np.testing.assert_array_equal(new[:, :, [0, 5]], frozen[:, :, [0, 5]])
    up, down = frozen[:, :, 1] + frozen[:, :, 3], frozen[:, :, 2] + frozen[:, :, 4]
    new_up, new_down = new[:, :, 1] + new[:, :, 3], new[:, :, 2] + new[:, :, 4]
    np.testing.assert_allclose(new[:, :, 3] / new_up, frozen[:, :, 3] / up)
    np.testing.assert_allclose(new[:, :, 4] / new_down, frozen[:, :, 4] / down)
    change = np.log(new_up / new_down) - np.log(up / down)
    wanted = ((di - di[use].mean(0)) / di[use].std(0)) @ coeff[:, 10:].T
    assert (wanted[~use].min(0) < 0).all() and (wanted[~use].max(0) > 0).all()
    np.testing.assert_allclose(change, wanted, atol=1e-12)
    with pytest.raises(ValueError, match="H1CAL_FIRST_SUPPORT"):
        cal.fit_first(di, np.where(state == 3, 3, 0), original)
    with pytest.raises(ValueError, match="H1CAL_DI"):
        cal.fit_first(di[:, :-1], state, original)


def test_h1cal_counts_distinct_hit_bars_and_sides_including_twelve_refreshes():
    from gx1.audit import native_m5_post_hit_hour_calibration_v1 as cal

    issue, _ = path(21)
    issue[2:] += B
    state = np.array([1, 3, 2, 4, -1, 5, 0, 2, 1] + [1] * 12, np.int8)
    first = np.array(
        [[9, 0], [8, 11], [0, 6], [9, 5], [4, -1], [3, 3], [0, 0], [0, 1], [1, 0]]
        + [[k, 0] for k in range(12, 0, -1)],
        np.int8,
    )
    weight, hist = cal.event_weights(issue, state, first)
    # At 00:45 two UP and three DOWN share time, but each side has its own mass.
    sizes = [2, 3, 1, 12]
    assert hist == dict(up=[1, 1] + [0] * 9 + [1], down=[0, 0, 1] + [0] * 9)
    np.testing.assert_allclose(weight, 4.5 / np.repeat(sizes, sizes))
    assert weight.sum() == pytest.approx(18)
    first[1] = [11, 8]
    with pytest.raises(ValueError, match="H1CAL_EVENT_ORDER"):
        cal.event_weights(issue, state, first)


def test_h1cal_overlap_changes_only_first_likelihood_not_ridge_or_prior():
    from gx1.audit import native_m5_post_hit_hour_calibration_v1 as cal
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    state = np.tile([-1, 0, 1, 1, 2, 3, 4, 5], 80)
    x = np.random.default_rng(118).normal(size=(len(state), 129))
    x[:, 0] += state == 1
    ck, base = v.fit(x, state, smooth_same=True)
    digest = v.r.w.digest(ck)
    use = (state >= 1) & (state <= 4)
    y = np.isin(state[use], [1, 3])
    unit, _ = cal.fit_overlap(x, state, ck, np.ones(len(y)))
    weights = np.tile([0.625, 0.625, 1.25, 1.25, 1.25], 80)
    coeff, trace = cal.fit_overlap(x, state, ck, weights)
    assert v.r.w.digest(ck) == digest
    z = (x[use] - x[use].mean(0)) / x[use].std(0)
    for arm, width in (("control", 1), ("trial", 129)):
        np.testing.assert_array_equal(unit[arm], ck["first_up_" + arm])
        beta, ridge = coeff[arm], base["first_up"][arm]["ridge"]
        assert trace[arm]["ridge"] == ridge and not np.allclose(beta, unit[arm])
        design = z[:, :width]
        p = 1 / (1 + np.exp(-(np.log(3 / 2) + design @ beta)))
        grad = design.T @ (weights * (p - y)) / len(y) + ridge * beta
        np.testing.assert_allclose(grad, 0, atol=1e-9)


def test_h1cal_paired_ece_matches_repeated_weeks():
    from gx1.audit import native_m5_post_hit_hour_calibration_v1 as cal
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    state = np.array([-1, 0, 1, 2, 3, 4, 5, -1])
    pair = np.random.default_rng(512).dirichlet(np.ones(6), size=(8, 2))
    rows = np.arange(len(state))
    week = rows // 2
    wt = np.array([[2, 0, 1, 1], [0, 1, 1, 2], [1, 0, 3, 0]], float)
    got = cal.ece_change(state, pair, week, wt)
    empty = cal.ece_change(state, pair, rows, np.eye(8)[:1])
    assert all(item["upper95"] is None for item in empty.values())
    for side, hits in (("up", [1, 3, 4, 5]), ("down", [2, 3, 4, 5])):
        scores = []
        for weights in np.vstack((np.ones(4), wt)):
            i = np.repeat(rows, weights[week].astype(int))
            i = i[state[i] >= 0]
            p = pair[i][:, :, hits].sum(2)
            scores.append([v.calibration(q, np.isin(state[i], hits)) for q in p.T])
        before, after = scores[0]
        delta = np.diff(scores, axis=1).ravel()
        assert got[side] == pytest.approx(
            dict(
                before=before,
                after=after,
                delta=delta[0],
                upper95=np.quantile(delta[1:], 0.95),
            )
        )


def test_rread_each_side_and_year_must_pass_and_support_is_required():
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    loss = dict(control=0.2, trial=0.1, ci=[-0.2, -0.01], prior=0.3, delta=-0.1)

    def page():
        primary = {
            k: dict(
                supported=True,
                bounds=[dict(lo=0.01)] * 2,
                auc=0.57,
                control_auc=0.55,
                brier=loss,
                log_loss=loss,
                ece=[0.03, 0.02],
            )
            for k in v.MAIN
        }
        return dict(primary=primary, groups={}, joint=dict(brier=loss, log_loss=loss))

    pages = {y: page() for y in ("2022", "2023", "2024")}
    assert v.decision(pages)["status"] == "TRAIN_ONLY"
    pages["2024"]["primary"]["back_down"]["auc"] = 0.5
    assert v.decision(pages)["stops"] == ["2024_back_down_auc"]
    import json

    worse = dict(
        supported=True,
        auc=0.46,
        control_auc=0.54,
        brier=dict(control=0.2, trial=0.3),
        log_loss=dict(control=0.6, trial=0.7),
    )
    groups = (
        "session_Asia/Tokyo",
        "session_America/New_York",
        "regime_transition",
        "volatility_low",
        "volatility_high",
        "mtf_DDDDD",
    )
    pages["2024"]["groups"] = {k: {"up": worse, "down": worse} for k in groups}
    expected = ["2024_" + k + "_" + side for k in groups for side in ("up", "down")]
    assert v.decision(pages)["stops"][1:] == expected
    assert v.decision(json.loads(json.dumps(pages, sort_keys=True))) == v.decision(
        pages
    )
    pages["2022"]["primary"]["up"]["supported"] = False
    assert v.decision(pages)["status"] == "UNRESOLVED"


def test_rolling_swap_only_first_side_changes_never_uses_labels():
    from gx1.audit import native_m5_post_hit_rolling_swap_v1 as y

    rng = np.random.default_rng(658)
    ck = {"frequency": np.ones(6) / 6}
    for task_name in y.x.HEADS:
        for k, v in dict(
            control=np.array([0.3]),
            trial=0.05 * rng.normal(size=129),
            mu=np.zeros(129),
            sd=np.ones(129),
            prior=np.array([0.15]),
        ).items():
            ck[task_name + "_" + k] = v
    x = rng.normal(size=(1801, 129))
    prior = y.r.w.digest(ck)
    q = y.x.predict(x, ck)
    a = y.substitute(x, ck, q)
    assert y.r.w.digest(ck) == prior
    assert not np.allclose(q[:, 1, 1], a[:, 1, 1])
    np.testing.assert_array_equal(a[:, 0], q[:, 0])
    np.testing.assert_allclose(
        (a[:, 1, 1] + a[:, 1, 3]) / a[:, 1, 1:5].sum(1),
        1 / (1 + np.exp(-0.3 * x[:, 0] - 0.15)),
    )
    q[2, 1, 3] += 0.1
    with pytest.raises(ValueError, match="SWAP_MASS"):
        y.substitute(x, ck, q)


def test_rolling_swap_does_not_count_both_as_direction_and_fails_weak_support():
    from gx1.audit import native_m5_post_hit_rolling_swap_v1 as y

    state = np.tile(np.arange(-1, 6), 70)
    p = np.ones((len(state), 2, 6)) / 6
    for k, n, v in (("both", 420, 210), ("single_up", 140, 70)):
        result = y.x.panel(
            state, p, np.arange(len(p)) // 30, np.ones(6) / 6, *y.EXTRA[k]
        )
        assert (
            result["n"] == n
            and result["positive"] == v
            and y.advantage(result) == "UNRESOLVED"
        )
    assert y.matches(dict(a=[0.2, 3]), dict(a=[0.2 + 1e-14, 3]))
    assert not y.matches(dict(a=[0.2, 3]), dict(a=[0.2, 4]))
    err = dict(delta=-0.02, ci=[-0.03, -0.01])
    r = dict(
        supported=True,
        n=1000,
        positive=500,
        calls=[600, 520],
        true_positive=[380, 390],
        true_negative=[280, 370],
        ece=[0.2, 0.1],
        brier=err,
        log_loss=err,
    )
    assert y.first_check(r)["status"] == "PASS"
    assert y.first_check(dict(r, calls=[600, 620]))["status"] == "FAIL"
    assert y.first_check(dict(r, true_positive=[380, 370]))["status"] == "FAIL"


def test_rolling_offset_preserves_discrimination_and_all_other_conditionals():
    from gx1.audit import native_m5_post_hit_rolling_offset_v1 as z

    rng = np.random.default_rng(2024)
    x = rng.normal(size=(2700, 129))
    state = rng.choice(6, len(x), p=[0.04, 0.38, 0.25, 0.17, 0.15, 0.01])
    ck, _ = z.x.fit(x, state)
    old = z.x.predict(x, ck)
    new = z.center(x, ck, old)
    np.testing.assert_array_equal(new[:, 0], old[:, 0])
    a, b = [
        np.log((v[:, 1, 1] + v[:, 1, 3]) / (v[:, 1, 2] + v[:, 1, 4]))
        for v in (old, new)
    ]
    np.testing.assert_allclose(a - b, ck["first_up_prior"].item(), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(a.argsort(), b.argsort())
    with pytest.raises(ValueError, match="OFFSET_PRIOR"):
        z.center(x, dict(ck, first_up_prior=np.array([0.0])), old)


def test_rolling_offset_bias_is_paired_and_unknowns_and_same_bar_stay_out():
    from gx1.audit import native_m5_post_hit_rolling_offset_v1 as z

    s = np.tile(np.arange(-1, 6), 400)
    p = np.full((len(s), 2, 6), 0.1)
    p[:, 0, 1] = np.where(s == 2, 0.01, 0.4)
    p[:, 1, 1] = np.where(s == 2, 0.01, np.where(s == 4, 0.01, 0.4))
    w = np.arange(len(s)) // 140
    wt = z.r.blocks.draws(20, np.random.default_rng(7), 21)
    out = z.sensitivity(s, p, w, wt)
    np.testing.assert_allclose(out["bias"], [0.25, 0])
    np.testing.assert_allclose(out["ci"], [0.25, 0.25])
    assert z.sensitivity(s, p, np.zeros_like(w), wt)["ci"] is None


def test_fresh_return_excludes_unknown_and_simultaneous_firsts_and_uses_frozen_probs():
    from gx1.audit import native_m5_post_hit_fresh_return_v1 as u

    state = np.tile([-1, 0, 1, 3, 4, 5, 1, 2, 4, 5, 1], 230)
    back = np.tile([-1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 0], 230)
    w = np.arange(len(state)) // 110
    wt = u.r.blocks.draws(23, np.random.default_rng(17), 53)
    q = np.ones((len(state), 2, 6)) / 6
    q[back < 0, 1, 1] = 2 / 6
    q[back < 0, 1, 0] = 0.0
    r = u.contrasts(state, q, back, w, wt)
    d = r["by_previous"]["down"]
    assert (
        d["n"] == 690 and d["up"] == 460 and d["states"] == [230, 230, 0, 230, 230, 230]
    )
    np.testing.assert_allclose(d["predicted"], [345, 414])
    np.testing.assert_allclose(r["ci"], [[1 / 3, 1 / 3], [1 / 3 - 0.1, 1 / 3 - 0.1]])
    pages = dict.fromkeys(["2022", "2023", "2024"], r)
    assert u.verdict(pages)["status"] == "CONTRAST_ONLY"
    pages["2023"] = dict(r, ci=[[0.01, 0.2], [-0.01, 0.1]])
    assert u.verdict(pages)["stops"] == ["2023_residual"]
    pages["2024"] = u.contrasts(state, q, back, np.zeros_like(w), wt)
    assert u.verdict(pages)["status"] == "UNRESOLVED"


def test_h1_neutral_preserves_activity_and_both_touches_without_mutating():
    from gx1.audit import native_m5_post_hit_h1_neutral_v1 as neutral

    q = np.array([[5, 12, 4, 6, 2, 3], [12, 2, 4, 5, 7, 2]]) / 32
    original = q.copy()
    mirrored = q[:, [0, 2, 1, 4, 3, 5]]
    n = neutral.symmetric(q)
    np.testing.assert_array_equal(q, original)
    np.testing.assert_array_equal(n, (original + mirrored) / 2)
    np.testing.assert_array_equal(neutral.symmetric(mirrored), n)
    np.testing.assert_array_equal(n[:, 3:].sum(1), original[:, 3:].sum(1))
    np.testing.assert_array_equal(n[:, [1, 3]].sum(1) / n[:, 1:5].sum(1), 0.5)
    np.testing.assert_array_equal(n[:, [1, 3, 4, 5]].sum(1), n[:, 2:].sum(1))


def test_h1_neutral_rejects_invalid_probabilities():
    from gx1.audit import native_m5_post_hit_h1_neutral_v1 as neutral

    q = np.ones((2, 6)) / 6
    zero = q.copy()
    zero[1, :2] = [0, 1 / 3]
    for bad in (q.ravel(), q[:, :5] * 1.2, q * 0.9, zero, q * np.nan, q * np.inf):
        with pytest.raises(ValueError):
            neutral.symmetric(bad)


def test_h1_neutral_activity_can_rank_both_touches_without_first_side_skill():
    from gx1.audit import native_m5_post_hit_h1_neutral_v1 as neutral
    from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

    state = np.tile(np.arange(6), 50)
    slots = np.arange(len(state)) // 30
    q = np.tile([5, 12, 4, 6, 2, 3], (len(state), 1))
    q[::6] = [27, 1, 1, 1, 1, 1]
    prior = np.ones(6) / 6
    pair = np.stack([np.tile(prior, (len(state), 1)), neutral.symmetric(q / 32)], 1)
    for event, auc in (("up", 0.75), ("down", 0.75), ("first", 0.5)):
        row = v.panel(state, pair, slots, prior, *v.EVENTS[event])
        assert row["supported"] and row["control_auc"] == 0.5 and row["auc"] == auc
