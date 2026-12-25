"""Synthetic first-side comparisons only. No identifiers from validation enter fitting."""

import json

import numpy as np
import pytest

from gx1.audit import native_m5_post_hit_indicator_first_v1 as ir


def test_different_widths_share_fit_cut_mask_and_offset():
    gen = np.random.default_rng(873)
    x = gen.normal(size=(360, 130))
    y = gen.choice(np.array([-1, 0, 1]), len(x))
    x[:, -1] = 1
    a, trace = ir.fit(x, y)
    hidden, other = ir.fit(x[:, :128], y)
    assert trace["rows"] == other["rows"] == (y >= 0).sum()
    assert trace["constants"] == 1 and a["beta"][-1] == 0
    assert a["prior"][0] == hidden["prior"][0]
    assert len(trace["objective"]) == len(other["objective"]) == 13
    x[y < 0] = 1e8
    b, _ = ir.fit(x, y)
    assert ir.w.digest(a) == ir.w.digest(b)
    assert np.allclose(ir.predict(x, a), (x - b["mu"]) / b["sd"] @ b["beta"] + b["prior"][0])


def test_missing_ranges_leave_no_signal():
    x = np.random.default_rng(7).normal(size=(200, 5))
    x[:, 1] = np.arange(len(x)) % 2
    y = (x[:, 4] < 0).astype(int)
    ranges = ((0, 1),)
    ck, _ = ir.fit(x, y, ranges)
    before = ir.predict(x, ck, ranges)
    x[::2, 0] = 1e9
    again, _ = ir.fit(x, y, ranges)
    assert ir.w.digest(ck) == ir.w.digest(again)
    assert np.array_equal(ir.predict(x, again, ranges), before)
    x[0, 1] = 2
    with pytest.raises(ValueError, match="RANGE_MASK"):
        ir.fit(x, y, ranges)


@pytest.mark.parametrize("side", [1, -1, 2])
def test_invalid_or_one_sided_fit_closed(side):
    with pytest.raises(ValueError, match="IREAD_FIT"):
        ir.fit(np.zeros((23, 2)), np.full(23, side))


def test_purge_excludes_outcome_at_july_boundary():
    day = ir.r.prior.DAY
    cut = int(np.datetime64("2024-07-01", "ns").astype(np.int64))
    issue = cut + np.array([-day - ir.turns.BAR, -day, -ir.turns.BAR, 0, day])
    fit, later = ir.r.prior.split(issue, 2024)
    assert issue[fit].tolist() == [cut - day - ir.turns.BAR]
    assert issue[later].tolist() == [cut, cut + day]


def sample():
    arrays, masks, forecasts, targets, moves, priors, folds = {}, {}, {}, {}, {}, {}, []
    for y in ir.YEARS:
        start = int(np.datetime64(y + "-07-02", "ns").astype(np.int64))
        width = 81
        n = width * 26
        issue = start + (np.arange(n) // width) * 7 * ir.r.prior.DAY + (np.arange(n) % width) * ir.turns.BAR
        first = np.tile([[1, 0], [0, 1], [0, 1], [1, 0]], (n // 4 + 1, 1))[:n]
        first[width-1::width] = 0
        state = (first @ [1, 2]).astype(np.int8)
        targets[y] = dict(first=first, seen=np.ones((n, 12), bool), state=state,
                          observed=first, order=np.zeros(n, np.int8))
        arrays[y] = dict(issue=issue)
        masks[y] = {"all": np.ones(n, bool), "empty": np.zeros(n, bool)}
        rng = np.random.default_rng(int(y))
        g = forecasts[y] = rng.normal(size=(n, 2))
        moves[y] = rng.choice([-1, 1], size=n)
        priors[y] = .5
        past = dict(valid=np.ones(n, bool), net=np.sign(g[:, 0]))
        d = ir.linked_record(issue, targets[y], g, past)
        d.update(year=np.full(n, int(y)), state=state, gaps=g, prior=np.full(n, .5))
        folds.append(d)
    return (arrays, masks, forecasts, targets, moves, priors), folds


def test_half_year_comparison_and_explicit_empty_groups(monkeypatch):
    args, folds = sample()
    stratified = ir.score.pool.stratified
    monkeypatch.setattr(ir.score.pool, "stratified", lambda issues: stratified(issues, draws=32))
    fresh = ir.metrics.evaluate(*args, strict=True, later_half=True)
    assert len(fresh["months"]) == 18 and "2024-06" not in fresh["months"]
    assert fresh["pages"]["pooled"]["all"]["n"] == 3*26*80
    matched = ir.comparisons(folds)
    for name in matched:
        rec = matched[name]["pages"]["pooled"]["metrics"]
        assert rec["first"]["n"] == 3*26*80
        assert rec["turns"]["n"] + rec["continuation"]["n"] == 3*26*79
        assert rec["first"]["shared"] == fresh["pages"]["pooled"]["all"]["shared"]["correct"]
    holm = ir.harm(fresh, folds, args[1])
    assert (holm["family"], holm["estimable"]) == (16, 8)
    result = ir.verdict(fresh, matched, holm)
    assert result["status"] == "FAIL"
    json.dumps([fresh, matched, holm, result], allow_nan=False)
    with pytest.raises(ValueError, match="FRESH_WINDOWS"):
        ir.metrics.decision(fresh["pages"], fresh["months"], fresh["bounds"])
    args[0]["2024"]["issue"][0] -= 2*ir.r.prior.DAY
    with pytest.raises(ValueError, match="FRESH_HALF_OVERLAP"):
        ir.metrics.evaluate(*args, strict=True, later_half=True)


def test_second_issue_is_new_clock_and_unknown_first_is_excluded():
    issue = (1 + np.arange(5)) * ir.turns.BAR
    z = dict(seen=np.ones((5, 12), bool), first=np.array([[1, 2], [0, 1], [1, 1], [2, 1], [0, 0]]),
             state=np.array([3, 2, 5, 4, 0]))
    gap = np.array([1., -1., 1., 0., 1.])
    d = ir.linked_record(issue, z, np.column_stack([gap, gap]), dict(valid=np.ones(5, bool), net=gap))
    idx, _, events = ir.turns.samples(dict(d, net=d["control"]))
    assert idx[0] == 1 and events["turns"][1][0].all()
    assert d["known"].tolist() == [True, True, False, True, False]
    assert not events["first"][1][3].any()
    assert not events["turns"][0][1]


def test_bound_role():
    assert ir.r.run.ROLES["iread"] == "M5_FIRST_PASSAGE_IREAD_20261225_001"
    assert ir.r.recipe("iread") == ir.recipe()
    assert ir.r.run.limits("iread") == ir.r.run.limits("h1read")
    assert ir.recipe()["width"] == len(ir.direct.column_names())



def test_exact_checkpoint_writer_and_reader(tmp_path):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(270, 8))
    y = (x[:, 4] > 0).astype(int)
    ck, _ = ir.fit(x, y)
    payload = {ir.tag_for(year, arm) + k: v
               for year in ir.YEARS for arm in ir.metrics.ARMS for k, v in ck.items()}
    p = dict(output_root=str(tmp_path), output_names=[ir.r.INDICATOR_CK])
    item = ir.a.save(p, ir.r.INDICATOR_CK, payload)
    saved = ir.a.load_named(item["arrays"], {}, tuple(payload))
    assert len(saved) == 24 and ir.w.digest(saved) == ir.w.digest(payload)
    tag = ir.tag_for("2024", "control")
    restored = {k.removeprefix(tag): v for k, v in saved.items() if k.startswith(tag)}
    assert np.array_equal(ir.predict(x, restored), ir.predict(x, ck))



def test_coverage_uses_actual_weights_across_all_clocks():
    names = ir.direct.column_names()
    beta = np.ones(len(names))
    j = names.index("signal:ctx_cont.XAU_USD_logret_1D")
    beta[j] = 0
    cover = ir.direct.coefficient_coverage(beta, {"one_day": j})
    assert not cover["d1_nonzero"] and cover["inactive"] == [names[j]]
    assert len(cover["nonzero"]) == 8
    assert sum(sum(v.values()) for v in cover["nonzero"].values()) == len(names)-1


def test_daily_coverage_preserves_column_order_after_json_roundtrip():
    names = ir.direct.column_names()
    cols = {k: names.index("signal:ctx_cont." + k)
            for k in ("XAU_USD_logret_1D", "XAU_USD_logret_5D", "XAU_USD_logret_20D")}
    restored = json.loads(json.dumps(cols, sort_keys=True))
    assert list(cols) != list(restored)
    beta = np.ones(len(names))
    assert ir.direct.coefficient_coverage(beta, restored)["d1_nonzero"] == list(cols)
