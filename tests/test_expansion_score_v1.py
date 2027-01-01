"""The scores of phase 1D against slow counts and scikit-learn, how often the intervals hold what they should, and how often noise is called a lift. Invented rows only."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_pinball_loss, roc_auc_score

from gx1.studies import expansion_score_v1 as s

FIRST = ("2021-01-04", "2022-01-03", "2025-01-06")  # the first Monday of each epoch here
OLD = ("2010-01-04", *FIRST)


def market(rng, many=(30, 30, 30), a_week=40, first=FIRST, wide=0.7):
    """Rows with a true log odds that has a part of its own for each week."""
    parts = []
    for day, n in zip(first, many):
        monday = np.repeat(pd.Timestamp(day) + pd.to_timedelta(7 * np.arange(n), unit="D"), a_week)
        time = pd.DatetimeIndex(monday).tz_localize("UTC") + pd.to_timedelta(np.tile(30 * np.arange(a_week), n), unit="min")
        parts.append(pd.DataFrame(dict(time=time, week=monday, truth=-1.8 + np.repeat(rng.normal(0, wide, n), a_week) + rng.normal(0, 1, n * a_week))))
    t = pd.concat(parts, ignore_index=True)
    far = rng.random(len(t))
    t["clean"] = (rng.random(len(t)) < expit(t.truth)).astype(float)
    t["dominant"] = np.where((t.clean > 0) | (far < 0.2), 1.5 + far, far)
    t["opposite"] = np.where(t.clean > 0, 0.1, 0.8 * far)
    t["size"] = t.dominant + t.opposite
    t["bars"], t["year"] = 12, t.time.dt.year
    t["epoch"] = np.select([t.year < 2011, t.year <= 2021, t.year <= 2024], [-1, 0, 1], 2)
    return t


def everywhere(t):
    return {"ALL60": np.ones(len(t), bool)}


def noisy(rng, t, size):
    return expit(t.truth.to_numpy() + rng.normal(0, size, len(t)))


def by_luck(chance, share, rng, tries=4000):
    """The top share when ties are put in order by luck, many times over. Whole numbers of places only."""
    places, got = round(share * len(chance)), np.zeros(len(chance))
    for _ in range(tries):
        got[np.lexsort((rng.random(len(chance)), -chance))[:places]] += 1
    return got / tries


# From raw scores to chances


@pytest.mark.parametrize("middle, wide", [(0, 1), (-3, 0.2), (40, 9), (0, 1e-3)])
def test_the_line_is_the_one_scikit_learn_finds(middle, wide):
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1, 3000)
    y = (rng.random(3000) < expit(0.8 * z - 2)).astype(float)
    a, b = s.line(middle + wide * z, y)
    its = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000).fit(z[:, None], y)
    assert np.allclose([a + b * middle, b * wide], [its.intercept_[0], its.coef_[0, 0]], atol=1e-4)


def test_a_line_where_there_is_little_to_learn():
    a, b = s.line(np.full(8, 0.3), np.array([1.0, 0, 0, 0, 0, 0, 0, 1]))
    assert b == 0 and np.isclose(expit(a), 0.25)
    assert np.isnan(s.line(np.arange(4.0), np.ones(4))).all() and np.isnan(s.line(np.zeros(0), np.zeros(0))).all()
    a, b = s.line(np.arange(20.0), (np.arange(20) > 9).astype(float))  # nothing between the two kinds: as steep as it gets, but a number
    assert np.isfinite([a, b]).all() and b > 1
    for apart in (1.0, 50.0):
        for odd in (0, 1):  # and with one row on the wrong side
            score, y = np.r_[np.zeros(50), np.full(50, apart)], np.r_[np.zeros(50), np.ones(50)]
            y[:odd] = 1
            assert np.isfinite(s.line(score, y)).all()


def test_a_chance_is_learned_on_the_three_years_before_and_on_nothing_later():
    rng = np.random.default_rng(2)
    year = np.repeat(np.arange(2009, 2017), 400)
    score = rng.normal(-1, 1, len(year)).astype(np.float32)
    clean = (rng.random(len(year)) < expit(0.5 * score - 1)).astype(float)
    score[5::50] = np.nan
    got = s.calibrated(score, clean, year, 2010)
    assert np.isnan(got[year == 2009]).all() and (np.isnan(got) == (np.isnan(score) | (year == 2009))).all()
    assert np.allclose(got[year == 2010], expit(score[year == 2010].astype(float)), equal_nan=True)
    for y in range(2011, 2017):
        past, now = (year >= max(2010, y - 3)) & (year < y) & np.isfinite(score), (year == y) & np.isfinite(score)
        its = LogisticRegression(C=np.inf, tol=1e-10).fit(score[past, None].astype(float), clean[past])
        assert np.allclose(got[now], its.predict_proba(score[now, None].astype(float))[:, 1], atol=1e-4)
        other = np.where(year >= y, 1 - clean, clean)
        assert np.array_equal(s.calibrated(score, other, year, 2010)[year <= y], got[year <= y], equal_nan=True)


def test_a_year_after_one_with_no_clean_row_keeps_its_raw_score():
    year, score = np.repeat([2010, 2011], 5), np.linspace(-3, 1, 10)
    assert np.allclose(s.calibrated(score, np.zeros(10), year, 2010), expit(score))


def test_a_score_without_end_is_refused():
    with pytest.raises(ValueError, match="SCORE_WITHOUT_END"):
        s.calibrated([0.0, -np.inf], [0, 1], [2010, 2010], 2010)


def test_a_quantile_is_moved_by_its_own_misses_of_the_years_before():
    rng = np.random.default_rng(3)
    year = np.repeat(np.arange(2010, 2016), 300)
    size = rng.normal(0.3, 0.5, len(year))
    q = np.stack([rng.normal(0, 0.1, len(year)) + k for k in (0, 0.2, 0.9)], 1).astype(np.float32)
    q[7::90] = np.nan
    got = s.shifted(q, size, year)
    told = np.isfinite(q).all(1)
    assert np.allclose(got[year == 2010], q[year == 2010], equal_nan=True) and np.isnan(got[~told]).all()
    for y in range(2011, 2016):
        past, now = told & (year < y) & (year >= y - 3), told & (year == y)
        for k, level in enumerate((0.5, 0.75, 0.9)):
            move = np.percentile(size[past] - q[past, k].astype(float), 100 * level)
            assert np.allclose(got[now, k], q[now, k] + move, atol=1e-6)
            assert np.isclose((size[past] < q[past, k] + move).mean(), level, atol=0.005)
        assert np.array_equal(s.shifted(q, np.where(year >= y, 9.0, size), year)[year <= y], got[year <= y], equal_nan=True)


# One sample


@pytest.mark.parametrize("ties", [False, True])
def test_auc_is_that_of_scikit_learn(ties):
    rng = np.random.default_rng(4)
    score, y, weight = rng.normal(0, 1, 500), rng.random(500) < 0.2, rng.integers(0, 4, 500)
    score = np.round(score) if ties else score
    assert np.isclose(s.auc(score, y), roc_auc_score(y, score)) and np.isclose(s.auc(score, y, weight), roc_auc_score(y, score, sample_weight=weight))
    assert s.auc(np.zeros(9), np.arange(9) < 3) == 0.5 and np.isnan(s.auc(score, np.zeros(500)))


def test_a_row_with_no_forecast_is_not_taken_for_the_best_or_the_worst():
    for told in (lambda c: s.auc(c, [1, 0, 0]), s.tenths):
        with pytest.raises(ValueError, match="NO_SCORE"):
            told(np.array([np.nan, 1.0, 2.0]))


def test_the_top_shares_its_last_places_evenly():
    assert np.allclose(s.top([5, 4, 4, 4, 1, 1, 1, 1, 1, 1], 0.2), [1, 1 / 3, 1 / 3, 1 / 3, 0, 0, 0, 0, 0, 0])
    assert np.allclose(s.top(np.zeros(40), 0.1), 0.1)  # a table that says the same of every row has no favourites
    assert np.allclose(s.top([1, 2, 3, 4, 5], 0.3), [0, 0, 0, 0.5, 1])  # one place and a half
    rng = np.random.default_rng(5)
    chance = rng.integers(0, 6, 60) / 10
    for share in (0.1, 0.2, 0.5):
        got = s.top(chance, share)
        assert np.isclose(got.sum(), share * 60) and np.allclose(got, by_luck(chance, share, rng), atol=0.04)
        turn = rng.permutation(60)
        assert np.allclose(s.top(chance[turn], share), got[turn])


def test_the_top_is_taken_in_each_epoch_by_itself():
    rng = np.random.default_rng(6)
    epoch = np.repeat([-1, 0, 1, 2], 50)
    chance = rng.random(200) + epoch  # the last epoch would take all places
    chance[3] = np.nan
    got = s.top(chance, 0.2, epoch)
    assert np.isclose([got[epoch == e].sum() for e in (-1, 0, 1, 2)], [9.8, 10, 10, 10]).all() and got[3] == 0
    assert np.allclose(got[epoch == 1], s.top(chance[epoch == 1], 0.2))


def test_the_live_limit_is_that_of_the_year_before():
    rng = np.random.default_rng(7)
    year = np.repeat([2010, 2011, 2012, 2014], 100)
    chance = rng.random(400) * (1 + (year == 2011))
    got = s.top_before(chance, year, 0.1)
    assert np.isnan(got[(year == 2010) | (year == 2014)]).all()  # 2013 is not there
    for y in (2011, 2012):
        limit = np.sort(chance[year == y - 1])[-10]
        assert np.array_equal(got[year == y], (chance[year == y] >= limit).astype(float))
    assert got[year == 2011].sum() > 10 > got[year == 2012].sum()
    later = np.where(year >= 2012, 0.0, chance)
    assert np.array_equal(s.top_before(later, year, 0.1)[year < 2012], got[year < 2012], equal_nan=True)


def test_the_live_limit_with_ties_and_holes():
    year = np.repeat([2010, 2011], 10)
    chance = np.r_[0.9, np.full(4, 0.5), np.full(5, 0.1), 0.95, 0.5, 0.5, np.full(6, 0.1), np.nan]
    got = s.top_before(chance, year, 0.3)[10:]  # of the four at 0.5 two had a place
    assert np.allclose(got[:-1], [1, 0.5, 0.5, 0, 0, 0, 0, 0, 0]) and np.isnan(got[-1])


def test_ten_groups_of_the_same_size():
    rng = np.random.default_rng(8)
    for chance in (rng.random(200), rng.integers(0, 4, 137) / 4, np.zeros(33)):
        got = s.tenths(chance)
        assert np.allclose(got.sum(0), 1) and np.allclose(got.sum(1), len(chance) / 10) and (got >= 0).all()
        assert np.allclose(got[-1], s.top(chance, 0.1)) and np.allclose(got[-2:].sum(0), s.top(chance, 0.2))
    chance = rng.random(200)
    assert np.array_equal(s.tenths(chance).argmax(0), np.argsort(np.argsort(chance)) // 20)


def test_pinball_is_that_of_scikit_learn():
    rng = np.random.default_rng(9)
    size, q = rng.normal(0, 1, 300), rng.normal(0, 1, (300, 3))
    assert np.allclose(s.pinball(q, size).mean(0), [mean_pinball_loss(size, q[:, k], alpha=a) for k, a in enumerate((0.5, 0.75, 0.9))])


# Weeks drawn again


def test_the_weeks_of_an_epoch_are_drawn_whole():
    t = market(np.random.default_rng(10), (5, 7, 4))
    got = s.weeks(t.week, t.epoch, 50, 3)
    for e, (number, many) in enumerate(got):
        assert many.shape == (51, (5, 7, 4)[e]) and (many.sum(1) == many.shape[1]).all() and (many[0] == 1).all()
        assert ((number >= 0) == (t.epoch == e)).all() and t[t.epoch == e].groupby("week").ngroup().tolist() == number[t.epoch == e].tolist()
    again = s.weeks(t.week, t.epoch, 50, 3)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(got, again)) and not np.array_equal(got[0][1], s.weeks(t.week, t.epoch, 50, 4)[0][1])


@pytest.mark.parametrize("ties", [False, True])
def test_each_draw_is_what_the_rows_give_when_they_stand_there_that_often(ties):
    rng = np.random.default_rng(11)
    week, chance, clean = np.sort(rng.integers(0, 12, 300)), rng.random(300), (rng.random(300) < 0.3).astype(float)
    chance = np.round(chance, 1) if ties else chance
    many = np.vstack([np.ones((1, 12), int), rng.multinomial(12, np.full(12, 1 / 12), 40)])
    got, mean, heavy = s.walked(chance, clean, week, many), s.means(chance, np.ones(300), week, many), s.means(clean, chance, week, many)
    for d, w in enumerate(many):
        row = np.repeat(np.arange(300), w[week])
        c, y = chance[row], clean[row]
        assert np.allclose(got[d], [roc_auc_score(y, c), y @ s.top(c, 0.1) / (0.1 * len(y)), y @ s.top(c, 0.2) / (0.2 * len(y))])
        assert np.isclose(mean[d], c.mean()) and np.isclose(heavy[d], (c * y).sum() / c.sum())


@pytest.mark.parametrize("weeks, a_week, off", [(78, 30, 0.01), (40, 3, 0.15)])  # the last is about as few rows as there are releases in the newest epoch
def test_the_interval_of_the_slope_is_that_of_whole_new_fits(weeks, a_week, off):
    rng = np.random.default_rng(26)
    t = market(rng, (weeks,), a_week, FIRST[:1])
    number, many = s.weeks(t.week, np.zeros(len(t)), 400)[0]
    chance, y, whole = expit(0.6 * logit(noisy(rng, t, 0.5)) - 0.4), t.clean.to_numpy(), []
    got = s.slopes(chance, y, number, many)
    for w in many:
        its = LogisticRegression(C=np.inf, tol=1e-10).fit(logit(chance)[:, None], y, sample_weight=w[number])
        whole.append([its.coef_[0, 0], its.intercept_[0]])
    assert np.allclose([got["slope"][0], got["intercept"][0]], whole[0], atol=1e-4)
    for x, full in zip((got["slope"], got["intercept"]), np.array(whole).T):
        low, high = s.span(full[1:])
        assert np.abs(np.subtract(s.span(x[1:]), (low, high))).max() < off * (high - low)
    flat = s.slopes(np.full(len(t), 0.2), y, number, many)
    assert flat["slope"][0] == 0 and np.isclose(expit(flat["intercept"][0]), y.mean()) and np.isnan(flat["slope"][1:]).all()


def test_an_interval_holds_the_truth_about_as_often_as_it_says():
    rng = np.random.default_rng(12)

    def sample(*weeks):
        t = market(rng, weeks, 30, FIRST[:1] * len(weeks))
        return t.week.to_numpy(), t.clean.to_numpy(), noisy(rng, t, 0.5), noisy(rng, t, 1.5)

    def numbers(week, clean, one, two, many):
        a, b = s.walked(one, clean, week, many), s.walked(two, clean, week, many)
        brier = s.means((two - clean) ** 2 - (one - clean) ** 2, np.ones(len(clean)), week, many)
        return np.c_[a[:, :2], a[:, :2] - b[:, :2], brier, s.slopes(two, clean, week, many)["slope"]].T

    week, *rest = sample(*[1000] * 20)
    truth = numbers(np.zeros(len(week), int), *rest, np.ones((1, 1), int))[:, 0]
    held = []
    for i in range(300):
        week, *rest = sample(78)  # as many weeks as there are from January 2025 on
        number, many = s.weeks(week, np.zeros(len(week)), 400, i)[0]
        held.append([low <= v <= high for v, (low, high) in zip(truth, (s.span(x[1:]) for x in numbers(number, *rest, many)))])
    share = np.mean(held, 0)
    assert (share > 0.90).all() and (share < 0.985).all(), share


# Models side by side


def test_the_page_says_what_scikit_learn_says():
    rng = np.random.default_rng(13)
    t = market(rng, (12, 30, 20, 15), first=OLD)
    some = {"ALL60": np.ones(len(t), bool), "HALF": rng.random(len(t)) < 0.5}
    chance = {"CLOCK": noisy(rng, t, 2).astype(np.float32), "TABLE": np.round(noisy(rng, t, 1), 1), "FULL": noisy(rng, t, 0.3)}
    page = s.page(s.judged(t, chance, some, 60)).set_index(["set", "epoch", "model"])
    assert len(page) == 2 * 3 * 3
    for (name, epoch, model), p in page.iterrows():
        at = some[name] & (t.epoch == s.EPOCHS.index(epoch)).to_numpy()
        c, y, n = chance[model][at].astype(float), t.clean.to_numpy()[at], at.sum()
        base, miss = y.mean(), brier_score_loss(y, c)
        assert (p.rows, p.lacking, p.clean, p.clean_weeks) == (n, 0, y.sum(), t[at & (t.clean > 0)].week.nunique())
        assert np.allclose([p.auc, p.brier, p.logloss, p["mean"], p.base, p.gap], [roc_auc_score(y, c), miss, log_loss(y, np.clip(c, 1e-6, 1 - 1e-6)), c.mean(), base, c.mean() - base])
        assert np.allclose([p.skill, p.skill_clock], [1 - miss / (base * (1 - base)), 1 - miss / brier_score_loss(y, chance["CLOCK"][at].astype(float))])
        assert np.allclose([p.top10, p.lift20], [y @ s.top(c, 0.1) / (0.1 * n), y @ s.top(c, 0.2) / (0.2 * n) / base])
        live = s.top_before(chance[model][some[name]], t.year.to_numpy()[some[name]], 0.2)[t.epoch[some[name]] == s.EPOCHS.index(epoch)]
        ok = np.isfinite(live)
        if ok.any():
            assert np.isclose(p.live20, live[ok] @ y[ok] / live[ok].sum()) and np.isclose(p.called20, live[ok].mean()) and np.isclose(p.live_lift20, p.live20 / base)
        else:
            assert np.isnan(p.live20) and np.isnan(p.called20)
        its = LogisticRegression(C=np.inf, tol=1e-10).fit(logit(np.clip(c, 1e-6, 1 - 1e-6))[:, None], y)
        assert np.allclose([p.intercept, p.slope], [its.intercept_[0], its.coef_[0, 0]], atol=1e-3)
        assert p.slope_low < p.slope < p.slope_high and p.auc_low < p.auc < p.auc_high and p.top10_low <= p.top10 <= p.top10_high
    # the years here are 2010, 2021, 2022 and 2025: only 2022 has one before it
    assert page.live10.notna().groupby("epoch").all().to_dict() == {"2011-2021": False, "2022-2024": True, "2025-2026H1": False}


def test_the_live_lift_is_over_the_base_rate_of_the_same_years():
    rng = np.random.default_rng(27)
    t = market(rng, (30, 30), first=("2022-01-03", "2023-01-02"))
    t.loc[t.year == 2022, "clean"] = 0.0  # the first year has none, and no year before it
    page = s.page(s.judged(t, {"FULL": rng.random(len(t))}, everywhere(t), 20)).set_index("epoch").loc["2022-2024"]
    after = (t.year == 2023).to_numpy()
    assert np.isclose(page.base, t.clean[after].mean() / 2) and np.isclose(page.live_lift10, page.live10 / t.clean[after].mean())


def test_no_warning_when_few_clean_rows_leave_draws_without_an_answer():
    t = market(np.random.default_rng(28), (12,), 6, FIRST[:1])
    t["clean"] = (np.arange(len(t)) == 7).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        page = s.page(s.judged(t, {"FULL": np.linspace(0.1, 0.3, len(t))}, everywhere(t), 50))
    assert page.rows[0] == 72 and page.clean[0] == 1 and np.isfinite(page.slope[0])


def test_the_mean_distance_in_ten_groups():
    t = market(np.random.default_rng(14), (10,), 50, FIRST[:1])
    chance = np.random.default_rng(15).random(500)
    got = s.page(s.judged(t, {"ONE": chance}, everywhere(t), 5)).ece[0]
    order = np.argsort(chance)
    assert np.isclose(got, np.mean([abs(chance[k].mean() - t.clean.to_numpy()[k].mean()) for k in order.reshape(10, 50)]))


def test_what_comes_in_another_epoch_or_set_changes_nothing():
    rng = np.random.default_rng(16)
    t = market(rng)
    chance, other = {"CLOCK": noisy(rng, t, 2), "FULL": noisy(rng, t, 0.5)}, t.copy()
    other.loc[other.epoch == 2, "clean"] = 1 - other.clean
    one, two = (s.page(s.judged(x, chance, everywhere(t), 50)) for x in (t, other))
    early = one.epoch != s.EPOCHS[2]
    pd.testing.assert_frame_equal(one[early], two[early])
    more = s.page(s.judged(t, chance, {"HALF": np.arange(len(t)) % 2 == 0, **everywhere(t)}, 50))
    pd.testing.assert_frame_equal(more[more.set == "ALL60"].reset_index(drop=True), one)


def test_a_row_counts_only_when_every_model_has_a_chance():
    rng = np.random.default_rng(17)
    t = market(rng)
    hole = (t.week < "2021-02-15").to_numpy()
    full, net = noisy(rng, t, 0.5), noisy(rng, t, 0.5)
    page = s.page(s.judged(t, {"FULL": full, "NET": np.where(hole, np.nan, net)}, everywhere(t), 20))
    first = page[page.epoch == s.EPOCHS[0]]
    assert (first.lacking == hole.sum()).all() and (first.rows == (t.epoch == 0).sum() - hole.sum()).all() and (page[page.epoch != s.EPOCHS[0]].lacking == 0).all()
    at = (t.epoch == 0).to_numpy() & ~hole
    assert np.isclose(first[first.model == "FULL"].auc.iloc[0], roc_auc_score(t.clean[at], full[at])) and page.skill_clock.isna().all()
    with pytest.raises(ValueError, match="NOT_A_CHANCE"):
        s.judged(t, {"FULL": logit(full)}, everywhere(t), 20)


def test_an_epoch_with_no_row_and_one_with_no_clean_row():
    rng = np.random.default_rng(18)
    t = market(rng, (20, 20), first=FIRST[:2])
    t.loc[t.epoch == 1, "clean"] = 0.0
    chance = {"CLOCK": noisy(rng, t, 2), "FULL": noisy(rng, t, 0.5)}
    drawn = s.judged(t, chance, everywhere(t), 30)
    page = s.page(drawn).set_index(["epoch", "model"])
    empty, none = page.loc[("2025-2026H1", "FULL")], page.loc[("2022-2024", "FULL")]
    assert empty.rows == 0 and empty.drop(["set", "rows", "lacking", "clean", "clean_weeks", "ece"]).isna().all()
    assert none.rows == 800 and np.isnan(none.auc) and none.top10 == 0 and np.isfinite(none.brier) and np.isnan(none.lift10)
    t2 = s.against("FULL", "CLOCK", drawn)
    assert (t2[t2.epoch != "2011-2021"].side == 0).all() and (t2.verdict == 0).all()
    sizes = s.sized(t, {"CLOCK": np.zeros((len(t), 3))}, everywhere(t), 30)
    assert s.page(sizes).pinball.isna().tolist() == [False, False, True]
    assert s.reliability(t, chance, everywhere(t), 30).epoch.nunique() == 2 and len(s.inside_large(t, chance, 30)) == 6
    made = s.makeup(chance["FULL"], t, 0.1)
    assert made[made.epoch == "2025-2026H1"][["CLEAN", "BOTH_WAYS", "CHOP", "QUIET"]].isna().all(axis=None)


def test_plus_is_better_and_the_two_sides_mirror_each_other():
    rng = np.random.default_rng(19)
    t = market(rng, (60, 60, 60))
    drawn = s.judged(t, {"CLOCK": noisy(rng, t, 3), "FULL": noisy(rng, t, 0.3)}, everywhere(t), 200)
    good, bad = s.against("FULL", "CLOCK", drawn), s.against("CLOCK", "FULL", drawn)
    assert (good.verdict == s.LIFT).all() and (bad.verdict == s.WORSE).all() and (good[~good.number.str.startswith("live")].side == 1).all()
    assert np.allclose(good.gap, -bad.gap, equal_nan=True) and np.allclose(good.low, -bad.high, equal_nan=True) and (good.side == -bad.side).all()
    page = s.page(drawn).set_index(["epoch", "model"])
    for g in good[good.number.isin(["auc", "brier", "logloss", "top10"])].itertuples():
        assert np.isclose(abs(g.gap), abs(page.loc[(g.epoch, "FULL"), g.number] - page.loc[(g.epoch, "CLOCK"), g.number])) and g.low < g.gap < g.high
    same = s.against("FULL", "FULL", drawn)
    assert (same.side == 0).all() and (same.verdict == 0).all()


def test_a_verdict_needs_both_numbers_in_both_new_epochs():
    def drawn(auc, brier, enough=(True, True, True)):
        ones = np.ones((1, 21))
        return s.Drawn(("A", "B"), {("X", e): {"auc": np.r_[a * ones, 0 * ones], "brier": np.r_[-b * ones, 0 * ones], "top10": np.r_[-ones, 0 * ones]} for e, a, b in zip(s.EPOCHS, auc, brier)}, {}, {("X", e): k for e, k in zip(s.EPOCHS, enough)})

    def verdict(*a):
        return s.against("A", "B", drawn(*a)).verdict.unique().tolist()

    assert verdict((0, 1, 1), (-1, 1, 1)) == [1] and verdict((1, -1, -1), (1, -1, -1)) == [-1]
    for auc, brier in (((1, 1, 0), (1, 1, 1)), ((1, 1, 1), (1, 0, 1)), ((1, 1, 1), (1, 1, -1)), ((1, -1, 1), (1, -1, 1))):
        assert verdict(auc, brier) == [0]
    assert verdict((1, 1, 1), (1, 1, 1), (True, True, False)) == [0]


def test_noise_is_hardly_ever_called_a_lift():
    rng, verdicts, sides = np.random.default_rng(20), [], []
    for i in range(200):
        t = market(rng, (4, 40, 40), 20)
        got = s.against("ONE", "TWO", s.judged(t, {"ONE": noisy(rng, t, 1), "TWO": noisy(rng, t, 1)}, everywhere(t), 250, i))
        verdicts.append(got.verdict.iloc[0])
        sides.append(got[got.number.isin(["auc", "brier"]) & (got.epoch != s.EPOCHS[0])].side.to_numpy())
    assert np.mean(np.array(verdicts) != 0) <= 0.01 and 0.02 < np.mean(np.array(sides) != 0) < 0.09, (np.mean(np.array(verdicts) != 0), np.mean(np.array(sides) != 0))


def test_which_rows_each_table_is_about():
    time = pd.date_range("2024-03-04", "2024-03-16", freq="5min", tz="UTC")  # the US clock changes on the 10th, the European does not
    time = time[np.isin(time.minute, (0, 5, 30, 35))]
    t = pd.DataFrame(dict(time=time, bars=np.where(time.minute % 30 == 0, 12, 11)))
    releases = pd.DatetimeIndex(["2024-03-08 13:30", "2024-03-11 16:30", "2024-03-12 12:30", "2024-03-13 18:00", "2024-03-14 12:30"], tz="UTC").as_unit("s")  # the second is at no slot: the Fed in 2012
    got = s.sets(t, releases)
    clock = {k: set(time[v].tz_convert("America/New_York").strftime("%H:%M")) for k, v in got.items()}
    assert set(time[got["RELEASE"]]) == set(releases) and set(time[got["AFTER5"]]) == set(releases + pd.Timedelta("5min"))
    assert [clock[k] for k in s.SLOTS] == [{"03:00"}, {"08:30"}, {"09:30"}, {"10:00"}, {"14:00"}]
    assert [int(got[k].sum()) for k in s.SLOTS] == [12, 12 - 3, 12, 12, 12] and not (got["NY_0830_NO_RELEASE"] & got["RELEASE"]).any()
    assert got["ALL60"].sum() == (t.bars == 12).sum() and not (got["ALL60"] & got["AFTER5"]).any()
    parts = np.sum([got[k] for k in ("RELEASE", "REST", *s.SLOTS)], 0)
    assert ((parts >= 1) == got["ALL60"]).all() and (parts[got["REST"]] == 1).all() and parts.max() == 2  # a Fed decision at 14:00 is in two


# Sizes


def test_the_sizes_are_scored_the_same_way():
    rng = np.random.default_rng(21)
    t = market(rng, (40, 40, 40))
    level = rng.normal(0, 0.5, len(t))
    t["size"] = np.exp(level + rng.normal(0, 0.4, len(t)))
    t.loc[5, "size"] = 0.0  # a window that never moved
    edge = np.array([0, 0.6745, 1.2816])
    sizes = {"CLOCK": np.tile(edge * np.hypot(0.5, 0.4), (len(t), 1)), "FULL": (level[:, None] + 0.4 * edge).astype(np.float32)}
    drawn = s.sized(t, sizes, everywhere(t), 200)
    page = s.page(drawn).set_index(["epoch", "model"])
    assert page.lacking.groupby("epoch").first().tolist() == [1, 0, 0]
    for (epoch, model), p in page.iterrows():
        at = ((t.epoch == s.EPOCHS.index(epoch)) & (t["size"] > 0)).to_numpy()
        size, q = np.log(t["size"][at]).to_numpy(), sizes[model][at].astype(float)
        loss = [mean_pinball_loss(size, q[:, k], alpha=a) for k, a in enumerate((0.5, 0.75, 0.9))]
        assert np.allclose([p.pinball50, p.pinball75, p.pinball90, p.pinball], [*loss, np.mean(loss)])
        assert np.allclose([p.under50, p.under75, p.under90], (size[:, None] < q).mean(0)) and np.allclose([p.under50, p.under75, p.under90], (0.5, 0.75, 0.9), atol=0.05)
    t2 = s.against("FULL", "CLOCK", drawn)
    assert (t2.verdict == s.LIFT).all() and (t2.gap > 0).all() and set(t2.number) == {"pinball", "pinball50", "pinball75", "pinball90"}
    assert (page.skill_clock.xs("FULL", level=1) > 0.15).all()


# What the top is made of


def test_what_was_promised_and_what_was_seen():
    rng = np.random.default_rng(22)
    t = market(rng, (20, 20, 20), 50)
    chance = noisy(rng, t, 0.5)
    got = s.reliability(t, {"FULL": chance}, everywhere(t), 100)
    assert len(got) == 30 and np.allclose(got.rows, 100) and (got.seen_low <= got.seen).all() and (got.seen <= got.seen_high).all()
    for e, name in enumerate(s.EPOCHS):
        at = np.flatnonzero(t.epoch == e)
        order = at[np.argsort(chance[at])].reshape(10, 100)
        assert np.allclose(got[got.epoch == name].promised, chance[order].mean(1)) and np.allclose(got[got.epoch == name].seen, t.clean.to_numpy()[order].mean(1))


def test_what_the_top_is_made_of():
    rng = np.random.default_rng(23)
    t = market(rng)
    chance = noisy(rng, t, 0.5)
    got = s.makeup(chance, t, 0.2).set_index(["part", "epoch"])
    assert np.allclose(got[["CLEAN", "BOTH_WAYS", "CHOP", "QUIET"]].sum(1), 1)
    for e, name in enumerate(s.EPOCHS):
        d = t[t.epoch == e]
        best = d.loc[pd.Series(chance, t.index)[d.index].nlargest(len(d) // 5).index]
        for part, x in (("TOP", best), ("ALL", d)):
            far = x.dominant >= 1.5
            assert got.rows[part, name] == len(x)
            assert np.allclose(got.loc[(part, name), ["CLEAN", "BOTH_WAYS", "CHOP", "QUIET"]].astype(float), [x.clean.mean(), (far & (x.clean == 0)).mean(), (~far & (x.opposite >= 0.5)).mean(), (~far & (x.opposite < 0.5)).mean()])


def test_clean_among_the_large_only():
    rng = np.random.default_rng(24)
    t = market(rng)
    large_only = expit(3 * (t.dominant.to_numpy() >= 1.5) - 2 + rng.normal(0, 0.1, len(t)))  # knows large from small, nothing of clean
    t["bars"] = np.where(np.arange(len(t)) % 5 == 0, 11, 12)  # the short windows are left out
    got = s.inside_large(t, {"FULL": noisy(rng, t, 0.3), "LARGE": large_only}, 200).set_index(["model", "epoch"])
    for e, name in enumerate(s.EPOCHS):
        far = ((t.epoch == e) & (t.dominant >= 1.5) & (t.bars == 12)).to_numpy()
        assert got.rows["LARGE", name] == far.sum() and np.isclose(got.auc["LARGE", name], roc_auc_score(t.clean[far], large_only[far]))
        assert abs(got.auc["LARGE", name] - 0.5) < 0.08 and got.auc_low["FULL", name] > 0.6


def test_weeks_in_a_row_are_drawn_together_and_then_months_that_hang_together_are_not_taken_for_many_cases():
    rng = np.random.default_rng(31)
    t = market(rng, (21, 20, 12))
    for (number, many), (plain, one) in zip(s.weeks(t.week, t.epoch, 300, 3, 8), s.weeks(t.week, t.epoch, 300, 3)):
        n = many.shape[1]
        assert np.array_equal(number, plain) and many.shape == one.shape and len(many) == 301 and (many[0] == 1).all()
        assert all((many[:, k] == many[:, k // 8 * 8]).all() for k in range(n)) and (many[:, ::8].sum(1) == -(-n // 8)).all()
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(s.weeks(t.week, t.epoch, 50, 3, 1), s.weeks(t.week, t.epoch, 50, 3)))
    wide = []
    for block in (1, 8):  # a mood that lasts eight weeks
        number, many = s.weeks(np.repeat(np.arange(160), 5), np.zeros(800), 2000, 3, block)[0]
        wide.append(np.diff(s.span(s.means(np.repeat(np.random.default_rng(1).normal(size=20), 40), np.ones(800), number, many)[1:]))[0])
    assert 2 < wide[1] / wide[0] < 3.5  # the root of eight


def test_against_the_coin():
    rng = np.random.default_rng(25)
    t = market(rng, (60, 60, 60))
    truth = expit(t.truth.to_numpy())
    weight = s.top(np.round(noisy(rng, t, 0.5), 2), 0.2, t.epoch)
    assert ((weight > 0) & (weight < 1)).any()  # rows at the limit count in part
    fair, short = (s.against_coin(weight, t.clean, c, t.week, t.epoch, 400) for c in (truth, 0.5 * truth))
    for e, name in enumerate(s.EPOCHS):
        on = (t.epoch == e).to_numpy()
        seen, coin = (float(weight[on] @ v[on] / weight[on].sum()) for v in (t.clean.to_numpy(), truth))
        assert np.allclose(fair.loc[fair.epoch == name, ["rows", "seen", "coin", "gap"]], [[0.2 * on.sum(), seen, coin, seen - coin]])
    assert (fair.side == 0).all() and (short.side == 1).all() and (short.low < short.gap).all() and (short.gap < short.high).all()
    np.testing.assert_allclose(short.beyond, [short.gap[e] - float((t.clean - 0.5 * truth)[t.epoch == e].mean()) for e in range(3)], atol=1e-12)  # cleaner than the coin is no news when every hour is
    odd = np.arange(len(t)) % 2.0
    np.testing.assert_allclose(s.against_coin(weight, t.clean, truth, t.week, t.epoch, 50, every=odd).beyond, [fair.gap[e] - float((t.clean - truth)[(t.epoch == e) & (odd > 0)].mean()) for e in range(3)], atol=1e-12)
    assert (short.beyond_side == np.sign(short.beyond_low) * (np.sign(short.beyond_low) == np.sign(short.beyond_high))).all()
    assert (short.beyond_low < short.beyond).all() and (short.beyond < short.beyond_high).all()
    few = s.against_coin(weight * (t.week < "2021-02-01"), t.clean, 0 * truth, t.week, t.epoch, 50)
    assert (few.side == 0).all() and few.seen.isna().tolist() == [False, True, True]
