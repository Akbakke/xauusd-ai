"""The regime model against planted regimes and against a count of every path, and that it never looks ahead."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from gx1.models import regime_hmm as hmm

MIDDLE, SPREAD = np.array([-0.6, 0.0, 0.7]), np.array([0.3, 0.25, 0.4])
MOVE = np.array([[0.97, 0.02, 0.01], [0.02, 0.96, 0.02], [0.01, 0.04, 0.95]])


def planted(n, seed=0, middle=MIDDLE, spread=SPREAD, move=MOVE):
    """Hours with a known state, by a slow walk."""
    rng = np.random.default_rng(seed)
    dice, noise, state = rng.random(n), rng.standard_normal(n), np.zeros(n, int)
    upto = move.cumsum(1)
    for i in range(1, n):
        state[i] = min(np.searchsorted(upto[state[i - 1]], dice[i], "right"), len(middle) - 1)
    return middle[state] + spread[state] * noise, state


def holes(x, share, seed=1):
    return np.where(np.random.default_rng(seed).random(len(x)) < share, np.nan, x)


def some_regimes(states, seed):
    rng = np.random.default_rng(seed)
    return hmm.Regimes(rng.dirichlet(np.ones(states)), rng.dirichlet(np.ones(states), states), np.sort(rng.normal(size=states)), rng.uniform(0.3, 1.2, states), np.zeros(1))


def every_path(x, r):
    """Log likelihood of each path of states together with the hours, one row for each path. Nothing clever: this is the meaning of the model."""
    paths = np.array(list(product(range(len(r.start)), repeat=len(x))))
    score = np.log(r.start[paths[:, 0]])
    for i, v in enumerate(x):
        if i:
            score = score + np.log(r.move[paths[:, i - 1], paths[:, i]])
        if np.isfinite(v):
            score = score - 0.5 * ((v - r.middle[paths[:, i]]) / r.spread[paths[:, i]]) ** 2 - np.log(r.spread[paths[:, i]] * np.sqrt(2 * np.pi))
    return paths, score


def likelihood(x, r):
    """The log likelihood in log space all the way, one hour at a time."""
    said = np.where(np.isfinite(x)[:, None], -0.5 * ((x[:, None] - r.middle) / r.spread) ** 2 - np.log(r.spread * np.sqrt(2 * np.pi)), 0.0)
    now = np.log(r.start) + said[0]
    for i in range(1, len(x)):
        now = logsumexp(now[:, None] + np.log(r.move), axis=0) + said[i]
    return logsumexp(now)


def hours(x, first="2012-01-02 01:00"):
    return pd.DataFrame(dict(known=pd.date_range(first, periods=len(x), freq="h", tz="UTC"), x=x))


def same(a, b):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("start", "move", "middle", "spread", "loss"))


# Against a count of every path


@pytest.mark.parametrize("states, n, seed", [(1, 5, 0), (2, 9, 1), (3, 7, 2), (3, 7, 3), (4, 5, 4)])
def test_the_filter_is_the_share_of_all_paths_so_far(states, n, seed):
    r, x = some_regimes(states, seed), np.random.default_rng(seed + 50).normal(size=n)
    x[2] = np.nan
    got = hmm.filtered(x, r)
    for i in range(n):
        paths, score = every_path(x[: i + 1], r)
        want = [np.exp(logsumexp(score[paths[:, -1] == k]) - logsumexp(score)) for k in range(states)]
        assert np.allclose(got[i], want, atol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_one_round_of_learning_is_that_of_all_paths(seed, monkeypatch):
    """The new numbers are means over every path, each as likely as it is with the numbers of now."""
    monkeypatch.setattr(hmm, "FEWEST", 5)
    x = np.repeat([-1.5, 0.0, 1.5], (4, 2, 4)) + np.random.default_rng(seed).normal(0, 0.3, 10)  # enough hours about each state
    x[[0, 4]] = np.nan, np.inf
    begins, one = (hmm.learn(x, rounds=k) for k in (1, 2))
    assert len(begins.loss) == 1 and np.isclose(begins.loss[0], -likelihood(x, begins) / 8)
    paths, score = every_path(x, begins)
    share, heard = np.exp(score - logsumexp(score)), np.isfinite(x)
    of = lambda k: ((paths == k) * share[:, None]).sum(0)  # noqa: E731
    steps = np.array([[((paths[:, :-1] == j) & (paths[:, 1:] == k)).sum(1) @ share for k in range(3)] for j in range(3)])
    hour = np.array([of(k)[heard].sum() for k in range(3)])
    assert (steps.sum(1) > 1).all() and (hour > 1).all()
    middle = np.array([of(k)[heard] @ x[heard] for k in range(3)]) / hour
    spread = np.sqrt([of(k)[heard] @ (x[heard] - middle[k]) ** 2 / hour[k] for k in range(3)])
    order = np.argsort(middle)
    assert np.allclose(one.start, np.array([of(k)[0] for k in range(3)])[order], atol=1e-8)
    assert np.allclose(one.move, (steps / steps.sum(1, keepdims=True))[np.ix_(order, order)], atol=1e-8)
    assert np.allclose(one.middle, middle[order]) and np.allclose(one.spread, np.maximum(spread, 0.1 * x[heard].std())[order])


# Learning


def test_planted_regimes_are_found():
    x, state = planted(30_000)
    r = hmm.learn(holes(x, 0.05))
    assert np.abs(r.middle - MIDDLE).max() < 0.03 and np.abs(r.spread - SPREAD).max() < 0.02 and np.abs(r.move - MOVE).max() < 0.01
    assert len(r.loss) < 60
    fresh, hidden = planted(30_000, seed=9)
    assert (hmm.filtered(fresh, r).argmax(1) == hidden).mean() > 0.9
    ahead = (hmm.filtered(fresh, r) @ r.move)[:-1]
    for k in range(3):  # what is promised for the next hour comes as often as promised
        cut = np.quantile(ahead[:, k], (0.5, 0.8, 0.95))
        group = np.digitize(ahead[:, k], cut)
        for g in range(4):
            assert abs(ahead[group == g, k].mean() - (hidden[1:] == k)[group == g].mean()) < 0.03


def test_regimes_that_lie_over_each_other_are_found_from_how_long_they_last():
    middle, spread = np.array([-0.35, 0.0, 0.4]), np.array([0.4, 0.4, 0.45])
    move = np.array([[0.98, 0.015, 0.005], [0.01, 0.98, 0.01], [0.005, 0.02, 0.975]])
    x, _ = planted(60_000, 3, middle, spread, move)
    r = hmm.learn(x)
    assert np.abs(r.middle - middle).max() < 0.1 and np.abs(r.spread - spread).max() < 0.05 and (np.diag(r.move) > 0.93).all()


def rows_of_every_kind():
    rng = np.random.default_rng(5)
    yield "noise", rng.normal(size=4000)
    yield "noise with far tails", rng.standard_t(2, size=4000)
    yield "planted with holes", holes(planted(4000, 2)[0], 0.3)
    yield "two values", rng.integers(0, 2, 2000).astype(float)
    yield "one value", np.full(500, 0.3)
    yield "one hour far away", np.r_[rng.normal(size=300), 500.0, rng.normal(size=300)]
    yield "most are the same", np.where(rng.random(3000) < 0.9, 0.0, rng.normal(size=3000))
    yield "few", rng.normal(size=100)


@pytest.mark.parametrize("name, x", rows_of_every_kind(), ids=lambda v: v if isinstance(v, str) else "")
def test_the_likelihood_never_falls(name, x):
    r = hmm.learn(x)
    assert (np.diff(r.loss) < 1e-8).all() and 1 < len(r.loss) <= 60
    assert np.isclose(r.loss[-1], -likelihood(x, r) / np.isfinite(x).sum(), rtol=1e-9)
    assert (np.diff(r.middle) >= 0).all() and (r.spread >= 0.1 * np.nanstd(x) - 1e-12).all() and (r.spread > 0).all()
    assert np.allclose(r.move.sum(1), 1) and np.isclose(r.start.sum(), 1) and (r.move > 0).all()
    assert all(np.isfinite(getattr(r, k)).all() for k in ("start", "move", "middle", "spread", "loss"))


def test_learning_stops_when_little_is_won_and_at_the_last_round():
    x, _ = planted(5000, 4)
    long = hmm.learn(x, rounds=500)
    won = -np.diff(long.loss)
    assert len(long.loss) < 500 and won[-1] < hmm.ENOUGH and (won[:-1] >= hmm.ENOUGH).all()
    short = hmm.learn(x, rounds=3)
    assert np.array_equal(short.loss, long.loss[:3]) and np.isclose(short.loss[-1], -likelihood(x, short) / len(x))


def test_the_same_hours_give_the_same_numbers():
    x = holes(planted(5000, 6)[0], 0.1)
    assert same(hmm.learn(x), hmm.learn(pd.Series(x))) and same(hmm.learn(x), hmm.learn(np.where(np.isnan(x), -np.inf, x)))


def test_many_hours_and_hours_far_away_do_not_run_out_of_numbers():
    x = holes(planted(100_000, 7)[0], 0.05)
    x[[5, 50_000, 99_999]] = 400.0, -900.0, 1e6
    r = hmm.learn(np.where(np.abs(x) > 100, np.nan, x))
    chance = hmm.filtered(x, r)
    assert np.isfinite(r.loss).all() and np.isfinite(chance).all() and np.allclose(chance.sum(1), 1) and (chance >= 0).all()


def test_too_few_hours_are_refused():
    for x in (np.full(5000, np.nan), np.r_[np.full(900, np.nan), np.arange(hmm.FEWEST - 1.0)]):
        with pytest.raises(ValueError, match="TOO_FEW_HOURS"):
            hmm.learn(x)


# Nothing looks ahead


def test_later_hours_never_change_the_filter():
    x = holes(planted(3000, 8)[0], 0.1)
    r, rng = hmm.learn(x), np.random.default_rng(0)
    whole = hmm.filtered(x, r)
    for n in rng.integers(0, 2999, 30):
        other = x.copy()
        other[n + 1:] = rng.normal(3, 2, 2999 - n)
        assert np.array_equal(hmm.filtered(other, r)[: n + 1], whole[: n + 1]) and np.array_equal(hmm.filtered(x[: n + 1], r), whole[: n + 1])


def test_an_hour_without_a_number_only_lets_the_chain_take_a_step():
    r = some_regimes(3, 1)
    x = np.array([0.4, np.nan, np.nan, np.inf, -0.2])
    got = hmm.filtered(x, r)
    assert np.allclose(got[1], got[0] @ r.move) and np.allclose(got[3], got[0] @ np.linalg.matrix_power(r.move, 3))
    assert np.allclose(hmm.filtered(x[1:], r)[0], r.start)


def test_fields_do_not_change_with_what_comes_after_them():
    h = hours(holes(planted(4000, 10)[0], 0.1))
    until, rng = h.known[2500], np.random.default_rng(3)
    times = h.known[0] + pd.to_timedelta(rng.integers(0, 4000 * 12, 2000) * 5, unit="min")
    whole = hmm.fields(h, until, times)
    for n in (2500, 2700, 3900):  # never before `until`, which the numbers are learned from
        other = h.assign(x=np.where(np.arange(4000) > n, 2.5, h.x))
        before = times < h.known[n + 1]
        assert before.any() and whole[before].equals(hmm.fields(other, until, times)[before]) and whole[before].equals(hmm.fields(h[: n + 1], until, times)[before])
        assert not whole[~before].equals(hmm.fields(other, until, times)[~before])


def test_an_hour_that_closes_after_until_is_not_learned_from():
    h = hours(planted(1200, 11)[0])
    last, early = h.known[900], pd.DatetimeIndex(h.known[:900])
    other = h.assign(x=np.where(np.arange(1200) == 900, 30.0, h.x))
    just_before = last - pd.Timedelta("1s")
    assert hmm.fields(h, just_before, early).equals(hmm.fields(other, just_before, early))
    assert not hmm.fields(h, last, early).equals(hmm.fields(other, last, early))


# The fields


def test_fields_by_hand():
    h = hours(holes(planted(1500, 12)[0], 0.1)).drop(index=[400, 401, 402, 700]).reset_index(drop=True)  # the market was shut
    until, rng = h.known[1000], np.random.default_rng(4)
    times = pd.Series(np.r_[h.known[[0, 5, 1000, 1495]], h.known[0] + pd.to_timedelta(rng.integers(-600, 1600 * 60, 300), unit="min")], index=rng.permutation(304))
    got = hmm.fields(h, until, times)
    assert tuple(got.columns) == hmm.NAMES == ("calm", "wild", "regime_mean", "regime_hours") and (got.dtypes == "float32").all() and got.index.equals(times.index)
    r = hmm.learn(h.x[:1001])
    chance = hmm.filtered(h.x, r)
    empty, known = 0, list(h.known)
    for i, t in times.items():
        seen = [n for n, k in enumerate(known) if k <= t]
        if not seen:
            assert got.loc[i].isna().all()
            empty += 1
            continue
        n, since = seen[-1], 0
        while since < n and chance[n - since - 1].argmax() == chance[n].argmax():
            since += 1
        ahead = [sum(chance[n, j] * r.move[j, k] for j in range(3)) for k in range(3)]
        assert np.allclose(got.loc[i], [ahead[0], ahead[2], sum(a * m for a, m in zip(ahead, r.middle)), since], rtol=1e-5, atol=1e-6)
    assert 0 < empty < 50


def test_the_state_just_changed_at_the_first_wild_hour():
    x = np.random.default_rng(0).normal(0, 0.1, 600)
    x[300:] += 3
    h = hours(x)
    got = hmm.fields(h, h.known[599], h.known).regime_hours.to_numpy()
    assert got[300] == 0 and got[305] == 5


def test_the_unit_of_the_clock_does_not_matter():
    h = hours(planted(500, 13)[0])
    times = pd.DatetimeIndex(h.known) + pd.Timedelta("25min")
    want = hmm.fields(h, h.known[300], times)
    assert want.equals(hmm.fields(h.assign(known=h.known.dt.as_unit("us")), h.known[300], times.as_unit("s")))


def test_hours_out_of_order_are_refused():
    h = hours(planted(300, 14)[0])
    for bad in (h[::-1], pd.concat([h, h[-1:]])):
        with pytest.raises(ValueError, match="HOURS_OUT_OF_ORDER"):
            hmm.fields(bad, h.known[299], h.known)


def test_the_fields_tell_how_large_the_next_hour_is():
    """On hours it never learned from, and better than the last hour alone."""
    x, _ = planted(20_000, 15)
    h = hours(x)
    got = hmm.fields(h, h.known[9999], h.known)
    new = slice(10_000, 19_999)
    told, last = (np.corrcoef(v[new], x[10_001:])[0, 1] for v in (got.regime_mean.to_numpy(), x))
    assert told > last + 0.05 and abs(got.regime_mean[new].mean() - x[10_001:].mean()) < 0.03
    assert np.corrcoef(got.wild[new], got.calm[new])[0, 1] < -0.3
