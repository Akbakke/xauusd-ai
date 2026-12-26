"""A push that lasts is found, one that is over is not, and nothing crosses a new contract."""

import numpy as np
import pandas as pd
import pytest

from gx1.audit import gc_minute_decay_v1 as decay


def market(lasting, n=40000, seed=2):
    rng = np.random.default_rng(seed)
    push = rng.normal(0, 30, n)
    move = push / 30 + lasting * np.r_[0, push[:-1]] / 30 + rng.normal(0, 0.5, n)
    contract = np.where(np.arange(n) < n // 2, 3, 4)
    return pd.DataFrame(dict(
        bar_start_ns=pd.Timestamp("2024-06-03", tz="UTC").value + np.arange(n) * 60 * 10**9, contract_index=contract, volume=100, buy=60, sell=40,
        ofi_valid=True, ofi_contracts=push, closing_mid_tick=23000 + np.cumsum(move) + 5000 * (contract == 4), tw_spread_ticks=2.0))


@pytest.mark.parametrize("lasting", [0.0, 0.5])
def test_only_a_lasting_push_is_found(lasting):
    got = decay.measure(market(lasting), "ofi", 1)
    assert got["same_minutes"][0] > 0.6
    low, high = got["next_1m"][1:]
    assert low > 0.1 if lasting else low < 0 < high
    assert got["strongest_next_1m"]["futures_spread_usd"] == pytest.approx(0.2)


def test_the_jump_to_a_new_contract_is_not_a_move():
    m = market(0.0)
    rolled = m.assign(closing_mid_tick=m.closing_mid_tick + 90000 * (m.contract_index == 4))
    a, b = (decay.measure(x, "ofi", 5)["strongest_next_60m"]["usd"] for x in (m, rolled))
    assert abs(a) < 1 and b == pytest.approx(a, abs=1e-6)
