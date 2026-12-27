"""The one sealed run: only agreed code and prices, no hole at the joins, the same settings as version 3, a rule that cannot be bent."""

import numpy as np
import pandas as pd
import pytest

from gx1.audit import gbdt_sealed_test_v1 as sealed
from gx1.gbdt.config import Config, variant
from gx1.scripts import fetch_gold_m5_v1 as prices


def manifest(**k):
    return dict(dict(schema=prices.SCHEMA, market="XAU_USD", granularity="M5", from_utc="2026-09-01T00:00:00Z", to_utc_exclusive="2026-09-03T00:00:00Z",
                     orders_allowed=False, account_read_allowed=False, spending_allowed=False), **k)


def bars(start, n):
    d = pd.DataFrame({k: np.full(n, 10.0) for k in prices.COLUMNS[1:]}, index=pd.date_range(start, periods=n, freq="5min", tz="UTC", name="time"))
    d[[f"ask_{k}" for k in ("open", "high", "low", "close")]] += 1
    return d


class Client:
    def __init__(self, frame):
        self.frame, self.asked = frame, []

    def get_candles_chunked(self, *what):
        self.asked.append(what)
        return self.frame


def test_only_gold_is_asked_for_and_never_twice(tmp_path):
    client = Client(bars("2026-09-01", 20))
    got = prices.fetch(manifest(), client, tmp_path / "p")
    assert [w[:2] for w in client.asked] == [("XAU_USD", "M5")] and got["rows"] == 20
    with pytest.raises(FileExistsError):
        prices.fetch(manifest(), client, tmp_path / "p")
    for bad in (dict(market="XAG_USD"), dict(orders_allowed=True), dict(account_read_allowed=True), dict(granularity="H1"), dict(to_utc_exclusive="2027-09-03T00:00:00Z")):
        with pytest.raises(ValueError, match="MANIFEST"):
            prices.scope(manifest(**bad))


def test_bad_prices_stop_the_fetch():
    start, stop = prices.scope(manifest())
    hole, crossed = bars("2026-09-01", 9), bars("2026-09-01", 9)
    hole.iloc[2, hole.columns.get_loc("bid_low")], crossed.iloc[3, crossed.columns.get_loc("ask_close")] = np.nan, 1
    for bad in (hole, crossed, bars("2026-08-31", 9), bars("2026-09-02 23:30", 9)):
        with pytest.raises(ValueError):
            prices.checked(bad, start, stop)


def test_run_is_open_only_for_the_agreed_code_and_manifest():
    def policy(**k):
        return {"gbdt_v7": {"sealed_run": dict(dict(status="AUTHORIZED_NOT_RUN", source={"a": "c"}, manifest="m"), **k)}}

    sealed.permission(policy(), {"a": "c"}, "m", {"manifest": "m"})
    for p, receipt in ((policy(status="CONSUMED"), "m"), (policy(source={"a": "x"}), "m"), (policy(manifest="x"), "m"), (policy(), "x")):
        with pytest.raises(ValueError, match="SEALED_RUN_NOT_OPEN"):
            sealed.permission(p, {"a": "c"}, "m", {"manifest": receipt})


def test_the_three_parts_join_without_overlap_or_hole():
    old, middle, new = (bars(s, n).reset_index() for s, n in (("2026-06-30 20:00", 48), ("2026-06-30 22:00", 288 * 62 + 24), ("2026-09-01", 50)))
    stop = pd.Timestamp("2026-09-03", tz="UTC")
    got = sealed.joined(old, middle, new, stop)
    assert len(got) == 48 + 288 * 62 + 50 and got.time.is_unique and (got.time.diff().dropna() == pd.Timedelta("5min")).all()
    with pytest.raises(ValueError, match="MISSING_BARS"):
        sealed.joined(old, middle[middle.time < "2026-08-20"], new, stop)
    with pytest.raises(ValueError, match="NEW_TIMES"):
        sealed.joined(old, middle, bars("2026-08-31 23:00", 50).reset_index(), stop)


def test_settings_are_those_of_version_3():
    a, b = sealed.settings("2026-07-01", "2026-12-25"), variant(Config(), "MOVE")
    assert a.longest + a.embargo == b.longest + b.embargo and a.horizons["1h"] == b.horizons["1h"]
    same = {k for k, v in a.as_dict().items() if v == b.as_dict()[k]}
    assert set(a.as_dict()) - same == {"horizons", "embargo", "first_test", "end", "train_months"} and a.train_months == 0


def test_the_rule():
    def level(lead, low, move):
        return dict(all=dict(over_luck=lead, over_luck_95=(low, 0.2)), moved=dict(all=dict(mean=move)))

    assert sealed.verdict(level(0.05, 0.01, 0.1)) == "SUPPORTED"
    assert sealed.verdict(level(0.05, -0.01, 0.1)) == sealed.verdict(level(0.05, 0.01, -0.1)) == "UNCLEAR"
    assert sealed.verdict(level(0.0, -0.1, 0.1)) == sealed.verdict(level(-0.02, -0.1, 0.1)) == "FAILED"
