"""Order flow of COMEX gold futures (GC) over the last 15 minutes, hour, four hours and day. Research only.

Source: M1_GC_INPUTS of NATIVE_GC_SIDE_MAX_RESTORE_20261108_001, reduced from Databento MBP-1, May 2024 to June
2026, front contract only. MBP-1 shows trades with the side that took liquidity, and best bid and ask. It
shows no deeper book, hidden orders or identities. Minutes are first added into five-minute buckets, and a bucket is
used only when it has closed. Unknown sides stay unknown and are left out of the buy-sell balance.

SIGNED fields change sign when the market is turned upside down, the others do not:
delta      (bought - sold) / (bought + sold), by the side that took liquidity
ofi        change in best-quote support, bid minus ask, over all quote changes
imbalance  time-weighted (bid size - ask size) / sum at the best quotes, orders the same by number of orders
micro      time-weighted distance from mid to the size-weighted price, in ticks
refill     new contracts at best bid against best ask, deplete the same for contracts removed
basis      futures minus spot against its own mean over the window, in H1 ATR, same contract only
vwap       spot plus mean basis against the traded average price of the window, in H1 ATR
volume     log of traded contracts per bucket against the last 20 days, size the same for contracts per trade
spread     log of the time-weighted futures spread against the last 20 days
"""

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path("/home/andre2/GX1_RUNS/NATIVE_GC_SIDE_MAX_RESTORE_20261108_001/RESULTS/M1_GC_INPUTS.parquet")
WINDOWS = {"15m": 3, "1h": 12, "4h": 48, "1d": 276}
SIGNED = ("delta", "ofi", "imbalance", "orders", "micro", "refill", "deplete", "basis", "vwap")
PLAIN = ("volume", "size", "spread")
TICK, BUCKET, USUAL = 0.1, 300 * 10**9, 5520
QUOTE = ("ofi_contracts", "bid_refill_contracts", "ask_refill_contracts", "bid_depletion_contracts", "ask_depletion_contracts")
STATE = ("tw_imbalance", "tw_order_count_imbalance", "tw_microprice_offset_ticks", "tw_spread_ticks")
COLUMNS = ("bar_start_ns", "contract_index", "trades", "volume", "buy", "sell", "ofi_valid", "bbo_valid", "covered_ns",
           "high_tick", "low_tick", "close_tick", *QUOTE, *STATE)


def buckets(minutes):
    """Five-minute buckets with trades. `known` is when the bucket closed."""
    m = minutes[minutes.volume.to_numpy() > 0]
    volume = m.volume.to_numpy(float)
    d = {"known": (m.bar_start_ns.to_numpy() // BUCKET + 1) * BUCKET, "contract": m.contract_index.to_numpy(), "volume": volume,
         "trades": m.trades.to_numpy(float), "buy": m.buy.to_numpy(float), "sell": m.sell.to_numpy(float),
         "paid": volume * (m.high_tick + m.low_tick + m.close_tick).to_numpy(float) / 3, "close": m.close_tick.to_numpy(float)}
    good, held = m.ofi_valid.to_numpy(), np.where(m.bbo_valid.to_numpy(), m.covered_ns.to_numpy(float), 0.0)
    for k in QUOTE:
        d[k] = np.where(good, np.nan_to_num(m[k].to_numpy(float)), 0.0)
    for k in STATE:
        d[k] = np.nan_to_num(m[k].to_numpy(float)) * held
    d["held"] = held
    g = pd.DataFrame(d).groupby("known", sort=True)
    out = g.sum()
    out["contract"], out["close"] = g.contract.last(), g.close.last()
    mixed = g.contract.nunique() > 1
    return out[~mixed].reset_index()


def fields(minutes, now, close, unit):
    """One row per decision time `now` (ns, ascending M5 closes). `close` and `unit` are spot close and H1 ATR there.

    Windows count spot M5 bars, so closed hours are skipped. A window needs futures trades in at least half of
    its bars and in the last one.
    """
    b = buckets(minutes)
    at = np.searchsorted(b.known.to_numpy(), now)
    found = (at < len(b)) & (b.known.to_numpy()[np.minimum(at, len(b) - 1)] == now)
    row = b.iloc[np.minimum(at, len(b) - 1)].reset_index(drop=True)
    seen = pd.Series(found.astype(float))
    add = {k: pd.Series(np.where(found, row[k], 0.0)) for k in row.columns if k not in ("known", "contract", "close")}
    contract = pd.Series(np.where(found, row.contract, np.nan)).ffill()
    segment = (contract != contract.shift()).cumsum()
    basis = pd.Series(np.where(found, row.close * TICK - close, np.nan))
    age = segment.groupby(segment).cumcount().to_numpy()

    def ratio(a, b_):
        a, b_ = np.asarray(a, float), np.asarray(b_, float)
        return np.divide(a, b_, out=np.full(len(a), np.nan), where=b_ > 0)

    def against_usual(value, short):
        """Log of the short mean against the mean of the last 20 days."""
        return np.log(np.maximum(ratio(value[0].rolling(short, min_periods=1).sum(), value[1].rolling(short, min_periods=1).sum()), 1e-9)
                      / ratio(value[0].rolling(USUAL, min_periods=USUAL // 4).sum(), value[1].rolling(USUAL, min_periods=USUAL // 4).sum()))

    x = {}
    for name, w in WINDOWS.items():
        s = {k: v.rolling(w, min_periods=1).sum().clip(lower=None if k in ("ofi_contracts", *STATE) else 0) for k, v in add.items()}
        moves = sum(s[k] for k in QUOTE[1:])
        x[f"delta_{name}"] = ratio(s["buy"] - s["sell"], s["buy"] + s["sell"])
        x[f"ofi_{name}"] = ratio(s["ofi_contracts"], moves)
        for k, column in (("imbalance", "tw_imbalance"), ("orders", "tw_order_count_imbalance"), ("micro", "tw_microprice_offset_ticks")):
            x[f"{k}_{name}"] = ratio(s[column], s["held"])
        for k, column in (("refill", "refill"), ("deplete", "depletion")):
            bid, ask = s[f"bid_{column}_contracts"], s[f"ask_{column}_contracts"]
            x[f"{k}_{name}"] = ratio(bid - ask, bid + ask)
        mean = basis.groupby(segment).rolling(w, min_periods=max(w // 2, 1)).mean().droplevel(0).sort_index().to_numpy()
        inside = age >= w - 1
        x[f"basis_{name}"] = np.where(inside, (basis - mean) / unit, np.nan)
        x[f"vwap_{name}"] = np.where(inside, (close + mean - ratio(s["paid"], s["volume"]) * TICK) / unit, np.nan)
        x[f"volume_{name}"] = against_usual((add["volume"], seen), w)
        x[f"size_{name}"] = against_usual((add["volume"], add["trades"]), w)
        x[f"spread_{name}"] = against_usual((add["tw_spread_ticks"], add["held"]), w)
        enough = found & (seen.rolling(w, min_periods=1).sum().to_numpy() >= w / 2)
        for k in (*SIGNED, *PLAIN):
            x[f"{k}_{name}"] = np.where(enough, x[f"{k}_{name}"], np.nan)
    order = [f"{k}_{name}" for k in (*SIGNED, *PLAIN) for name in WINDOWS]
    return pd.DataFrame(x)[order].replace([np.inf, -np.inf], np.nan).astype("float32")


def load():
    return pd.read_parquet(SOURCE, columns=list(COLUMNS))
