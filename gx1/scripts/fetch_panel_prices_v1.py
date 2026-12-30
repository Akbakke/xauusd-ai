"""Read closed hourly bid, ask and mid prices for the eleven panel markets from the OANDA practice server, once.

The manifest fixes markets, times and folders before anything is asked for. One GET per market. No account, order or
other request is made, no price is printed, and an existing folder is never written to.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from gx1.features import market_panel_v1 as mp

SCHEMA = "gx1_panel_prices_manifest_v1"


def scope(manifest):
    """Start and stop, when the manifest asks for exactly the panel, nothing more, and nothing from 1 July 2026."""
    mp.need(manifest["schema"] == SCHEMA and tuple(manifest["markets"]) == mp.MARKETS and manifest["granularity"] == "H1", "MANIFEST")
    mp.need(not any(manifest[k] for k in ("orders_allowed", "account_read_allowed", "spending_allowed", "fit_allowed")), "MANIFEST_SCOPE")
    start, stop = (pd.Timestamp(manifest[k]) for k in ("from_utc", "to_utc_exclusive"))
    mp.need(start < stop <= mp.END and (stop - start) / pd.Timedelta("1h") <= 5000, "MANIFEST_TIMES")
    return start, stop


def checked(frame, start, stop):
    """Closed bars on the hour inside the period, with every quote present and the ask not below the bid."""
    d = frame.reset_index()
    d = d.rename(columns={d.columns[0]: "time"})
    numbers = d[["open", "high", "low", "close", "volume", *mp.QUOTES]].to_numpy(float)
    mp.need(len(d) and np.isfinite(numbers).all() and (d.ask_close >= d.bid_close).all(), "PRICES")
    mp.need(d.time.is_unique and d.time.is_monotonic_increasing and d.time.iloc[0] >= start and d.time.iloc[-1] < stop, "TIMES")
    return d


def fetch(manifest, client, out):
    start, stop = scope(manifest)
    out.mkdir(parents=True, exist_ok=False)
    bars = {}
    for m in mp.MARKETS:
        path = out / f"{m}_D.parquet"
        d = checked(client.get_candles(m, "H1", from_ts=start, to_ts=stop), start, stop)
        d.to_parquet(path, index=False)
        bars[m] = dict(rows=len(d), first=str(d.time.iloc[0]), last=str(d.time.iloc[-1]), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(m, bars[m]["rows"], bars[m]["first"], bars[m]["last"], flush=True)
    return bars


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    a = parser.parse_args()
    raw = a.manifest.read_bytes()
    mp.need(hashlib.sha256(raw).hexdigest() == a.sha256, "MANIFEST_CHANGED")
    from gx1.execution.oanda_client import OandaClient

    manifest, client = json.loads(raw), OandaClient.from_env(timeout=30)
    mp.need(client.env == "practice" and os.environ.get("OANDA_ENV", "practice") == "practice", "PRACTICE_ONLY")
    out = Path(manifest["data_directory"])
    bars = fetch(manifest, client, out)
    (out / "RECEIPT.json").write_text(json.dumps(dict(manifest=a.sha256, server="practice", requests=len(bars), account_read=False, orders=False, bars=bars), indent=1) + "\n")


if __name__ == "__main__":
    main()
