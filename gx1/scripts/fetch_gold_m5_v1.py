"""Read closed five-minute bid, ask and mid prices for gold from the OANDA practice server, once.

The manifest fixes market, times and folder before anything is asked for. Candles only: no account, order or other request
is made, no price is printed, and an existing folder is never written to. Nothing from 1 July 2026 can be asked for.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gx1.data import SEALED_FROM
from gx1.models import native_m5_selective_direction_v1 as model

SCHEMA = "gx1_gold_m5_manifest_v1"
QUOTES = tuple(f"{s}_{k}" for s in ("bid", "ask") for k in ("open", "high", "low", "close"))
COLUMNS = ("time", "open", "high", "low", "close", *QUOTES, "volume")
MOST_DAYS = 120


def scope(manifest):
    """Start and stop, when the manifest asks for gold in five minutes and nothing more."""
    model.need(manifest["schema"] == SCHEMA and manifest["market"] == "XAU_USD" and manifest["granularity"] == "M5", "MANIFEST")
    model.need(not any(manifest[k] for k in ("orders_allowed", "account_read_allowed", "spending_allowed")), "MANIFEST_SCOPE")
    start, stop = (pd.Timestamp(manifest[k]) for k in ("from_utc", "to_utc_exclusive"))
    model.need(start < stop <= SEALED_FROM and stop - start <= pd.Timedelta(days=MOST_DAYS), "MANIFEST_TIMES")
    return start, stop


def checked(frame, start, stop):
    """Closed bars inside the period, with every quote present and the ask not below the bid."""
    d = frame.reset_index()
    d = d.rename(columns={d.columns[0]: "time"})[list(COLUMNS)]
    d["time"] = d.time.astype("datetime64[ns, UTC]")
    model.check_bars(d)
    model.need(np.isfinite(d[list(QUOTES)].to_numpy(float)).all() and (d.ask_close >= d.bid_close).all(), "QUOTES")
    model.need(d.time.iloc[0] >= start and d.time.iloc[-1] < stop, "TIMES")
    return d


def fetch(manifest, client, out):
    start, stop = scope(manifest)
    out.mkdir(parents=True, exist_ok=False)
    d = checked(client.get_candles_chunked("XAU_USD", "M5", start, stop), start, stop)
    path = out / "XAU_USD_M5.parquet"
    d.to_parquet(path, index=False)
    return dict(rows=len(d), first=str(d.time.iloc[0]), last=str(d.time.iloc[-1]), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    a = parser.parse_args()
    raw = a.manifest.read_bytes()
    model.need(hashlib.sha256(raw).hexdigest() == a.sha256, "MANIFEST_CHANGED")
    from gx1.execution.oanda_client import OandaClient

    manifest, client = json.loads(raw), OandaClient.from_env(timeout=30)
    model.need(client.env == "practice", "PRACTICE_ONLY")
    out = Path(manifest["data_directory"])
    bars = fetch(manifest, client, out)
    (out / "RECEIPT.json").write_text(json.dumps(dict(manifest=a.sha256, server="practice", account_read=False, orders=False, bars=bars), indent=1) + "\n")
    print(json.dumps(bars))


if __name__ == "__main__":
    main()
