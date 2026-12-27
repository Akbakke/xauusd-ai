"""The one check of the one-hour direction model on prices it has never seen, 1 July to 24 December 2026. No trades.

PLAN, fixed and pushed before any of the prices were read. The user, 27 December 2026: yes to fetching gold M5 prices for
September to December from OANDA, read only, and to using the sealed prices from 1 July for one test of the one-hour model.
- The model is MOVE at one hour from docs/NATIVE_M5_GBDT_V3.md. Nothing is changed. As in all years before, it is taught
  again every second month on everything since 2010 up to a gap before the test months: July, September and November.
- JUDGED on BOTH, the surest 10 percent, every call counted, by where the price stood an hour later.
- LEAD is the share of right calls minus what luck gives with the same share of up calls.
- SUPPORTED when the 95 percent interval of LEAD with whole weeks as blocks is above zero, and the mean move is the called way.
- FAILED when LEAD is zero or less. UNCLEAR otherwise.
- FAILED: the model is laid aside. UNCLEAR: it stays a candidate without proof. In no case is it tuned on these prices.
- The period is 25 weeks, so the margin is about 4.5 points. A true lead of 4 points is SUPPORTED about four times in ten and
  FAILED about once in twenty. A model that knows nothing FAILS every second time and is SUPPORTED about once in forty.
- Described only: 5 and 2 percent, months, New York hours, each tree kind.
- `--rehearse` runs January to June 2026, already used, and must give the stored forecasts of version 3 again.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from gx1.gbdt import data, pipeline
from gx1.gbdt.config import HORIZONS, Config, variant
from gx1.models import native_m5_selective_direction_v1 as model
from gx1.scripts import run_selective_direction_v1 as run

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "NEXT_RUN_POLICY.json"
SEALED = run.TAPE.parent / "XAU_M5_NATIVE_2005_20260901_PAIR_SEALED_20260927/year=2026/part-000.parquet"
SEALED_SHA256 = "dd3c4e7f4db12ceeba9af84fb23818dedf0ad94d9bed69d3dafa88787af8617d"
BEFORE = Path("/home/andre2/GX1_RUNS/GBDT_V3_0M_MOVE_20261227_001/FORECASTS_1h.parquet")
BEGIN, JOIN = run.TAPE_END, pd.Timestamp("2026-09-01", tz="UTC")


def source():
    files = [Path(__file__), Path(model.__file__), Path(run.__file__), *sorted(Path(pipeline.__file__).parent.glob("*.py"))]
    return {p.name: run.sha(p.read_bytes()) for p in files}


def permission(policy, own, manifest, receipt):
    """Open only for this exact code and the prices fetched under the agreed manifest, and only once."""
    p = policy["gbdt_v7"]["sealed_run"]
    model.need(p["status"] == "AUTHORIZED_NOT_RUN" and p["source"] == own and p["manifest"] == manifest == receipt["manifest"], "SEALED_RUN_NOT_OPEN")


def settings(first_test, end):
    """MOVE at one hour. The gap between parts is the one of version 3, where four hours was the longest horizon."""
    cfg = replace(Config(), train_months=0, horizons={"1h": HORIZONS["1h"]}, embargo=84, first_test=first_test, end=end)
    return variant(cfg, "MOVE")


def joined(old, sealed, new, stop):
    """The known tape, then July and August from the sealed one, then the fetched bars, without a hole."""
    middle = sealed[(sealed.time >= BEGIN) & (sealed.time < JOIN)]
    model.need(len(middle) > 0 and new.time.iloc[0] >= JOIN and new.time.iloc[-1] < stop, "NEW_TIMES")
    bars = model.check_bars(pd.concat([old, middle[old.columns], new[old.columns]], ignore_index=True))
    model.need((np.diff(model.clock(bars)[len(old) - 1:]) <= run.MAX_GAP_NS).all(), "MISSING_BARS")
    return bars


def verdict(level):
    lead, interval, move = level["all"]["over_luck"], level["all"]["over_luck_95"], level["moved"]["all"]["mean"]
    if lead <= 0:
        return "FAILED"
    return "SUPPORTED" if interval[0] > 0 and move > 0 else "UNCLEAR"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--rehearse", action="store_true")
    a = parser.parse_args()
    began, own, raw = time.time(), source(), a.manifest.read_bytes()
    manifest, known, prices = json.loads(raw), data.load, {}
    model.need(not a.out.exists(), "ALREADY_RUN")
    cfg = settings("2026-01-01", "2026-07-01")
    if not a.rehearse:
        folder, stop = Path(manifest["data_directory"]), pd.Timestamp(manifest["to_utc_exclusive"])
        receipt = json.loads((folder / "RECEIPT.json").read_text())
        permission(json.loads(POLICY.read_text()), own, run.sha(raw), receipt)
        model.need(pd.Timestamp(manifest["from_utc"]) == JOIN, "PERIOD")
        model.need(not subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True, cwd=ROOT).stdout, "PLAN_NOT_COMMITTED")
        prices = dict(sealed=run.sha(SEALED.read_bytes()), fetched=run.sha((folder / "XAU_USD_M5.parquet").read_bytes()))
        model.need(prices == dict(sealed=SEALED_SHA256, fetched=receipt["bars"]["sha256"]), "PRICES_CHANGED")
        cfg = settings("2026-07-01", str(stop.date()))
        a.out.mkdir()  # from here the one run is spent
        bars = joined(known("2026-07-01"), pd.read_parquet(SEALED), pd.read_parquet(folder / "XAU_USD_M5.parquet"), stop)
        data.load = lambda end: bars[bars.time < pd.Timestamp(end, tz="UTC")].reset_index(drop=True)
    else:
        a.out.mkdir()
    result = pipeline.walk(cfg, a.workers, a.out, benchmark=lambda *_: {})
    result.pop("verdict")
    level = result["results"]["1h"]["BOTH"]["top10"]
    head = dict(rehearsal=a.rehearse, verdict=verdict(level), all=level["all"], moved=level["moved"]["all"], first_calls=level["first_calls"])
    if a.rehearse:
        new = pd.read_parquet(a.out / "FORECASTS_1h.parquet")
        old = pd.read_parquet(BEFORE)
        old = old[old.row >= new.row.min()]
        a_, b_ = (t.sort_values(["version", "row"]).reset_index(drop=True) for t in (old, new))
        head["same_as_version_3"] = bool(a_.equals(b_))
    print(json.dumps(head, indent=1), flush=True)
    run.publish(a.out / "RESULT.json", (json.dumps(dict(plan=__doc__, head=head, result=result, source=own, manifest=run.sha(raw), prices=prices, seconds=round(time.time() - began)), indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
