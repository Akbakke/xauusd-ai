"""Files are read only when their SHA-256 is the one written here. The bytes that are checked are the bytes that are used."""

import hashlib
import io
import json
from pathlib import Path
import sys
import time

import pandas as pd

from gx1.data import SEALED_FROM, need

BEGAN = time.time()
GX1 = Path("/home/andre2/GX1_DATA")
NATIVE, RESEARCH = GX1 / "data/native_xau", GX1 / "research"
NOTES_OLD, OUTSIDE = RESEARCH / "OANDA_NOTES_M5_2011_2015", RESEARCH / "OANDA_OUTSIDE_M5_2015_2026H1"
YEN_OLD = RESEARCH / "OANDA_USDJPY_M5_2005_2015"  # with dead weekend bars. `outside.yen` takes them out
PANEL = RESEARCH / "OANDA_PANEL_DAILY_20261011"  # hourly bars of eleven markets
CALENDAR = RESEARCH / "macro_calendar_20261228/events.csv"
FRED = RESEARCH / "cross_asset_fred_20260924/raw"  # daily, fetched whole in September 2026. `outside.daily` cuts them by date
EURO = Path("/home/andre2/GX1_EURUSD_DATA/data/native_eurusd/EURUSD_M1_NATIVE_20030102_20260701_WEEKCLOSED_V1")
GOLD_OLD = NATIVE / "XAU_M5_NATIVE_2005_20260701_PAIR_20260927"  # from March 2006, with dead weekend bars
GOLD = NATIVE / "XAU_M5_NATIVE_2009_20260701_PAIR_WEEKCLOSED_20260927"  # from June 2009, without them
GOLD_MINUTES = NATIVE / "XAU_M1_NATIVE_2009_20260701_PAIR_WEEKCLOSED_20260927"  # one-minute bars, for checks of the clock and never for a direction

SHA = {
    GOLD_OLD / "MANIFEST.json": "7b73bc342d15579e3686326cf43dd3efc9752c6f30791c18791da254403b8977",
    GOLD / "MANIFEST.json": "ca0012e5e30f7808876d666fe4d32e3fb873fddb6fc6178bd47b97eb89194cca",
    GOLD_MINUTES / "MANIFEST.json": "138d2f0819d08086d05c3de2a510279b563e7a269e4600b87332926a35017e39",
    EURO / "MANIFEST.json": "9a6129fcc538182e0ab5af3fb3573bcec0185780781763dbe719a316a83720cf",
    NOTES_OLD / "USB10Y_USD_M5.parquet": "a73d77f0b2ce12a09e0267f7c31f0c7b5cdd15bd1367e9bb923a5267ebd32b37",
    YEN_OLD / "USD_JPY_M5.parquet": "ff2fbf39f8310b4996b564c060e06d06ffcddecbca7dd2a98da4f8957652280f",
    OUTSIDE / "USB10Y_USD_M5.parquet": "b8c98a151ebb8ca930db1e1c65daba87c185d2a21d8d0a2a4e93c8694041e32d",
    OUTSIDE / "GBP_USD_M5.parquet": "561cb2d397df9dc5676e6f37e4fbc1ee2511003821246ac5b947fc0601fc159b",
    OUTSIDE / "USD_CAD_M5.parquet": "558ae452b4875caeb5b8d062a4a31ae024e4bf8ae662e95f6d59dbdab8939816",
    OUTSIDE / "USD_JPY_M5.parquet": "5cae4df09c99d6ab7ad11ed85cef7b5aee053af5188977d9e6ffc305e555f945",
    OUTSIDE / "XAG_USD_M5.parquet": "7b16fd5c4f24bceeb1c515f1917b24c680456bc28dd6a8504df33ae5ccd95417",
    CALENDAR: "a0842a7734d8d9190f480ce7bff9b4b1a802e113ababab7babbb0261d1c1ca0a",
    FRED / "VIXCLS.csv": "675f9bcb86ee88799f8f7a8b7ee9c30f7a0be26a26df8f9549bddf9e84c4a598",
    FRED / "DFII10.csv": "d87b209d9a81cf7acd1ad5e57a82549b508c5b438221b2dfd4f886659921f9e9",
    PANEL / "BCO_USD_D.parquet": "21be371ae4c4c3e6e04b4c642aa1bfc424e40054cb8bfd2c55efb38eafb5e8b6",
    PANEL / "EUR_USD_D.parquet": "4b3a4a77c6259d620d2658814181f9d9bddd5327432e17c875927371ea7c1e6f",
    PANEL / "SPX500_USD_D.parquet": "e5ee288723011b57a59f692d780183a5e94fa4bc12e027db8977495cc7e01eea",
    PANEL / "USB10Y_USD_D.parquet": "a0453d4e6ae12eace31962b3fba16d2a492fa86691e7b99cc5f37582831c53f2",
    PANEL / "USD_JPY_D.parquet": "6452765b5e16188ce7dc11e19fb7dc30287188fa0d7592df535cb44148f91cbc",
    PANEL / "WTICO_USD_D.parquet": "84d77742ff730d4386155d7b25e74cd839bc4c8aa926d9ab28e88a9ab5ea6dd8",
    PANEL / "XAG_USD_D.parquet": "187492198e7797a39610b05aac028bd3e1f972131c614774e383158683b1b580",
    PANEL / "XAU_USD_D.parquet": "ed2d60a6cd5a3f95f4d08ff1ee6a71c330e5566a227d2f1c2d5c98e839636ca2",
    PANEL / "XCU_USD_D.parquet": "c601bccf1a9c5d75a4a7a51547da7a710009e25a1288c446704aeb277a0a2758",
    PANEL / "XPD_USD_D.parquet": "b43902c4658d02e7834890cab68627628964b1aca377a311a847045f85474b28",
    PANEL / "XPT_USD_D.parquet": "19f77e50b2896064d6fb7c446b3de814863616b473b323b9e163f292277f1747",
    Path("/home/andre2/GX1_RUNS/PHASE_1D_2027_V1_MODELS/LOCK.json"): "e9be92efc83679b23c51876c6ca0f4c6ae9f1b88dadc13fdb3c2d94222021e25",  # the models of docs/PHASE_1D_2027_V1.md
}


def raw(path, sha=None):
    """The bytes of a file whose checksum is known. A file that is not in the table cannot be read this way."""
    want = sha or SHA.get(Path(path))
    need(want is not None, f"NO_CHECKSUM {path}")
    data = Path(path).read_bytes()
    need(hashlib.sha256(data).hexdigest() == want, f"FILE_CHANGED {path}")
    return data


def code(*modules):
    """Fingerprints of the code behind a result, by path, since two files may have the same name. Every loaded module of gx1, unless some are named.

    Python reads a file once, so a file that was changed after the run began is not the code that ran."""
    home = Path(__file__).resolve().parents[1]
    files = {Path(m.__file__).resolve() for m in modules or list(sys.modules.values()) if getattr(m, "__file__", None)}
    files = sorted(f for f in files if modules or f.is_relative_to(home))
    later = [f.name for f in files if f.stat().st_mtime > BEGAN]
    need(not later, f"CODE_CHANGED_WHILE_RUNNING {later}")
    return {str(f.relative_to(home)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def table(path, columns, sha=None):
    """Prices by `time`. Rows from the seal on are never unpacked."""
    return pd.read_parquet(io.BytesIO(raw(path, sha)), columns=list(columns), filters=[("time", "<", SEALED_FROM)])


def before_seal(path, column="time"):
    """The path again, when no row in the file is from the seal or later. Only the times are read, so no such price is unpacked."""
    times = pd.to_datetime(pd.read_parquet(path, columns=[column])[column], utc=True)
    need(times.max() < SEALED_FROM, f"SEALED_PRICES {path}")
    return path


def years(folder, first, last, columns):
    """Yearly files of a tape. The manifest is in the table above and holds the checksum of every year."""
    sha = json.loads(raw(folder / "MANIFEST.json"))["year_sha256"]
    return pd.concat([table(folder / f"year={y}/part-000.parquet", columns, sha[f"year={y}"]) for y in range(first, last + 1)], ignore_index=True)
