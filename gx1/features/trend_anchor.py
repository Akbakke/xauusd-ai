"""Module 3: the trend, and nothing slower than a day. Six of the 61 fields, unchanged. No daily average and no return over 17000 bars."""

NAMES = ("ema20_h1", "ema50_h1", "ema20_h4", "ret12", "ret48", "ret276")


def fields(bars, base):
    """`base` is the 61 fields of the same bars."""
    return base[list(NAMES)].reset_index(drop=True).astype("float32")
