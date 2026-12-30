"""Every choice in one place. Fixed before a run and written next to its results."""

from dataclasses import asdict, dataclass, field, replace


@dataclass(frozen=True)
class Horizon:
    bars: int  # M5 bars the market has to show its direction
    reach: float  # how far it must go, in H1 ATR, the same up and down


HORIZONS = {"30m": Horizon(6, 0.5), "1h": Horizon(12, 0.75), "2h": Horizon(24, 1.0), "4h": Horizon(48, 1.5)}


@dataclass(frozen=True)
class Config:
    horizons: dict = field(default_factory=lambda: {h: HORIZONS[h] for h in ("1h", "4h")})

    answer: str = "FIRST"  # FIRST: the side reached first, quiet moments left out. END: where time ran out, every moment. MOVE: END, weighed by the size of the move
    target: str = "SIDE"  # SIDE: up or down. MOVE: the size of the move with its sign, learned as a number
    others: str = ""  # NOW: the 61 fields and 26 from five other markets. LATE: the same 26 delayed 28 days, a control that knows nothing new
    # Purged walk-forward, in months
    first_test: str = "2016-01-01"
    end: str = "2026-07-01"  # prices from this day are sealed
    learn_from: str = "2010-01-01"  # older prices only warm up the averages
    train_months: int = 24  # fit + tune + calibrate. 0 is everything since `learn_from`
    tune_months: int = 3  # early stopping and SHAP, never learned from
    calibrate_months: int = 3  # rank scale, probabilities and the limits for "surest"
    test_months: int = 2
    embargo: int = 48  # bars kept empty between two parts, on top of the longest horizon
    every: int = 3  # neighbours are almost the same row: learn from every third or fewer, test on all
    most_rows: int = 60000  # long histories are thinned to this many rows, evenly in time
    half_life_months: float = 36.0  # used when more than 24 months are learned: a bar this old counts half
    overlap_weights: bool = True  # answers that share their market move with many others count less
    mirror: bool = True  # every row is also learned upside down with the opposite answer, so a rising market is not a habit
    # Fields and calls
    twins: float = 0.85  # rank correlation inside the fit part above this: only one of the two is kept
    keep: int = 18
    surest: tuple = (0.10, 0.05, 0.02)
    seed: int = 7
    lightgbm: dict = field(default_factory=lambda: dict(
        objective="binary", learning_rate=0.02, n_estimators=3000, max_depth=3, num_leaves=7, min_child_samples=400,
        reg_lambda=50.0, colsample_bytree=0.5, subsample=0.7, subsample_freq=1, max_bin=63))
    catboost: dict = field(default_factory=lambda: dict(
        loss_function="Logloss", learning_rate=0.03, iterations=3000, depth=4, l2_leaf_reg=50.0, rsm=0.5,
        bootstrap_type="Bernoulli", subsample=0.7, border_count=63))  # symmetric trees: CatBoost's SHAP does not add up for the other kinds
    patience: int = 100

    @property
    def longest(self):
        return max(h.bars for h in self.horizons.values())

    def as_dict(self):
        return asdict(self)


def variant(cfg, name):
    """LOCKED is the user's method. The others change it towards today's model, to see what each step costs. They decide nothing."""
    deeper = dict(lightgbm=dict(cfg.lightgbm, max_depth=6, num_leaves=15, colsample_bytree=1.0), catboost=dict(cfg.catboost, depth=6, rsm=1.0))
    fields, even = dict(twins=1.01, keep=61), dict(overlap_weights=False)
    like = dict(**even, **deeper, **fields, half_life_months=1e6, most_rows=150000)
    change = dict(LOCKED={}, EVEN_WEIGHTS=even, DEEPER=deeper, ALL_61=fields, ALL_THREE=dict(**even, **deeper, **fields),
                  LIKE_TODAY=like, END=dict(**like, answer="END"), MOVE=dict(**like, answer="MOVE"),
                  MOVE_FADED=dict(like, answer="MOVE", half_life_months=cfg.half_life_months),
                  **{name: dict(like, answer="MOVE", keep=999, others=when) for name, when in (("MOVE_OTHERS", "NOW"), ("MOVE_OTHERS_LATE", "LATE"))})
    return replace(cfg, **change[name])


VARIANTS = ("LOCKED", "EVEN_WEIGHTS", "DEEPER", "ALL_61", "ALL_THREE", "LIKE_TODAY", "END", "MOVE", "MOVE_FADED", "MOVE_OTHERS", "MOVE_OTHERS_LATE")
