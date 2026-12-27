"""Every choice in one place. Fixed before a run and written next to its results."""

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Horizon:
    bars: int  # M5 bars the market has to show its direction
    reach: float  # how far it must go, in H1 ATR, the same up and down


@dataclass(frozen=True)
class Config:
    horizons: dict = field(default_factory=lambda: {"1h": Horizon(12, 0.75), "4h": Horizon(48, 1.5)})

    # Purged walk-forward, in months
    first_test: str = "2016-01-01"
    end: str = "2026-07-01"  # prices from this day are sealed
    train_months: int = 24  # fit + tune + calibrate. 0 is everything since 2010
    tune_months: int = 3  # early stopping and choice of fields
    calibrate_months: int = 3  # probabilities and the limit for "surest"
    test_months: int = 2
    embargo: int = 48  # bars kept empty between two parts, on top of the longest horizon
    every: int = 3  # neighbours are almost the same row: learn from every third or fewer, test on all
    most_rows: int = 60000  # long histories are thinned to this many rows, evenly in time
    mirror: bool = True  # every row is also learned upside down with the opposite answer, so a rising market is not a habit
    # Fields and calls
    keep: int = 18
    alike: float = 0.9  # rank correlation above this: only the better of the two is kept
    surest: float = 0.10
    seed: int = 7
    lightgbm: dict = field(default_factory=lambda: dict(
        objective="binary", learning_rate=0.02, n_estimators=1500, max_depth=3, num_leaves=7, min_child_samples=400,
        reg_lambda=50.0, colsample_bytree=0.5, subsample=0.7, subsample_freq=1, max_bin=63))
    catboost: dict = field(default_factory=lambda: dict(
        loss_function="Logloss", learning_rate=0.03, iterations=1500, depth=4, l2_leaf_reg=50.0, rsm=0.5,
        bootstrap_type="Bernoulli", subsample=0.7, border_count=63))  # symmetric trees: CatBoost's SHAP does not add up for the other kinds
    patience: int = 100

    @property
    def longest(self):
        return max(h.bars for h in self.horizons.values())

    def as_dict(self):
        return asdict(self)
