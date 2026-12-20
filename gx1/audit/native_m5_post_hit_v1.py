"""TRAIN post-hit targets on the original native issue and passage axes."""

import numpy as np
import torch

from gx1.audit import native_m5_first_passage_training_v1 as train
from gx1.models import native_m5_post_hit_v1 as path

a, need, H = train.a, train.need, path.H
TICK = a.first.hit.TICK_NS
HOUR = path.risk.HORIZONS.index(60)


def labels(tape, pack, z, opened, sl):
    """Join exact M5 closes. Retain endpoint pairs even across a path gap.

    Missing open bars censor the *ordered* label only. Neither a gap nor a
    closed interval supplies a price. The +5 label compares to the issue.
    """
    from gx1.audit import native_m5_passage_ordered_check_v1 as ordered_check

    issue, rows = (pack[k][sl] for k in ("issue_ns", "source_rows"))
    need(
        issue.ndim == 1
        and len(issue)
        and issue.dtype == np.int64
        and (np.diff(issue) > 0).all()
        and (issue % TICK == 0).all()
        and 0 < issue[0] <= issue[-1] < tape.cutoff_ns - H * TICK
        and tape.cutoff_ns <= a.first.hit.TEST_START_NS
        and np.array_equal(issue, z["issue_ns"][sl])
        and np.array_equal(rows, z["source_rows"][sl]),
        "POST_LABEL_AXIS",
    )
    at = np.searchsorted(tape.issue_ns, issue)
    need(
        (at < len(tape.issue_ns)).all()
        and np.array_equal(tape.issue_ns[at], issue)
        and np.array_equal(tape.source_row[at], rows),
        "POST_LABEL_JOIN",
    )
    start = tape.ohlc[at, 3:4]
    grid = issue[:, None] + TICK * np.arange(1, H + 1)
    loc = np.searchsorted(tape.issue_ns, grid).clip(max=len(tape.issue_ns) - 1)
    present = tape.issue_ns[loc] == grid
    price = np.where(present, tape.ohlc[loc, 3], np.nan)
    known = pack["target_bps"][sl, :, 0]
    expected = ((price - start) * (10000.0 / start)).astype(np.float32)
    need(
        np.isfinite(start).all()
        and (start > 0).all()
        and np.isfinite(price[present]).all()
        and (price[present] > 0).all()
        and np.array_equal(present[:, 0], z["anchor_known"][sl])
        and known.dtype == np.float32
        and np.array_equal(expected, known, equal_nan=True),
        "POST_PRICE_PARITY",
    )
    high, low = tape.ohlc[loc, 1], tape.ohlc[loc, 2]
    need(
        (high[present] >= price[present]).all()
        and (low[present] <= price[present]).all(),
        "POST_BAR",
    )
    args, exposed, hit, state = ordered_check.facts(
        present,
        opened[sl].numpy().copy(),
        high,
        low,
        price[:, 0],
        z["atr_asof"][sl] * a.first.hit.THRESHOLD,
        z["risk_end_lead"][sl],
        z["outcome"][sl],
    )
    end, outcome, _, seen, crossings = args
    change = price - price[:, :1]
    change[:, :1] = price[:, :1] - start
    side = np.select(
        [~np.isfinite(change), change > 0, change < 0], [-1, 1, 2], default=0
    )
    side = torch.from_numpy(side.astype(np.int64, copy=False))
    need(torch.equal(side >= 0, seen & seen[:, :1]), "POST_KNOWN_PAIRS")
    return (end, outcome, seen, crossings, side), exposed, hit, state


def references(close_counts, exposures, events, *, last_maturity_ns, first_issue_ns):
    """TRAIN only. The first permitted later issue must follow all maturities."""
    need(
        close_counts.shape == (H, 3)
        and close_counts.dtype == torch.int64
        and (close_counts > 0).all(),
        "POST_CLOSE_COUNTS",
    )
    ref, missing, single = path.ordered.empirical_first_hour_reference(
        exposures,
        events,
        last_maturity_ns=last_maturity_ns,
        first_issue_ns=first_issue_ns,
    )
    return dict(close_counts=close_counts, opposite_logits=ref), missing, single


def attach(model, reference):
    """Install only on a pristine shared-time INITIAL. Preserve the optimizer names."""
    old = model.readout
    need(
        type(old) is path.risk.SharedTimePassageReadout
        and old.weight.count_nonzero() == old.bias.count_nonzero() == 0,
        "POST_INITIAL_ONLY",
    )
    head = path.PathReadout(old.weight.shape[1], old.train_counts.cpu(), **reference)
    head.to(old.weight.device)
    need(
        all(torch.equal(t, head.state_dict()[k]) for k, t in old.state_dict().items()),
        "POST_CONTROL_CHANGED",
    )
    model.readout = head.train(old.training)


def prepare_year(p, guard, year, tape, retained):
    """Independent reconciliation with the frozen hour and opposite-touch audits."""
    pack, z, clock = train.partition(p, guard, year, keep_price_targets=True)
    meta = p["axes"][str(year)]
    issue, rows = pack["issue_ns"], pack["source_rows"]
    need(
        a.base.previous.model._axis_report(issue, rows) == meta
        and np.array_equal(np.arange(rows[0], rows[-1] + 1), rows)
        and retained.shape == rows.shape,
        "POST_NATIVE_AXES",
    )
    n = len(issue)
    seen = torch.empty((n, H), dtype=torch.bool)
    crossed = torch.empty((n, H - 1), dtype=torch.int8)
    close = torch.empty((n, H), dtype=torch.int8)
    exposures, events = (torch.zeros((H - 2, 2), dtype=torch.int64) for _ in range(2))
    purged_exp, purged_evt = exposures.clone(), events.clone()
    counts = torch.zeros((H, 3), dtype=torch.int64)
    hour = np.zeros(9, dtype=np.int64)
    side_count = np.zeros(4, dtype=np.int64)
    for i in range(0, n, 2048):
        take = slice(i, i + 2048)
        target, use, hit, state = labels(tape, pack, z, clock, take)
        _, _, present, crossings, side = target
        seen[take], crossed[take], close[take] = present, crossings, side
        exposures += use.sum(0)
        events += hit.sum(0)
        keep = retained[take]
        purged_exp += use[keep].sum(0)
        purged_evt += hit[keep].sum(0)
        hour += np.bincount(state[keep], minlength=9)
        side_count += np.bincount(side[keep, HOUR].numpy() + 1, minlength=4)
        for k in range(3):
            counts[:, k] += (side == k).sum(0)
    del pack["target_bps"]
    old = train.read(p["order_result"])["years"][str(year)]
    baseline = np.asarray(old["states"])
    expected = train.read(p["lead_result"])["years"][str(year)]["counts"][HOUR - 1][0]
    terminal = np.asarray(expected).sum(0)
    need(
        np.array_equal(purged_exp.numpy(), old["second_risk"][1:])
        and np.array_equal(purged_evt.numpy(), np.diff(baseline[:, 5:7], axis=0))
        and np.array_equal(hour, baseline[HOUR - 1])
        and np.array_equal(
            side_count,
            [
                terminal[0] + terminal[4] + terminal[5],
                terminal[3] + terminal[8],
                terminal[1] + terminal[6],
                terminal[2] + terminal[7],
            ],
        ),
        "POST_PURGED_REPLAY",
    )
    y = (*a.tensors(z), seen, crossed, close)
    report = dict(
        rows=n,
        counts=counts.tolist(),
        exposures=exposures.tolist(),
        events=events.tolist(),
        hour_states=hour.tolist(),
        hour_sides=side_count.tolist(),
        label_sha256=target_digest(pack, clock, y),
    )
    return y, report


def target_digest(pack, clock, targets):
    return train.digest(
        dict(
            issue=pack["issue_ns"],
            source=pack["source_rows"],
            clock=clock.numpy(),
            **{
                k: t.numpy()
                for k, t in zip(
                    ("end", "outcome", "present", "crossings", "close"),
                    targets,
                    strict=True,
                )
            },
        )
    )


def year_reference(p, records):
    need(set(records) == set(p["axes"]) == set(map(str, a.TRAIN)), "POST_TRAIN_YEARS")

    def total(k):
        return sum(torch.tensor(row[k], dtype=torch.int64) for row in records.values())

    return references(
        total("counts"),
        total("exposures"),
        total("events"),
        last_maturity_ns=max(
            row["last_target_maturity_ns"] for row in p["axes"].values()
        ),
        first_issue_ns=p["first_later_issue_ns"],
    )


def native_train_tape(p, guard):
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.source._dynamic_train_prefix(
        a.base.raw_owner.load_tape({"inputs": p["raw"]}), a.base.FIT_END
    )
    guard["active_inputs"] = []
    need(tape.issue_ns[-1] < tape.cutoff_ns == a.base.FIT_END, "POST_TRAIN_CUTOFF")
    return tape


def retained_rows(p, tape):
    from gx1.audit import native_m5_passage_purged_side_v1 as purged

    used, other = purged.positions(p["axes"], p["blocks"])
    at = np.searchsorted(tape.source_row, other)
    need(
        (at < len(tape.issue_ns)).all() and np.array_equal(tape.source_row[at], other),
        "POST_RETAINED_ROWS",
    )
    selected, _ = purged.separated(other, tape.issue_ns[at], used)
    keep = other[selected]
    return {
        int(year): np.isin(
            np.arange(axis["first_source_row"], axis["last_source_row"] + 1), keep
        )
        for year, axis in p["axes"].items()
    }
