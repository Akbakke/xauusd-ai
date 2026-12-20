"""TRAIN-only side rank at two distances. Forecast first, intersect labels afterwards."""

import numpy as np

from gx1.audit import native_m5_passage_hit_time_v1 as ht

a, w, need, side = ht.a, ht.w, ht.need, ht.ea.d.side
CLASSES = ("no_hit", "up", "down", "both", "unknown")
SCALES = ("control", "M5")


def issue_scores(logits, clock):
    """The very same score for both distances. Never read observed hit times here."""
    out = np.full((len(logits), len(side.MINUTES)), np.nan)
    legacy = out.copy()
    for sl in a.batches(len(clock)):
        z, c = logits[sl], clock[sl]
        gap = side.readout_gap(z, None)
        mass = a.risk.cumulative(z, c)
        for i, k in enumerate(side.INDEX):
            valid = (c[:, 0] & c[:, 1 : k + 1].any(1)).numpy()
            curve = mass[:, k, 1:3].numpy()
            need(not curve[~valid].any() and (curve[valid] > 0).all(), "DISTANCE_CLOCK")
            up, down = curve[valid].T
            constant = side.constant_gap(gap, c, k)[valid]
            out[sl, i][valid] = side.side_log_odds(up, down, constant)
            legacy[sl, i][valid] = np.log(up) - np.log(down)
    return out, legacy


def state(end, code, lead):
    """Known no-hit is defined by the observed prefix, never by the final label alone."""
    event = (code > 0) & (end <= lead)
    return np.where(event, code, np.where(end >= lead, 0, 4)).astype(np.int64)


def transition(left, right):
    return np.bincount(5 * left + right, minlength=25).reshape(5, 5).tolist()


def rank(score, positive):
    need(score.shape == positive.shape and np.isfinite(score).all(), "DISTANCE_RANK")
    u = int(positive.sum())
    pairs = u * (len(score) - u)
    wins = ht.wins(score, positive)
    return dict(pairs=pairs, wins2=wins, auc=wins / (2 * pairs) if pairs else None)


def timed(score, positive, group):
    count = pairs = used = 0
    for tag in np.unique(group):
        part = group == tag
        info = rank(score[part], positive[part])
        count += info["wins2"]
        pairs += info["pairs"]
        if info["pairs"]:
            used += int(part.sum())
    return dict(
        pairs=pairs,
        wins2=count,
        rows_without_pair=len(score) - used,
        auc=count / (2 * pairs) if pairs else None,
    )


def stats(score, up):
    result = rank(score, up)
    n = len(up)
    pos = int(up.sum())
    tp = int(((score > 0) & up).sum())
    tn = int(((score < 0) & ~up).sum())
    result.update(
        correct=tp + tn,
        positive=int((score > 0).sum()),
        ties=int((score == 0).sum()),
        accuracy=(tp + tn) / n if n else None,
        balanced=(tp / pos + tn / (n - pos)) / 2 if 0 < pos < n else None,
    )
    return result


def forecast_stats(score, up):
    probability = np.exp(-np.logaddexp(0.0, -score))
    return dict(
        **stats(score, up),
        mean_p_up=float(probability.mean()) if len(up) else None,
        brier=float(np.square(probability - up).mean()) if len(up) else None,
        log_loss=float(np.logaddexp(0.0, np.where(up, -score, score)).mean())
        if len(up)
        else None,
        separation=float(probability[up].mean() - probability[~up].mean())
        if up.any() and (~up).any()
        else None,
    )


def results(axes, label, keep, col, *, group=None):
    last = axes["last"][keep]
    up = label[keep] == 1
    need(
        np.isin(label[keep], [1, 2]).all() and (np.abs(last) == 1).all(),
        "DISTANCE_SUPPORT",
    )
    scores = {k: axes[k][keep, col] for k in w.ARMS}
    models = {k: forecast_stats(score, up) for k, score in scores.items()}
    out = dict(
        rows=len(up),
        up=int(up.sum()),
        down=int((~up).sum()),
        last=stats(last, up),
        **models,
    )
    if group is not None:
        out["timed"] = {
            k: timed(v, up, group[keep]) for k, v in dict(scores, last=last).items()
        }
    return out


def counts(x):
    return np.bincount(x, minlength=5).tolist()


def adverse(marks, keep):
    """Pre-hit lower and upper bounds, measured in the same issue-time M5 ATR."""
    values = marks[keep]
    need(
        np.isfinite(values).all()
        and (values[:, 0] >= 0).all()
        and (values[:, 0] <= values[:, 1]).all(),
        "DISTANCE_BOUNDS",
    )
    return dict(
        rows=len(values),
        lower_sum=float(values[:, 0].sum()),
        upper_sum=float(values[:, 1].sum()),
    )


def compare(axes, minute):
    col = side.MINUTES.index(minute)
    lead = minute // 5
    left, right = (state(axes[k + "_end"], axes[k + "_code"], lead) for k in SCALES)
    n = len(left)
    last = axes["last"]
    ok = np.abs(last) == 1
    unique = np.isin(left, [1, 2]) & np.isin(right, [1, 2])
    keep = unique & ok
    first, later = axes["control_end"], axes["M5_end"]
    changed = left != right
    need(
        np.isin(last, [-1, 0, 1, 2]).all()
        and not np.any(unique & ((first > later) | ((first == later) & changed))),
        "DISTANCE_NESTED",
    )
    # Use exactly the same elapsed leads for both comparisons. Year is included.
    # Cast before multiplication since the stored end arrays have 16-bit elements.
    group = (
        (axes["year"].astype(np.int64) * 1000 + first) * 1000 + later
        if minute == 60
        else None
    )
    out = dict(
        rows=n,
        transition=transition(left, right),
        unique_both=int(unique.sum()),
        excluded_flat_last=int((unique & (last == 0)).sum()),
        excluded_missing_last=int((unique & (last == 2)).sum()),
        same_lead=int((keep & (first == later)).sum()),
        later_same_side=int((keep & (first < later) & ~changed).sum()),
        flipped=int((keep & changed).sum()),
        up_to_down=int((keep & changed & (left == 1)).sum()),
        down_to_up=int((keep & changed & (left == 2)).sum()),
    )
    for k, label in zip(SCALES, (left, right), strict=True):
        take = np.isin(label, [1, 2]) & ok
        out[k] = dict(
            classes=counts(label),
            available=results(axes, label, take, col),
            paired=results(axes, label, keep, col, group=group),
        )
    if minute == 60:
        # A side switch requires a preceding opposite move of at least 0.5 ATR.
        need(
            (axes["M5_marks"][keep & changed, 0] >= 0.5).all(), "DISTANCE_FLIP_ADVERSE"
        )
        out["pre_hit_atr"] = {
            k: {
                name: adverse(axes[k + "_marks"], mask)
                for name, mask in (
                    ("paired", keep),
                    ("flipped", keep & changed),
                    ("stable", keep & ~changed),
                )
            }
            for k in SCALES
        }
        out["flips"] = results(axes, right, keep & changed, col)
        out["stable"] = results(axes, right, keep & ~changed, col)
        out["timing"] = (
            np.bincount(
                (13 * first[keep] + later[keep]).astype(np.int64), minlength=169
            )
            .reshape(13, 13)[2:, 2:]
            .tolist()
        )
    return out


def validate(item, minute):
    matrix = np.asarray(item["transition"])
    k = item["control"]
    v = item["M5"]
    n = k["paired"]["rows"]
    need(
        matrix.shape == (5, 5)
        and matrix.dtype.kind in "iu"
        and (matrix >= 0).all()
        and matrix.sum() == item["rows"]
        and matrix.sum(1).tolist() == k["classes"]
        and matrix.sum(0).tolist() == v["classes"]
        and not matrix[[0, 4], 1:4].any()
        and not matrix[4, 0]
        and not matrix[0, 4]
        and matrix[1:3, 1:3].sum()
        == item["unique_both"]
        == n + item["excluded_flat_last"] + item["excluded_missing_last"]
        and n
        == v["paired"]["rows"]
        == item["same_lead"] + item["later_same_side"] + item["flipped"]
        and item["flipped"] == item["up_to_down"] + item["down_to_up"]
        and k["paired"]["up"] - item["up_to_down"] + item["down_to_up"]
        == v["paired"]["up"],
        "DISTANCE_TABLE",
    )
    for arm in w.ARMS:
        for field in ("positive", "ties", "mean_p_up"):
            need(k["paired"][arm][field] == v["paired"][arm][field], "DISTANCE_FIXED")
    for entry in (v, k):
        need(
            n <= entry["available"]["rows"] <= sum(entry["classes"][1:3]),
            "DISTANCE_OVERLAP",
        )
        for part in ("paired", "available"):
            report = entry[part]
            need(report["rows"] == report["up"] + report["down"], "DISTANCE_ROWS")
            for which in (*w.ARMS, "last"):
                z = report[which]
                num = report["up"] * report["down"]
                need(
                    z["pairs"] == num
                    and 0 <= z["wins2"] <= 2 * num
                    and z["auc"] == (z["wins2"] / (2 * num) if num else None),
                    "DISTANCE_AUC",
                )
    if minute == 60:
        times = np.asarray(item["timing"])
        need(
            times.shape == (11, 11)
            and times.sum() == n
            and not np.tril(times, -1).any()
            and np.trace(times) == item["same_lead"]
            and item["flips"]["rows"] == item["flipped"]
            and item["stable"]["rows"] == n - item["flipped"],
            "DISTANCE_TIME",
        )
        for arm in (*w.ARMS, "last"):
            hits = item["flips"][arm]
            same = item["stable"][arm]
            need(
                v["paired"][arm]["correct"] == same["correct"] + hits["correct"]
                and k["paired"][arm]["correct"]
                == same["correct"] + item["flipped"] - hits["correct"] - hits["ties"],
                "DISTANCE_SWITCH",
            )
    return True


def verify_prices(tape, issue, clock, small, unit):
    """Check both label ledgers independently against exact M5 bar timestamps.

    Vectorize across leads within chunks. Scheduled closures do not end an open
    prefix. A missing scheduled open does. Anchor-only rows have zero exposure.
    """
    need(
        np.array_equal(small["anchor_known"], unit["anchor_known"])
        and np.array_equal(small["atr_asof"], unit["atr_asof"])
        and np.isfinite(small["atr_asof"]).all()
        and (small["atr_asof"] > 0).all(),
        "DISTANCE_ATR",
    )
    offset = np.arange(1, a.risk.H + 1, dtype=np.int64) * a.base.BAR
    for sl in a.batches(len(issue)):
        times = issue[sl, None] + offset
        idx = np.searchsorted(tape.issue_ns, times).clip(max=len(tape.issue_ns) - 1)
        present = tape.issue_ns[idx] == times
        opened = clock[sl].numpy()
        need(not (present & ~opened).any(), "DISTANCE_CLOSED")
        anchor = tape.ohlc[idx[:, 0], 3]
        known = present[:, 0] & np.isfinite(anchor) & (anchor > 0)
        need(np.array_equal(small["anchor_known"][sl], known), "DISTANCE_ANCHOR")
        prefix = (
            np.logical_and.accumulate(~opened[:, 1:] | present[:, 1:], axis=1)
            & known[:, None]
        )
        observed = prefix & present[:, 1:]
        end = np.where(observed.any(1), 1 + prefix.sum(1), 0)
        unit_size = small["atr_asof"][sl, None]
        up = (tape.ohlc[idx[:, 1:], 1] - anchor[:, None]) / unit_size
        down = (anchor[:, None] - tape.ohlc[idx[:, 1:], 2]) / unit_size
        for dist, z in ((0.5, small), (1.0, unit)):
            codes = np.where(observed, (up >= dist) + 2 * (down >= dist), 0)
            j = np.argmax(codes != 0, axis=1)
            hit = codes[np.arange(len(j)), j]
            lead = np.where(hit, j + 2, 0)
            outcome = np.where(hit, hit, np.where(end == a.risk.H, 0, -1))
            need(
                np.array_equal(z["outcome"][sl], outcome)
                and np.array_equal(z["event_lead"][sl], lead)
                and np.array_equal(z["risk_end_lead"][sl], np.where(hit, lead, end)),
                f"DISTANCE_RAW_{dist}_{sl.start}",
            )
            # Reconstruct adverse ranges for unique first hits. Only the open
            # of the crossing bar is necessarily before the extreme.
            i = np.flatnonzero((hit == 1) | (hit == 2))
            if len(i):
                adverse_move = np.where((hit[i] == 1)[:, None], down[i], up[i])
                prior = observed[i] & (np.arange(a.risk.H - 1) < j[i, None])
                previous = np.maximum(0.0, np.where(prior, adverse_move, 0.0).max(1))
                op = tape.ohlc[idx[i, j[i] + 1], 0]
                at_open = (
                    np.where(hit[i] == 1, anchor[i] - op, op - anchor[i])
                    / unit_size[i, 0]
                )
                lower = np.maximum(previous, at_open)
                upper = np.maximum(previous, adverse_move[np.arange(len(i)), j[i]])
                marks = z["risk_mark_atr"][sl][i, hit[i] - 1]
                need(
                    np.array_equal(marks, np.stack((lower, upper), 1)),
                    f"DISTANCE_ADVERSE_{dist}_{sl.start}",
                )
    return True
