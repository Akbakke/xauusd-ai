"""Frozen H1 first-touch comparison at each M5 issue, with rolling rechecks."""

import sys

import numpy as np

from gx1.audit import native_m5_post_hit_fresh_score_v1 as score
from gx1.audit import native_m5_post_hit_h1_prefix_v1 as prefix


scale = prefix.scale
h, read, ref, need = score.h, score.read, score.ref, score.need
diag, cuda, boot = score.diag, score.cuda, score.boot
FILES, CALLS, YEARS = score.FILES, score.CALLS, score.YEARS
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_SCORE_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
TERMINALS = {
    "h1fresh23r": "eb60677ffd77a49f6f857f03ea50cac5d718001fd084bedb58de0b35fc2ecaf2",
    "h1fresh24r": "a44dbb9bfc0ab7b3d0e78e88bccfc704b2bd1d46158b0110d3d67fd919decbeb",
}
PARENT = dict(
    path=str(h.EVIDENCE / score.fit.run.ROLES["h1fresh24r"] / "TERMINAL.json"),
    sha256=TERMINALS["h1fresh24r"],
)


def protocol():
    return dict(
        score.protocol(),
        target=prefix.protocol()["side"],
        checks="Keep original controls. Rebuild both scales against ROLLING_HOUR and FRESH_SCALE. Use the H1 ATR already closed at the start of each prior move.",
        rolling="Descriptive only. Pair each resolved issue with the preissued prediction at the M5 close of its first hit. Require an opposite first on its own complete next hour. No pivot search, later-year spill or backdating. Rows can overlap.",
        estimate="Same 1664 CUDA calls as FRESH_SCORE (1006.5 s), plus H1 reconstruction and matched counts.",
    )


def plan():
    return score.plan(job=sys.modules[__name__])


def measure(p, guard):
    return score.measure(p, guard, job=sys.modules[__name__])


def rechecks(issue, logits, z, *, marginal=False, strict=False):
    """Count both correct calls at two different origins. This is not an entry rule."""
    side = score.metrics.prefix.sides(z)
    shape = (len(issue), 2, 2) if marginal else (len(issue), 2)
    need(
        logits.shape == shape
        and np.isfinite(logits).all()
        and np.all(np.diff(issue) > 0),
        "H1_PAIR_AXIS",
    )
    if marginal:
        p = score.blocks.prob(logits)
        calls = np.where(p[:, :, 0] == p[:, :, 1], -1, p[:, :, 0] > p[:, :, 1])
    else:
        calls = np.where(logits == 0, -1, logits > 0) if strict else logits > 0
    result = {}
    for name, up in (("up_down", 1), ("down_up", 0)):
        source = np.flatnonzero(side == up)
        lead = z["first"][source, 1 - up].astype(np.int64)
        need(((lead >= 1) & (lead <= 12)).all(), "H1_PAIR_LEAD")
        target = source + lead
        inside = target < len(issue)
        i, j = source[inside], target[inside]
        need(
            np.array_equal(issue[j] - issue[i], lead[inside] * score.hour.task.BAR),
            "H1_PAIR_TIME",
        )
        opposite = side[j] == 1 - up
        keep = z["seen"][j].all(1)
        x, y = i[opposite], j[opposite]
        report = dict(
            origins=len(source),
            in_year=len(i),
            complete=int(keep.sum()),
            opposite_first=len(x),
            distinct_rechecks=len(np.unique(y)),
        )
        if marginal:
            report["opposite_touch"] = int((keep & (z["first"][j, up] > 0)).sum())
        for col, arm in enumerate(score.metrics.ARMS):
            a, b = calls[x, col] == up, calls[y, col] == 1 - up
            report[arm] = dict(
                first=int(a.sum()), second=int(b.sum()), both=int((a & b).sum())
            )
        result[name] = report
    return result


def rolling_pairs(arrays, logits, targets):
    return {
        k: rechecks(arrays[k]["issue"], logits[k], targets[k])
        for k in score.metrics.YEARS
    }


def check_pairs(pairs, data):
    for name, key in (("up_down", "up"), ("down_up", "down")):
        record = pairs[name]
        n = record["opposite_first"]
        need(
            record["origins"] == data[key]
            and 0
            <= record["distinct_rechecks"]
            <= n
            <= record.get("opposite_touch", n)
            <= record["complete"]
            <= record["in_year"]
            <= record["origins"]
            and all(
                0 <= a["both"] <= min(a["first"], a["second"])
                and a["first"] + a["second"] - a["both"] <= n
                for a in (record[k] for k in score.metrics.ARMS)
            ),
            "H1_PAIR_COUNTS",
        )
    return True


def check_result(out, p):
    score.check_result(out, p, job=sys.modules[__name__])
    paths = read(p["scale_result"])["paths"]
    need(set(out["rolling_pairs"]) == set(score.metrics.YEARS), "H1_PAIR_YEARS")
    for year, page in out["fresh"]["pages"].items():
        data, frozen = page["all"], paths[year]["h1"]
        need(
            all(
                data[k] == frozen[k]
                for k in (
                    "rows",
                    "n",
                    "up",
                    "down",
                    "incomplete",
                    "states",
                    "occurrence",
                )
            )
            and all(
                data["after"][side][k] == n
                for side, record in frozen["after"].items()
                for k, n in record.items()
            ),
            "H1_FIRST_COUNTS",
        )
        if year == "pooled":
            continue
        check_pairs(out["rolling_pairs"][year], data)
    return True
