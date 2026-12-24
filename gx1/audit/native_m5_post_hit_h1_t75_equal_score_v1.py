"""Matched equal-start readout against the original frozen 0.75 hourly predictions."""

import sys

import numpy as np

from gx1.audit import native_m5_post_hit_h1_t75_score_v1 as baseline

score, paths, scale, metrics = baseline.score, baseline.paths, baseline.scale, baseline.metrics
h, read, ref, need = score.h, score.read, score.ref, score.need
diag, cuda, boot = score.diag, score.cuda, score.boot
FILES, YEARS = score.FILES, score.YEARS
CALLS = score.CALLS + 2 * len(YEARS)
rolling_pairs = paths.rolling_pairs
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_EQUAL_SCORE_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
TERMINALS = {
    "h1t75eq23r": "e3e010d7084ddde42b29a39ea9cf326fdd1c01be31614081efc5b4af7ea3a8ca",
    "h1t75eq24r": "3ac2c655d9bc6fcd31263a094aaa2ff303598ce7897f6492457a19630bcaebe3",
}
PARENT = FIT = dict(
    path=str(h.EVIDENCE / score.fit.run.ROLES["h1t75eq24r"] / "TERMINAL.json"),
    sha256=TERMINALS["h1t75eq24r"],
)
REFERENCE = dict(
    path=str(baseline.ROOT / "TERMINAL.json"),
    sha256="501b8d631de1ef9f9418854fa27b159966454af0a92c31f3092607cadfb264ae",
)


def protocol():
    return dict(
        baseline.protocol(),
        equal_start=True,
        hypothesis="Equal initial odds reduce absolute UP bias and improve accuracy and balanced accuracy on unique first hits against the original shared arm. Require every original gate.",
        estimate="Repeat only the six short final batches at fixed size 256 for touch logits. Keep the original outputs and 2370 second cap.",
    )


def plan():
    p = score.plan(job=sys.modules[__name__])
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    d = goal["direction_program"]["decade"]
    lane = score.scored.check.closed(policy, baseline.NAME, REFERENCE)
    original, result = read(lane["plan"], baseline.PLAN), read(lane["result"])
    need(
        lane["result"] == d["h1_t75_equal_reference"] == d["h1_t75_score_evidence"]
        and result["plan"] == lane["plan"]
        and result["control_exact"] and result["source_unchanged"] and not result["test_data_used"]
        and original["name"] == baseline.NAME and original["protocol"] == baseline.protocol()
        and p["protocol"]["target"] == original["protocol"]["target"]
        and all(p[k] == original[k] for k in (
            "axes", "source_spec", "source_metadata", "label_result", "snapshot", "execution",
            "frozen_targets", "m5_targets", "scale_result", "short_control", "output_names",
        )),
        "T75_EQUAL_REFERENCE",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=baseline.NAME)
    for year, file in zip(metrics.YEARS, FILES, strict=True):
        fold = p["folds"][year]
        training = read(fold["train"])
        counts = training["pages"][year]["counts"]
        need(
            training["equal_start"] and p["axes"][year]["rows"] % score.a.B
            and fold["prior"] == [pos / (neg + pos) for neg, pos in counts]
            and all(fold[k] == original["folds"][year][k] for k in ("axis", "file", "plan", "result", "prior")),
            "T75_EQUAL_FOLD:" + year,
        )
        item = result["outputs"][file]["arrays"]
        h.typed(item, baseline.ROOT / file)
        p["inputs"]["previous_" + year] = item
    need(len(p["inputs"]) == len({v["path"] for v in p["inputs"].values()}) == 32, "T75_EQUAL_FILES")
    p["previous_result"] = lane["result"]
    p["evidence"].extend((REFERENCE, lane["plan"], lane["result"], lane["final_archive"]))
    return p


def reference_logits(p, guard, key, rows, issue):
    data = score.a.load_named(p["inputs"]["previous_" + key], guard, score.KEYS)
    need(
        np.array_equal(data["rows"], rows) and np.array_equal(data["issue"], issue),
        "T75_EQUAL_ISSUE:" + key,
    )
    return data["shared_fresh"]


def measure(p, guard):
    return score.measure(p, guard, job=sys.modules[__name__])


def check_result(out, p):
    score.check_result(out, p, job=sys.modules[__name__])
    baseline.check_touch(out, p)
    previous = read(p["previous_result"])
    need(out["reduced"] == previous["reduced"], "T75_EQUAL_OUTCOMES")
    for year, page in out["starts"]["pages"].items():
        old = previous["fresh"]["pages"][year]["all"]
        new = out["fresh"]["pages"][year]["all"]
        need(
            all(page[k] == new[k] == old[k] for k in ("rows", "n", "up", "down"))
            and all(
                page[arm][k] == data[k]
                for arm, data in (("previous", old["shared"]), ("control", new["control"]), ("shared", new["shared"]))
                for k in ("n", "up", "up_calls", "correct", "ties", "accuracy", "balanced", "recall_up", "recall_down", "auc")
            )
            and page["won"] - page["lost"] == new["shared"]["correct"] - old["shared"]["correct"],
            "T75_EQUAL_RECONCILE:" + year,
        )
    return True
