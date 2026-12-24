"""Score both hourly touch forecasts at 0.75 on the frozen later TRAIN calendars."""

import sys

from gx1.audit import native_m5_post_hit_h1_score_v1 as baseline
from gx1.audit import native_m5_post_hit_h1_t75_v1 as paths
from gx1.audit import native_m5_post_hit_h1_t75_metrics_v1 as metrics

score, scale = baseline.score, baseline.scale
h, read, ref, need = score.h, score.read, score.ref, score.need
diag, cuda, boot = score.diag, score.cuda, score.boot
FILES, CALLS, YEARS = score.FILES, score.CALLS, score.YEARS
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_SCORE_20261224_002"
STOP = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_SCORE_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
TERMINALS = {
    "h1t7523r": "ab2dce0df76a6afc4e883a86315f481c269cb4ab883c0276b2bca9e19a54c01e",
    "h1t7524r": "6bfd5022b2be26bcbbf228b0a94c64f1142c804b511b8c297c49f69885105bdc",
}
PARENT = dict(
    path=str(h.EVIDENCE / STOP / "GUARD_STOP.json"),
    sha256="852a7d94e48ef1937e4d634080795ad83d3e02400e4297f8c02ec30526359d84",
)
FIT = dict(
    path=str(h.EVIDENCE / score.fit.run.ROLES["h1t7524r"] / "TERMINAL.json"),
    sha256=TERMINALS["h1t7524r"],
)
REFERENCE = dict(
    path=str(baseline.ROOT / "TERMINAL.json"),
    sha256="d52afa74ed66859c544a467f8a098f30360f6e1e87398bd951697888507dc04a",
)


def protocol():
    return dict(
        baseline.protocol(),
        target=paths.protocol()["side"],
        recipe=score.train.recipe(True, touch=True),
        hypothesis="Shared marginal training improves both touch probabilities and direction beyond symmetric activity and the detached control.",
        checks="Verify original outputs, M5 and H1 target digests and earlier fold frequencies. Reconstruct both 0.75 leads from raw prices. Use the unscaled H1 ATR for quiet and previous moves.",
        ranking="UP minus DOWN probability on unique firsts. Ties miss. Neither forecast is conditional on a first hit. No joint or reversal probability is inferred.",
        estimate="H1_SCORE took 1025 seconds for the same six model passes and original controls. Keep the 2370 second cap.",
    )


def plan():
    p = score.plan(job=sys.modules[__name__])
    previous = read(REFERENCE)
    original = read(previous["plan"], baseline.PLAN)
    need(
        previous["status"] == "COMPLETE"
        and previous["source_unchanged"] and not previous["test_data_used"]
        and original["name"] == baseline.NAME
        and all(
            p[k] == original[k] for k in (
                "axes", "source_spec", "source_metadata", "label_result", "snapshot",
                "frozen_targets", "m5_targets", "scale_result", "short_control",
            )
        )
        and sum(v["rows"] for v in p["axes"].values()) == 212508,
        "T75_SCORE_REFERENCE",
    )
    for year, fold in p["folds"].items():
        page = read(fold["train"])["pages"][year]
        need(
            fold["prior"] == [positive / (negative + positive) for negative, positive in page["counts"]]
            and len(fold["prior"]) == 2
            and all(fold[k] == original["folds"][year][k] for k in ("axis", "file", "plan", "result")),
            "T75_SCORE_PRIOR:" + year,
        )
    policy = read(ref(h.POLICY))
    lane = policy[STOP.lower()]
    stop = read(PARENT)
    original_run = read(stop["plan"])
    need(
        lane == policy["current_work"]["direction_low_adverse_work"][STOP.lower()]
        and lane["guard_stop"] == PARENT and lane["state"] == stop["status"] == "FAILED_CONSUMED"
        and lane["plan"] == stop["plan"] and lane["result"] is None
        and not stop["relaunch_allowed"] and stop["remaining_invocations"] == 0
        and stop["reason"] == "telemetry_unavailable"
        and not stop["worker_terminal_present"] and not stop["worker_result_present"]
        and not stop["test_data_used"] and original_run["name"] == STOP
        and p["parent_terminal"] == FIT
        and all(p[k] == original_run[k] for k in (
            "folds", "inputs", "axes", "protocol", "evaluation", "execution", "output_names",
            "source_spec", "source_metadata", "m5_targets", "frozen_targets", "parent_result",
            "snapshot", "scale_result", "label_result", "short_control",
        )),
        "T75_SCORE_GUARD_STOP",
    )
    diag.context.archive_verified(lane["guard_stop_archive"], stop["plan"], "GUARD_STOP_FINAL", name=STOP)
    p["previous_stop"] = PARENT
    p["evidence"].extend((REFERENCE, previous["plan"], PARENT, stop["plan"], lane["guard_stop_archive"]))
    return p


def measure(p, guard):
    return score.measure(p, guard, job=sys.modules[__name__])


rolling_pairs = paths.rolling_pairs


def check_result(out, p):
    score.check_result(out, p, job=sys.modules[__name__])
    return check_touch(out, p)


def check_touch(out, p):
    frozen = read(p["scale_result"])["paths"]
    need(
        set(out["reduced"]) == set(out["rolling_pairs"]) == set(metrics.YEARS),
        "T75_SCORE_YEARS",
    )
    for year, file in zip(metrics.YEARS, FILES, strict=True):
        old = frozen[year]["h1"]
        report = out["reduced"][year]
        counts = out["fresh"]["pages"][year]["all"]
        headers = out["outputs"][file]["array_headers"]
        need(
            counts["rows"] == old["rows"] == report["full"] + report["incomplete"]
            and counts["incomplete"] == old["incomplete"] == report["incomplete"]
            and report["quiet"] == old["local_flat"]
            and counts["n"] == report["unique"] == old["n"] + report["delta_unique"]
            and counts["up"] == report["first_up"] and counts["down"] == report["first_down"]
            and all(counts["occurrence"][k] == report[k] for k in ("up", "down"))
            and counts["states"]["same_bar"] == report["ambiguous"]
            and all(counts["states"][k] == report[k] for k in (
                "up_only", "down_only", "up_down", "down_up", "neither"
            ))
            and all(counts["after"][k]["full"] == old["after"][k]["full"] for k in ("up", "down"))
            and all(
                headers[k]["shape"] == [counts["rows"], 2] and headers[k]["dtype"] == "<f8"
                for k in ("control_fresh", "shared_fresh")
            ),
            "T75_SCORE_COUNTS:" + year,
        )
        baseline.check_pairs(out["rolling_pairs"][year], counts)
    need(set(out["fresh"]["bounds"]) == set(metrics.PRIMARY), "T75_SCORE_BOUNDS")
    pooled = out["fresh"]["pages"]["pooled"]["all"]
    need(
        pooled["rows"] == 212508 and pooled["incomplete"] == 9321
        and sum(pooled["states"].values()) == 203187,
        "T75_SCORE_POOLED",
    )
    return True
