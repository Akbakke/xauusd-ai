"""Single-issue common component sensitivity of the frozen chronological +60 direction."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_spread_axis_v1 as origin
from gx1.audit import native_m5_post_hit_hidden_v1 as hidden

h, need, ref, read, diag, boot = (
    origin.h,
    origin.need,
    origin.ref,
    origin.read,
    origin.diag,
    origin.boot,
)
score, a, cache = origin.score, origin.a, origin.cache
NAME = "M5_FIRST_PASSAGE_POST_HIT_COMMON_MODE_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(origin.ROOT / "TERMINAL.json"),
    sha256="6618dad3f529caa27fa0f012c25221306b895f7e19fb2c0decb2e2a4bac5b5c2",
)


def protocol():
    lock = score.protocol()
    return dict(
        scope="Chronological endpoints only. Same 203026 known unequal +5 to +60 TRAIN pairs, 36 months, 50 fixed groups, 2022/23/24 separately and pooled.",
        hypothesis="The shared coordinate across 128 post-GELU activations at a single issue causes excessive UP calls at +60. Its orthogonal removal reduces bias without losing direction.",
        intervention="Subtract mean(hidden of this issue) times sum(UP minus DOWN weight) from the frozen conditional log odds at +60. Preserve bias, prior, equality probability, first and opposite predictions and all other leads. No fitted quantity or cross-issue centering.",
        panel_keys=dict(history="without_common_coordinate", recent="chronological"),
        gate=lock["locks"]["2024"]["decision"],
        base=score.fit.ten.evaluation(),
        extra="Also require both pooled loss delta upper95 below zero, lower Brier and log loss in 2024 and one earlier year, both losses below prior and AUC and balanced above .5 in 2024 and pooled. Keep Holm support rules. Any failure rejects, incomplete required support is unresolved.",
        groups=lock["groups"],
        support=lock["support"],
        uncertainty=lock["uncertainty"],
        multiplicity=lock["multiplicity"],
        resolution=lock["resolution"],
        seed=lock["seed"],
        limits="One frozen scoring contrast only. No tuning, model changes, DEV, TEST, training or scaling. Keep stratified order rejected.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    lane = score.scored.check.closed(policy, origin.NAME, PARENT)
    old, result = (
        read(lane["plan"], origin.PLAN),
        read(lane["result"], origin.ROOT / "RESULT.json"),
    )
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"]
        and program["decade"]["one_epoch_gate"] == score.fit.ten.evaluation()
        and lane["result"]
        == goal["evidence"]["post_hit_spread_axis"]["result"]
        == program["decade"]["spread_axis_evidence"]
        and result["plan"] == lane["plan"]
        and result["source_unchanged"]
        and old["protocol"] == origin.protocol()
        and result["decision"]
        == origin.verdict(result["pages"])
        == "HIDDEN_ON_NEW_AXIS"
        and result["order_rejected"]
        and not any(
            result[k]
            for k in (
                "model_forwards",
                "optimizer_updates",
                "dev_scored",
                "test_data_used",
                "scaling_authorized",
            )
        ),
        "COMMON_SCOPE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=origin.NAME
    )
    inputs = {k: v for k, v in old["inputs"].items() if not k.endswith("_spread_final")}
    need(
        len(inputs) == len({r["path"] for r in inputs.values()}) == 12, "COMMON_INPUTS"
    )
    return dict(
        old,
        name=NAME,
        source_commit=head,
        protocol=protocol(),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        inputs=inputs,
        output_root=str(ROOT),
        expected_boot=read(q["host_observation"])["boot"],
        evidence=[
            q["host_observation"],
            *old["evidence"],
            old["parent_plan"],
            old["parent_result"],
        ],
    )


def remove(raw, x, prob, weight, constant):
    common = np.full(128, weight.mean())
    term, error = origin.projections(x, prob, raw, weight, common, constant)
    trial = hidden.predict(raw, x, prob, -common)
    independent = (
        x.astype(float) - x.mean(1, dtype=float, keepdims=True)
    ) @ weight + constant
    need(
        np.allclose(raw - trial, term, rtol=0, atol=1e-12)
        and np.max(abs(trial - independent)) < 1e-5,
        "COMMON_PROJECTION",
    )
    return trial, dict(
        replay_error=error,
        weight_sum=float(weight.sum()),
        mean=float(term.mean()),
        sd=float(term.std()),
        sign_changes=int((np.sign(raw) != np.sign(trial)).sum()),
    )


def decide(out):
    base = score.decision(out["pages"], out["months"], out["short"], out["holm"])
    stops = list(base["stops"])
    improved = {}
    for year, page in out["pages"].items():
        d = page["all"]["report"]["direction"]
        x, y = d["history"], d["recent"]
        improved[year] = all(x[k] < y[k] for k in ("brier", "log_loss"))
        if year in ("pooled", "2024"):
            for k in ("brier", "log_loss"):
                if x[k] >= d["recent_prior"][k]:
                    stops.append(year + "_prior_" + k)
            for k in ("auc", "balanced"):
                if x[k] <= 0.5:
                    stops.append(year + "_" + k + "_floor")
    if not improved["2024"] or not (improved["2022"] or improved["2023"]):
        stops.append("annual_losses")
    for k in ("brier", "log_loss"):
        ci = out["delta"]["pooled"].get(k)
        if not ci or ci["upper95"] >= 0:
            stops.append("pooled_bound_" + k)
    return dict(base, stops=stops, status="REJECT" if stops else base["status"])


def measure(p, guard):
    arrays, masks, parts = {}, {}, {}
    for year, file, source in zip(score.YEARS, score.FILES, cache.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        old = a.load_named(p["inputs"][entry["file"]], guard, score.pair.KEYS)
        lead = a.load_named(p["inputs"][file], guard, score.KEYS)
        saved = a.load_named(p["inputs"][source], guard, cache.KEYS)
        need(
            all(
                np.array_equal(v[k], old[k])
                for k in ("rows", "issue")
                for v in (lead, saved)
            )
            and score.pair.init.decade.year_axis(key, old["rows"], old["issue"])
            == entry["axis"]
            and score.scored.tables(old, year) == read(entry["result"])["table"],
            "COMMON_ROWS",
        )
        fold = read(entry["plan"])
        masks[key] = dict(score.blocks.masks(old, fold["cuts"], fold["limits"]))
        weight, prior, bias = origin.prev.head(p, key, "recent", guard)
        need(np.all(old["recent_prior"] == prior), "COMMON_PRIOR")
        trial, parts[key] = remove(
            old["recent"], saved["hidden"], saved["probs"], weight, prior + bias
        )
        arrays[key] = dict(
            old,
            history=trial,
            history_prior=old["recent_prior"],
            history_first=old["recent_first"],
            history_turn=old["recent_turn"],
            spread_short=lead["control_short"],
            control_short=lead["control_short"],
            short_side=lead["short_side"],
        )
    out = score.compare(arrays, masks)
    out["decision"] = decide(out)
    need(
        len(out["months"]) == 36
        and out["holm"]["family"] == 1000
        and out["pages"]["pooled"]["all"]["report"]["direction"]["history"]["n"]
        == 203026
        and all(
            g["report"]["path"]["history"] == g["report"]["path"]["recent"]
            for page in out["pages"].values()
            for g in page.values()
        )
        and all(
            v["history"] == v["recent"]
            for s in out["short"].values()
            for v in s.values()
        )
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()},
        "COMMON_COMPLETE",
    )
    return dict(
        out,
        parts=parts,
        panel_keys=protocol()["panel_keys"],
        order_rejected=True,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "COMMON_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "COMMON_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
