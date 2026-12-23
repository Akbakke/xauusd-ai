"""Read-only TRAIN replay of frozen close-direction and fresh first-side scores."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_fresh_score_v1 as prev
from gx1.audit import native_m5_post_hit_fresh_alignment_metrics_v1 as metrics

hour, pool, scored, a = prev.hour, prev.pool, prev.scored, prev.a
h, ref, read, need, diag, boot = (
    hour.h,
    hour.ref,
    hour.read,
    hour.need,
    hour.diag,
    hour.boot,
)
NAME = "M5_FIRST_PASSAGE_POST_HIT_FRESH_ALIGNMENT_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="561e7cde0eb53daf45fa9da6b7b35c8cafc3b1ec57ff605807790cf563dfed9e",
)
verdict = metrics.verdict


def protocol():
    return dict(
        metrics.protocol(),
        scope="FRESH_ALIGNMENT 001. Compare frozen +5 to +60 direction and first-side rankings on identical 2022-24 TRAIN M5 issues. Reproduce the original tables, rejected FRESH_SCORE and ROLLING_HOUR target hashes. No model calls or updates.",
        target=hour.task.specification(),
        estimate="One CPU source pass. ROLLING_HOUR took 364 s. Allow additional time for paired metrics.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program, ev = goal["direction_program"], goal["evidence"]
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and work["latest_terminal"] == PARENT,
        "ALIGNMENT_SCOPE",
    )
    folds, inputs, evidence = pool.folds(policy)
    for tag, job in (("fresh_score", prev), ("rolling_hour", hour)):
        item = ev["post_hit_" + tag]
        lane = scored.check.closed(policy, job.NAME, item["terminal"])
        need(
            lane["result"] == program["decade"][tag + "_evidence"]
            and all(
                lane[k] == item[k]
                for k in (
                    "plan",
                    "result",
                    "final_archive",
                    "qualification",
                    "source_archive",
                )
            ),
            "ALIGNMENT_BINDING",
        )
        diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=job.NAME
        )
    parent = ev["post_hit_fresh_score"]
    pl, out = (
        read(parent["plan"], prev.PLAN),
        read(parent["result"], prev.ROOT / "RESULT.json"),
    )
    claim = read(out["claim"], prev.ROOT / "CLAIM.json")
    need(
        parent["terminal"] == PARENT
        and policy[prev.NAME.lower()]["claim"] == out["claim"] == read(PARENT)["claim"]
        and claim["plan"] == out["plan"] == parent["plan"]
        and claim["source_archive"] == parent["source_archive"]
        and claim["remaining_invocations"] == 0
        and not claim["TEST_authorized"]
        and pl["qualification"] == parent["qualification"]
        and pl["evaluation"] == program["decade"]["fresh_first_gate"]
        and pl["maximum_invocations"] == 1
        and not pl["TEST_authorized"]
        and out["source_unchanged"]
        and prev.check_result(out, pl)
        and out["decision"] == parent["decision"]
        and out["decision"]["status"] == "FAIL",
        "ALIGNMENT_PARENT",
    )
    diag.context.archive_verified(
        parent["source_archive"], parent["plan"], "SOURCE", name=prev.NAME
    )
    roll = ev["post_hit_rolling_hour"]
    rp, truth = read(roll["plan"]), read(roll["result"])
    inputs.update({f"year={y}": rp["inputs"][f"year={y}"] for y in range(2009, 2025)})
    need(
        rp["protocol"] == hour.protocol()
        and rp["folds"] == folds
        and truth["plan"] == roll["plan"]
        and truth["source_unchanged"]
        and truth["decision"]
        == hour.verdict(truth["pages"])
        == dict(status="TARGET_ONLY")
        and {k: v["target_sha256"] for k, v in truth["pages"].items()}
        == pl["frozen_targets"]
        and all(
            rp[k] == pl[k]
            for k in ("source_spec", "source_metadata", "label_result", "years")
        )
        and rp["source_spec"]["cutoff_ns"] == hour.moves.decade.END
        and len(rp["source_spec"]["parts"]) == 16
        and rp["inputs"] == inputs
        and all(pl["inputs"][k] == v for k, v in inputs.items())
        and rp["maximum_invocations"] == 1
        and not any(
            rp[k]
            for k in (
                "training_authorized",
                "TEST_authorized",
                "selection",
                "dev_scored",
                "optimizer_updates",
                "model_forwards",
                "output_names",
            )
        ),
        "ALIGNMENT_SOURCE",
    )
    for key, file in zip(pool.WINDOWS[:-1], prev.FILES, strict=True):
        need(
            pl["axes"][key] == folds[key]["axis"]
            and all(pl["folds"][key][k] == v for k, v in folds[key].items()),
            "ALIGNMENT_FOLD",
        )
        inputs[file] = out["outputs"][file]["arrays"]
        h.typed(inputs[file], prev.ROOT / file)
    need(
        len(inputs) == len({v["path"] for v in inputs.values()}) == 22,
        "ALIGNMENT_FILES",
    )
    evidence.extend(roll[k] for k in ("terminal", "plan", "result", "final_archive"))
    evidence.extend(
        (
            q["host_observation"],
            out["claim"],
            parent["source_archive"],
            pl["source_spec"]["manifest"],
            pl["label_result"],
        )
    )
    return dict(
        rp,
        name=NAME,
        output_root=str(ROOT),
        source_commit=head,
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        expected_boot=read(q["host_observation"])["boot"],
        protocol=protocol(),
        evidence=list({v["path"]: v for v in evidence}.values()),
        inputs=inputs,
        axes=pl["axes"],
        frozen_targets=pl["frozen_targets"],
    )


def join(frozen, fresh, axis, year):
    need(
        set(frozen) == set(prev.pair.KEYS) and set(fresh) == set(prev.KEYS),
        "ALIGNMENT_KEYS",
    )
    rows, issue = frozen["rows"], frozen["issue"]
    _, stop, _ = a.base.year_bounds(int(year))
    need(
        hour.moves.decade.year_axis(str(year), rows, issue) == axis
        and axis["last_target_maturity_ns"] < stop
        and all(
            fresh[k].dtype == np.int64 and np.array_equal(frozen[k], fresh[k])
            for k in ("rows", "issue")
        )
        and frozen["side"].shape == rows.shape
        and np.isin(frozen["side"], [-1, 0, 1, 2]).all(),
        "ALIGNMENT_AXIS",
    )
    d = dict(frozen, **fresh)
    need(
        all(
            d[k].shape == rows.shape
            and d[k].dtype == np.float64
            and np.isfinite(d[k]).all()
            for k in ("recent", "shared", "control_fresh", "shared_fresh")
        ),
        "ALIGNMENT_SCORES",
    )
    return d


def check_result(out, p):
    pages, months = out["pages"], out["months"]
    need(
        p["protocol"] == protocol()
        and p["years"] == list(prev.YEARS)
        and out["target_sha256"] == p["frozen_targets"]
        and set(pages) == set(pool.WINDOWS)
        and len(months) == 36
        and all(
            pages["pooled"][k] == sum(v[k] for v in months.values())
            for k in ("n", "up", "down")
        )
        and out["decision"] == verdict(pages)
        and not any(
            out[k]
            for k in (
                "model_forwards",
                "training_authorized",
                "optimizer_updates",
                "dev_fit",
                "dev_scored",
                "test_data_used",
                "economic_edge_proven",
                "scaling_authorized",
                "selection",
                "independent_confirmation",
            )
        ),
        "ALIGNMENT_RESULT",
    )
    return True


def measure(p, guard):
    previous = read(p["parent_result"])
    t, prices, atr = hour.moves.size_source(p, guard)
    arrays, targets, hashes = {}, {}, {}
    for key, file in zip(pool.WINDOWS[:-1], prev.FILES, strict=True):
        entry = p["folds"][key]
        frozen = a.load_named(p["inputs"][entry["file"]], guard, prev.pair.KEYS)
        fresh = a.load_named(p["inputs"][file], guard, prev.KEYS)
        d = arrays[key] = join(frozen, fresh, p["axes"][key], int(key))
        rows = d["rows"]
        replay = dict(
            frozen,
            history=d["shared"],
            history_first=d["shared_first"],
            history_turn=d["shared_turn"],
            history_prior=d["recent_prior"],
        )
        need(
            np.array_equal(t[rows], d["issue"])
            and scored.tables(frozen, int(key)) == read(entry["result"])["table"]
            and scored.panel(replay, slice(None))
            == previous["pages"][key]["all"]["report"],
            "ALIGNMENT_REPLAY:" + key,
        )
        _, stop, _ = a.base.year_bounds(int(key))
        targets[key] = hour.task.targets(t, prices, rows, atr[rows], cutoff=int(stop))
        hashes[key] = prev.w.digest(targets[key])
        need(hashes[key] == p["frozen_targets"][key], "ALIGNMENT_TARGET:" + key)
    out = dict(
        metrics.evaluate(arrays, targets, previous),
        target_sha256=hashes,
        model_forwards=0,
        training_authorized=False,
        optimizer_updates=0,
        dev_fit=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        scaling_authorized=False,
        selection=False,
        independent_confirmation=False,
    )
    need(
        check_result(out, p)
        and not guard["denied_attempts"]
        and guard["physical_payload_opens"]
        == {v["path"]: 2 for v in p["inputs"].values()}
        and p["expected_boot"] == h.current_live_boot(),
        "ALIGNMENT_COMPLETE",
    )
    return out


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "ALIGNMENT_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "ALIGNMENT_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
