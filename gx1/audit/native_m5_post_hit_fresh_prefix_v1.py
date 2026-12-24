"""Qualify the three mature fresh-hour TRAIN prefixes from a single source read."""

import math
import sys
from pathlib import Path
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_fresh_return_v1 as prev
from gx1.audit import native_m5_post_hit_prefix_v1 as prefix
from gx1.models.native_m5_fresh_first_v1 import first_nll

h, ref, read, need, diag, boot = (
    prev.h,
    prev.ref,
    prev.read,
    prev.need,
    prev.diag,
    prev.boot,
)
hour = prev.x.hour
a, moves, task = hour.a, hour.moves, hour.task
NAME = "M5_FIRST_PASSAGE_POST_HIT_FRESH_PREFIX_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="676c66e14f93049f2b46316a8bfa11d3aa66db59abcabad24dabb111102da35d",
)
FILE = "FRESH_FIRST.npz"
YEARS = (2021, 2022, 2023)


def protocol():
    return dict(
        scope="FRESH_PREFIX 001. Qualify the fresh conditional first side on mature chronological TRAIN before 2022, 2023 and 2024 together. One source pass. Match the native 2021 path and frozen 2022-23 target digests. Check every old row, batch tail, masked loss and logit derivative. Save one int8 side per issue. No sequence forwards, updates, DEV, TEST or scaling.",
        target=task.specification(),
        side="From each issue close at one issue ATR14. Require twelve observed M5 bars. UP first 1, DOWN first 0. Mask incomplete, neither and same-bar firsts as -1 for this loss only.",
        control="Match annual source and issue hashes, recent chronological schedules, strict 24h purge, first leads and reloaded labels. Stop on any difference. Require both sides per prefix. Compute the prior within each cut only.",
        loss="Conditional BCE, sum per nominal batch of 256. Check each logit derivative against closed form within 1e-14 and summed loss within 1e-12 relative including every tail. No encoder or economic inference.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, p = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    w = p["current_work"]
    g = w["direction_low_adverse_work"]["paired_path_goal"]
    evidence = [q["host_observation"]]

    def closed(tag):
        item = g["evidence"]["post_hit_" + tag]
        name = Path(item["terminal"]["path"]).parent.name
        lane = hour.pool.scored.check.closed(p, name, item["terminal"])
        for k in ("terminal", "plan", "result", "final_archive"):
            need(lane[k] == item[k], "PREFIX_BINDING")
            if tag != "fresh_return":
                evidence.append(lane[k])
        if tag in ("fresh_return", "rolling_hour", "spread_initial"):
            diag.context.archive_verified(
                lane["final_archive"], lane["plan"], "FINAL", name=name
            )
        else:
            # We only consume the frozen schedules, never checkpoint payloads.
            archive = read(lane["final_archive"])
            need(
                archive["plan"] == lane["plan"]
                and archive["independent_member_readback"],
                "PREFIX_ARCHIVE",
            )
        return lane

    parent = closed("fresh_return")
    pl, out = read(parent["plan"]), read(parent["result"])
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == g["direction_program"]["first_comparison"]
        and not g["direction_program"]["launch_authority"]
        and not g["direction_program"]["decade"]["scaling_authorized"]
        and not g["direction_program"]["regime_robustness"]["scale_authority"]
        and w["latest_terminal"] == parent["terminal"] == PARENT
        and parent["result"]
        == g["direction_program"]["decade"]["fresh_return_evidence"]
        and pl["protocol"] == prev.protocol()
        and out["plan"] == parent["plan"]
        and out["decision"] == prev.verdict(out["pages"])
        and out["decision"]["status"] == "FAIL"
        and out["source_unchanged"]
        and not out["test_data_used"]
        and not out["optimizer_updates"]
        and pl["maximum_invocations"] == 1
        and not any(
            pl[k]
            for k in (
                "training_authorized",
                "dev_scored",
                "TEST_authorized",
                "selection",
                "output_names",
                "model_forwards",
                "optimizer_updates",
            )
        ),
        "PREFIX_PARENT",
    )
    roll = closed("rolling_hour")
    rp, record = read(roll["plan"]), read(roll["result"])
    spread = read(closed("spread_initial")["plan"])
    axes = {str(y): spread["axes"][str(y)] for y in YEARS}
    inputs = {f"year={y}": pl["inputs"][f"year={y}"] for y in range(2009, 2025)}
    need(
        record["decision"] == {"status": "TARGET_ONLY"}
        and rp["protocol"] == hour.protocol()
        and all(pl[k] == rp[k] for k in ("source_spec", "source_metadata"))
        and all(rp["inputs"][k] == v for k, v in inputs.items())
        and all(axes[y] == rp["folds"][y]["axis"] for y in ("2022", "2023")),
        "PREFIX_SOURCE",
    )
    folds = {}
    for cut in prefix.CUTS:
        schedule = read(closed("f" + str(cut)[2:] + "r")["plan"])["schedule"]
        axis = spread["chronology"][str(cut)]["recent"]
        need(
            schedule
            == spread["schedules"][f"{cut}_recent"]
            == prefix.init.cold.batches(axes, axis),
            "PREFIX_FROZEN",
        )
        folds[str(cut)] = dict(schedule=schedule, axis=axis)
    return dict(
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
        evidence=evidence + [pl["source_spec"]["manifest"], pl["label_result"]],
        axes=axes,
        folds=folds,
        inputs=inputs,
        years=list(YEARS),
        output_names=[FILE],
        frozen_targets={
            y: record["pages"][y]["target_sha256"] for y in ("2022", "2023")
        },
        **{
            k: pl[k]
            for k in (
                "source_spec",
                "source_metadata",
                "label_result",
                "maximum_invocations",
                "optimizer_updates",
                "training_authorized",
                "model_forwards",
                "dev_scored",
                "TEST_authorized",
                "selection",
            )
        },
    )


def sides(z):
    full = z["seen"].all(1)
    state = z["state"]
    side = np.select(
        [full & np.isin(state, (1, 3)), full & np.isin(state, (2, 4))], [1, 0], -1
    ).astype(np.int8)
    up, down = z["first"].T
    valid = full & (up != down)
    need(
        np.all(z["first"][full] >= 0)
        and np.array_equal(valid, side >= 0)
        and np.array_equal(
            side[valid], ((down == 0) | ((up > 0) & (up < down)))[valid]
        ),
        "PREFIX_FIRST",
    )
    return side


def check_batches(side, schedule):
    visits = prefix.visits(schedule)
    masked, down, up = np.bincount(side + 1, minlength=3).tolist()
    need(
        min(down, up) > 0 and a.B == 256 and sum(x[-1] for x in visits) == len(side),
        "PREFIX_SUPPORT",
    )
    base = math.log(up / down)
    prob = up / (down + up)
    start = 0
    losses = []
    max_diff = 0.0
    for *_, n in visits:
        y = torch.from_numpy(side[start : start + n]).long()
        logit = torch.full((n,), base, dtype=torch.double, requires_grad=True)
        loss = first_nll(logit, y, nominal_batch_rows=a.B)
        (grad,) = torch.autograd.grad(loss, logit)
        expected = ((prob - y.double()) / a.B).masked_fill(y < 0, 0.0)
        diff = (grad - expected).abs().max().item()
        need(diff <= 1e-14 and not grad[y < 0].count_nonzero(), "PREFIX_GRADIENT")
        max_diff = max(max_diff, diff)
        losses.append(loss.item())
        start += n
    total = math.fsum(losses)
    need(
        math.isclose(
            total,
            (-up * math.log(prob) - down * math.log1p(-prob)) / a.B,
            rel_tol=1e-12,
        ),
        "PREFIX_NLL",
    )
    return dict(
        rows=start,
        batches=len(visits),
        tails=[b["tail"] for b in schedule],
        masked=masked,
        down=down,
        up=up,
        prior_up=prob,
        nll_sum=total,
        max_gradient_error=max_diff,
        side_sha256=moves.decade.digest(side),
    )


def verdict(pages):
    need(
        set(pages) == set(map(str, prefix.CUTS))
        and all(
            x["down"] + x["up"] + x["masked"] == x["rows"]
            and min(x["down"], x["up"]) > 0
            and x["prior_up"] == x["up"] / (x["down"] + x["up"])
            and x["max_gradient_error"] <= 1e-14
            for x in pages.values()
        ),
        "PREFIX_PAGES",
    )
    need(
        sum(x["rows"] for x in pages.values()) == 424746
        and sum(x["batches"] for x in pages.values()) == 1661
        and pages["2024"]["rows"] == 212420,
        "PREFIX_TOTALS",
    )
    return dict(status="TARGET_ONLY", unique_rows=212420, visits=424746, batches=1661)


def measure(p, guard):
    torch.set_num_threads(1)
    t, prices, atr = moves.size_source(p, guard)
    annual = {}
    parts = []
    for key, axis in sorted(p["axes"].items()):
        rows = np.arange(
            axis["first_source_row"], axis["last_source_row"] + 1, dtype=np.int64
        )
        need(moves.decade.year_axis(key, rows, t[rows]) == axis, "PREFIX_YEAR")
        cut = int(a.base.year_bounds(int(key))[1])
        z = task.targets(t, prices, rows, atr[rows], cutoff=cut)
        digest = hour.old.r.w.digest(z)
        if key == "2021":
            tape = hour.source.native.build_native_m5_targets(
                t - task.BAR,
                prices,
                source_ref=p["source_spec"]["manifest"],
                cutoff_ns=moves.decade.END,
            )
            hour.compare(tape, rows, atr[rows], z, cut)
            del tape
        else:
            need(digest == p["frozen_targets"][key], "PREFIX_DIGEST")
        parts.append(sides(z))
        full = z["seen"].all(1)
        annual[key] = dict(
            target_sha256=digest,
            incomplete=int((~full).sum()),
            full_states=np.bincount(z["state"][full], minlength=6).tolist(),
        )
    return finish(p, guard, t, annual, parts)


def finish(p, guard, t, annual, parts, *, touch=None):
    filename, field = (touch.FILE, "touch") if touch else (FILE, "side")
    check = touch.check_batches if touch else check_batches
    decide = touch.verdict if touch else verdict
    side = np.concatenate(parts)
    pages = {}
    for key, entry in p["folds"].items():
        rows = moves.starts.fit_axis(entry["axis"], int(key), "recent", t)
        need(
            rows[0] == p["axes"]["2021"]["first_source_row"]
            and rows[-1] + 1 + entry["axis"]["excluded_tail"]
            == p["axes"][str(int(key) - 1)]["last_source_row"] + 1,
            "PREFIX_PURGE",
        )
        pages[key] = check(side[: len(rows)], entry["schedule"])
    decision = decide(pages)
    item = a.save(p, filename, {field: side})
    loaded = a.load_named(item["arrays"], guard, (field,))[field]
    need(
        loaded.dtype == np.int8
        and np.array_equal(loaded, side)
        and len(side) == decision["unique_rows"]
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"]
        and set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()} | {str(Path(p["output_root"]) / filename)},
        "PREFIX_COMPLETE",
    )
    return dict(
        outputs={filename: item},
        annual=annual,
        pages=pages,
        decision=decision,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "PREFIX_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "PREFIX_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
