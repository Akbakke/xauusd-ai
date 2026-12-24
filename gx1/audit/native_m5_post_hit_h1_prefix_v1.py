"""Verify closed H1 distances before any update of a rolling first-side head."""

import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_fresh_prefix_v1 as old
from gx1.audit import native_m5_post_hit_fresh_scale_v1 as scale
from gx1.audit import native_m5_post_hit_rolling_readout_v1 as v

h, ref, read, need, diag, boot = old.h, old.ref, old.read, old.need, old.diag, old.boot
FILE, YEARS, verdict = old.FILE, old.YEARS, old.verdict
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_PREFIX_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(h.EVIDENCE / "M5_FIRST_PASSAGE_H1CAL_20261223_004" / "TERMINAL.json"),
    sha256="2879c529da4f9e992c9c8cfce58afed28fcbb4c9c2249a4b851439a147737ee9",
)


def protocol():
    return dict(
        old.protocol(),
        scope="H1_PREFIX 001. Only change the first-touch distance in FRESH_PREFIX. Reuse all three mature TRAIN schedules, labels only. No sequence forwards, updates, DEV, TEST or scaling.",
        target=v.recipe(v.r.H1READ)["target"],
        side="Each M5 close, one latest closed H1 ATR14. Same 12 observed future M5 bars. Unique UP first 1, DOWN first 0. Incomplete, neither or simultaneous -1.",
        control="Recover M5 targets and schedules. Verify H1 close time, price, ATR, raw first leads and both orders. Match H1 scale targets for 2022 and 2023. Check the original loss, tails, purge and own earlier prior for each cut.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, p = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = p["current_work"]
    g = work["direction_low_adverse_work"]["paired_path_goal"]
    program = g["direction_program"]
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and not q["real_models_or_data_loaded"]
        and q["cases_passed"] > 0
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and work["latest_terminal"] == PARENT,
        "H1_PREFIX_SCOPE",
    )
    evidence = [q["host_observation"]]

    def closed(name, tag):
        link = g["evidence"]["post_hit_" + tag]
        lane = v.pool.scored.check.closed(p, name, link["terminal"])
        pl, out = read(lane["plan"]), read(lane["result"])
        need(
            lane["result"] == program["decade"][tag + "_evidence"]
            and all(lane[k] == link[k] for k in ("plan", "result", "final_archive"))
            and out["plan"] == lane["plan"]
            and out["claim"] == lane["claim"]
            and out["source_unchanged"]
            and not out["payload"]["denied_attempts"]
            and pl["maximum_invocations"] == 1
            and not pl["TEST_authorized"]
            and not any(
                out[k]
                for k in (
                    "selection",
                    "dev_scored",
                    "test_data_used",
                    "scaling_authorized",
                )
            ),
            "H1_PREFIX_EVIDENCE:" + tag,
        )
        diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=name
        )
        evidence.extend(
            lane[k] for k in ("terminal", "plan", "claim", "result", "final_archive")
        )
        return lane, pl, out

    parent, _, last = closed(v.r.boot.H1CAL, "h1cal_004")
    _, pl, base = closed(old.NAME, "fresh_prefix")
    _, sp, geometry = closed(scale.NAME, "fresh_scale")
    need(
        parent["terminal"] == PARENT
        and parent["result"]["sha256"]
        == "3c5684437d068698ffad6693b899e82456eba527d04d439d6f776e7f7712d937"
        and last["decision"]["status"] == "FAIL"
        and not last["sequence_updates"]
        and pl["protocol"] == old.protocol()
        and base["decision"] == verdict(base["pages"])
        and scale.check_result(geometry, sp)
        and geometry["decision"]["status"] == "GEOMETRY_ONLY"
        and len(pl["inputs"]) == 16
        and all(sp["inputs"][k] == a for k, a in pl["inputs"].items())
        and all(
            sp[k] == pl[k] for k in ("source_metadata", "source_spec", "label_result")
        )
        and pl["years"] == list(YEARS)
        and pl["output_names"] == [FILE]
        and all(pl["axes"][y] == sp["axes"][y] for y in ("2022", "2023"))
        and not any(
            pl[k]
            for k in (
                "training_authorized",
                "model_forwards",
                "optimizer_updates",
                "dev_scored",
                "selection",
            )
        ),
        "H1_PREFIX_SOURCE",
    )
    for cut, entry in pl["folds"].items():
        original = read(g["evidence"]["post_hit_f" + cut[2:] + "r"]["plan"])
        need(
            entry["schedule"]
            == original["schedule"]
            == old.prefix.init.cold.batches(pl["axes"], entry["axis"]),
            "H1_PREFIX_SCHEDULE",
        )
    return dict(
        pl,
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
        evidence=evidence + pl["evidence"],
        m5_targets={y: a["target_sha256"] for y, a in base["annual"].items()},
        frozen_targets={y: geometry["h1_target_sha256"][y] for y in ("2022", "2023")},
    )


def t75(t, prices, rows, atr, cutoff, z, *, return_targets=False):
    """Compare 0.75 with 1.00 closed H1 ATR at the very same M5 issues."""
    from gx1.audit import native_m5_post_hit_h1_touch_v1 as touch

    distance = 0.75 * atr
    new = old.task.targets(t, prices, rows, distance[rows], cutoff=cutoff)
    need(
        all(np.array_equal(z[k], new[k]) for k in ("opened", "seen")),
        "TOUCH75_COVERAGE",
    )
    for k in ("first", "observed"):
        hit = z[k] > 0
        need(
            np.all((new[k][hit] > 0) & (new[k][hit] <= z[k][hit])),
            "TOUCH75_INCLUSION",
        )
    check = v.h1_expected(
        new, rows, t[rows], prices, distance, slice(None), count_events=True
    )
    unique = len(check["multiplicity"])
    need(unique == int((old.sides(new) >= 0).sum()), "TOUCH75_SUPPORT")
    labels = touch.targets(new, rows, prices, distance)
    full = z["seen"].all(1)
    before, after = z["first"][full] > 0, labels[full] > 0
    up, down = (after & ~before).sum(0)
    return (new if return_targets else labels), dict(
        target_sha256=v.r.w.digest(new),
        full_states=check["full_states"],
        added_up=int(up),
        added_down=int(down),
        added_either=int((after.any(1) & ~before.any(1)).sum()),
        unique_first=unique,
        incomplete=int((~full).sum()),
    )


def first75(t, prices, rows, atr, cutoff, z):
    """Resolve ordered double hits before collapsing the two marginal targets."""
    new, audit = t75(t, prices, rows, atr, cutoff, z, return_targets=True)
    side = old.sides(new)
    neither, u, d, ud, du, same = audit["full_states"]
    need(
        np.bincount(side + 1, minlength=3).tolist() == [audit["incomplete"] + neither + same, d + du, u + ud],
        "FIRST75_ORDER",
    )
    return side, audit


def batch_support(parts, folds):
    side = np.concatenate(parts)
    result = {}
    for key, fold in folds.items():
        sizes = np.array([v[-1] for v in old.prefix.visits(fold["schedule"])])
        ends = sizes.cumsum()
        counts = np.array([np.diff(np.r_[0, (side == sign).cumsum()[ends - 1]]) for sign in (0, 1)])
        result[key] = dict(
            empty=np.flatnonzero(counts.sum(0) == 0).tolist(),
            one_sided=int(((counts > 0).sum(0) == 1).sum()),
            down=int(counts[0].sum()), up=int(counts[1].sum()),
        )
    return result


def measure(p, guard, *, touch=None, relabel=None):
    need(relabel is None or touch is not None or relabel is first75, "H1_PREFIX_RELABEL")
    old.torch.set_num_threads(1)
    t, prices, m5 = old.moves.size_source(p, guard)
    atr, closed, _ = scale.checked_h1(t, prices)
    annual, parts, comparison = {}, [], {}
    for key, axis in sorted(p["axes"].items()):
        rows = np.arange(
            axis["first_source_row"], axis["last_source_row"] + 1, dtype=np.int64
        )
        issue = t[rows]
        need(old.moves.decade.year_axis(key, rows, issue) == axis, "H1_PREFIX_AXIS")
        cutoff = int(old.a.base.year_bounds(int(key))[1])
        original = old.task.targets(t, prices, rows, m5[rows], cutoff=cutoff)
        need(v.r.w.digest(original) == p["m5_targets"][key], "H1_PREFIX_M5")
        z = old.task.targets(t, prices, rows, atr[rows], cutoff=cutoff)
        need(np.array_equal(original["seen"], z["seen"]), "H1_PREFIX_COVERAGE")
        digest = v.r.w.digest(z)
        if key != "2021":
            need(digest == p["frozen_targets"][key], "H1_PREFIX_TARGET")
        check = v.h1_expected(
            z, rows, issue, prices, atr, slice(None), count_events=True
        )
        side = old.sides(z)
        need(len(check["multiplicity"]) == int((side >= 0).sum()), "H1_PREFIX_SUPPORT")
        full = z["seen"].all(1)
        i = rows[full]
        bars = i[:, None] + np.arange(1, 13)
        span = np.maximum(prices[i, 3], prices[bars, 1].max(1)) - np.minimum(
            prices[i, 3], prices[bars, 2].min(1)
        )
        age = issue - closed[rows]
        annual[key] = dict(
            target_sha256=digest,
            full_states=check["full_states"],
            incomplete=int((~full).sum()),
            local_flat=int((span < 0.5 * atr[i]).sum()),
            same_close=int((age == 0).sum()),
            max_age_ns=int(age.max()),
        )
        if relabel is None:
            parts.append(side if touch is None else touch.targets(z, rows, prices, atr))
        else:
            labels, audit = relabel(t, prices, rows, atr, cutoff, z)
            comparison[key] = dict(audit, quiet=annual[key]["local_flat"])
            parts.append(labels)
    if touch is not None or relabel is first75:
        need(annual == read(p["reference_result"])["annual"], "TOUCH_YEAR_REPLAY")
    out = old.finish(p, guard, t, annual, parts, touch=touch)
    if relabel is not None:
        out["comparison"] = comparison
    if relabel is first75:
        out["batch_support"] = batch_support(parts, p["folds"])
    return out


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "H1_PREFIX_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "H1_PREFIX_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
