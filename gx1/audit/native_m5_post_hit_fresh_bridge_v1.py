"""Separate the change of close anchor from the change to a rolling first touch."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_fresh_alignment_v1 as prev
from gx1.audit import native_m5_post_hit_fresh_bridge_metrics_v1 as metrics

h, ref, read, need, diag, boot = prev.h, prev.ref, prev.read, prev.need, prev.diag, prev.boot
hour, pool, a, score = prev.hour, prev.pool, prev.a, prev.prev
NAME = "M5_FIRST_PASSAGE_POST_HIT_FRESH_BRIDGE_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="d8ce9c820aaea7d4c508f1c4a139a79c5e418a57162ee7d6b8bde86ddbc81435",
)
verdict = metrics.verdict
BANDS = ("below_half", "half_to_one", "at_least_one")
FLAGS = (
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


def protocol():
    return dict(
        metrics.protocol(),
        scope="FRESH_BRIDGE 001. Reuse 2022-24 TRAIN PAIRED scores and exact rolling targets. Reconcile FRESH_SCORE populations and FRESH_ALIGNMENT months before the paired comparison. No model or update.",
        target=hour.task.specification(),
        clock="Exact close times. A requires +5 and +60, B issue and +60. Keep equality separate from missing. C requires all 12 bars and a unique first side at one issue ATR. Count neither, same bar and incomplete separately.",
        paths="Count both anchored touches, running legs and observed touches on incomplete hours. After a known signed 15-minute move of at least one ATR at its start, retain both opposite first and opposite anytime.",
        activity="Descriptive only on complete hours. Local FLAT means range including issue close and all 12 highs and lows strictly below 0.5 issue M5 ATR14. Absolute net from issue to +60 in [0,0.5), [0.5,1), [1,infinity) ATR. Exact zero is a subset. No change to FLAT or forecast selection.",
        estimate="One CPU pass over 19 inputs. FRESH_ALIGNMENT took 8.2 s with 22 inputs.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program, ev = goal["direction_program"], goal["evidence"]
    parent = prev.scored.check.closed(policy, prev.NAME, PARENT)
    pl, out = read(parent["plan"]), read(parent["result"])
    claim = read(parent["claim"], prev.ROOT / "CLAIM.json")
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
        "BRIDGE_SCOPE",
    )
    need(
        parent["result"]
        == ev["post_hit_fresh_alignment"]["result"]
        == program["decade"]["fresh_alignment_evidence"]
        and parent["claim"] == out["claim"] == read(PARENT)["claim"]
        and parent["plan"] == claim["plan"] == out["plan"]
        and parent["source_archive"] == claim["source_archive"]
        and claim["remaining_invocations"] == 0
        and not claim["TEST_authorized"]
        and out["source_unchanged"]
        and prev.check_result(out, pl)
        and out["decision"]["status"] == "FAIL"
        and pl["parent_result"] == ev["post_hit_fresh_score"]["result"]
        and pl["maximum_invocations"] == 1
        and not any(
            pl[k]
            for k in (
                "training_authorized",
                "selection",
                "dev_scored",
                "TEST_authorized",
                "optimizer_updates",
                "model_forwards",
                "output_names",
            )
        ),
        "BRIDGE_PARENT",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=prev.NAME)
    # The frozen alignment already bound all 22 inputs. Only its paired scores and bars are needed.
    inputs = {k: v for k, v in pl["inputs"].items() if k not in score.FILES}
    roll = ev["post_hit_rolling_hour"]["result"]
    need(
        roll in pl["evidence"]
        and {k: v["target_sha256"] for k, v in read(roll)["pages"].items()} == pl["frozen_targets"]
        and set(inputs)
        == {v["file"] for v in pl["folds"].values()} | {f"year={y}" for y in range(2009, 2025)}
        and len(inputs) == len({v["path"] for v in inputs.values()}) == 19,
        "BRIDGE_SOURCE",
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
        inputs=inputs,
        score_result=pl["parent_result"],
        evidence=[
            q["host_observation"],
            parent["claim"],
            parent["source_archive"],
            pl["parent_result"],
            *pl["evidence"],
        ],
    )


def bridge(t, prices, rows, atr, side, z, *, cutoff):
    issue, close = t[rows], prices[:, 3]
    need(issue[-1] + hour.moves.decade.DAY < cutoff, "BRIDGE_MATURITY")
    end = issue + hour.moves.HOUR
    old = hour.moves.sign_at(t, close, issue + hour.task.BAR, end)
    now = hour.moves.sign_at(t, close, issue, end)
    need(np.array_equal(old, side), "BRIDGE_ORIGINAL")
    full = z["seen"].all(1)
    state = np.where(full, z["state"], -1)
    first = score.metrics.prefix.sides(z)
    c = np.where(first >= 0, 2 - first, np.where(state == 0, 0, -1)).astype(np.int8)
    labels = dict(a=old, b=now, c=c)

    def counts(x, names):
        return dict(zip(names, np.bincount(x + 1, minlength=len(names)).tolist(), strict=True))

    report = {k: counts(x, ("unknown", "equal", "up", "down")) for k, x in labels.items() if k != "c"}
    states = counts(state, ("incomplete", *hour.task.STATES))
    incomplete = states.pop("incomplete")
    up, down = int((c == 1).sum()), int((c == 2).sum())
    touches = z["observed"] > 0
    past = score.rolling.previous_move(issue, rows, prices, atr)
    after = {}
    for key, sign in score.metrics.SIGNS:
        keep = (past == sign) & full
        y = c[keep]
        opposite = touches[keep, int(sign == 1)]
        after[key] = dict(
            full=len(y),
            opposite=int(opposite.sum()),
            n=int((y > 0).sum()),
            up=int((y == 1).sum()),
            down=int((y == 2).sum()),
        )
    # All twelve exact timestamps are required for local range and net path bands.
    i = rows[full]
    need(np.array_equal(t[i + 12], end[full]) and (now[full] >= 0).all(), "BRIDGE_CLOCK")
    steps = i[:, None] + np.arange(1, 13)
    span = np.maximum(close[i], prices[steps, 1].max(1)) - np.minimum(close[i], prices[steps, 2].min(1))
    half = 0.5 * atr[i]
    amount = abs(close[i + 12] - close[i])
    both_legs = (z["leg"][full] == 1).all(1)
    both_touches = touches[full].all(1)
    bands = (amount < half, (amount >= half) & (amount < atr[i]), amount >= atr[i], amount == 0)
    net = {
        k: dict(n=int(j.sum()), both_legs=int(both_legs[j].sum()), both_touches=int(both_touches[j].sum()))
        for k, j in zip((*BANDS, "zero"), bands, strict=True)
    }
    report.update(
        rows=len(rows),
        states=states,
        incomplete=incomplete,
        n=up + down,
        up=up,
        down=down,
        c=dict(unknown=incomplete, neither=states["neither"], same_bar=states["same_bar"], up=up, down=down),
        occurrence=dict(zip(("up", "down"), touches[full].sum(0).tolist(), strict=True)),
        partial_occurrence=dict(zip(("up", "down"), touches[~full].sum(0).tolist(), strict=True)),
        running_legs=counts(z["order"][full], ("unknown", *hour.task.STATES[:-1], "ambiguous")),
        after=after,
        net=net,
        local_flat=int((span < half).sum()),
        local_active=int((span >= half).sum()),
    )
    return labels, report


def total(items):
    if isinstance(items[0], dict):
        return {k: total([v[k] for v in items]) for k in items[0]}
    return sum(items)


def check_result(out, p):
    pages, months, paths = out["pages"], out["months"], out["paths"]
    need(
        p["protocol"] == protocol()
        and p["years"] == list(score.YEARS)
        and out["target_sha256"] == p["frozen_targets"]
        and set(pages) == set(paths) == set(pool.WINDOWS)
        and len(months) == 36
        and paths["pooled"] == total([paths[k] for k in pool.WINDOWS[:-1]])
        and all(
            pages["pooled"][k] == sum(v[k] for v in months.values())
            for k in ("n", "ac_n", "b_equal", "ab_flips", "bc_flips")
        )
        and out["decision"] == verdict(pages)
        and not any(out[k] for k in FLAGS),
        "BRIDGE_RESULT",
    )
    return True


def measure(p, guard):
    previous = read(p["parent_result"])
    prior = read(p["score_result"])["fresh"]
    t, prices, atr = hour.moves.size_source(p, guard)
    arrays, targets, paths, hashes = {}, {}, {}, {}
    for key, entry in p["folds"].items():
        d = arrays[key] = a.load_named(p["inputs"][entry["file"]], guard, score.pair.KEYS)
        rows, issue = d["rows"], d["issue"]
        need(
            hour.moves.decade.year_axis(key, rows, issue) == entry["axis"] == p["axes"][key]
            and np.array_equal(t[rows], issue)
            and prev.scored.tables(d, int(key)) == read(entry["result"])["table"],
            "BRIDGE_ROWS:" + key,
        )
        _, stop, _ = a.base.year_bounds(int(key))
        z = hour.task.targets(t, prices, rows, atr[rows], cutoff=stop)
        hashes[key] = score.w.digest(z)
        need(hashes[key] == p["frozen_targets"][key], "BRIDGE_TARGET:" + key)
        targets[key], paths[key] = bridge(t, prices, rows, atr, d["side"], z, cutoff=stop)
        for m, sl in score.w._issue_months(issue, int(key)).items():
            y = targets[key]["c"][sl]
            counts = dict(rows=len(y), n=int((y > 0).sum()), up=int((y == 1).sum()), down=int((y == 2).sum()))
            need(all(prior["months"][m][k] == v for k, v in counts.items()), "BRIDGE_MONTH:" + m)
    paths["pooled"] = total(list(paths.values()))
    for key, r in paths.items():
        old = prior["pages"][key]["all"]
        need(
            all(
                old[k] == r[k]
                for k in (
                    "rows",
                    "n",
                    "up",
                    "down",
                    "states",
                    "incomplete",
                    "occurrence",
                    "partial_occurrence",
                    "running_legs",
                )
            )
            and all(old["after"][s][k] == v for s, group in r["after"].items() for k, v in group.items())
            and r["rows"]
            == sum(r["c"].values())
            == r["local_flat"] + r["local_active"] + r["incomplete"]
            == sum(r["net"][k]["n"] for k in BANDS) + r["incomplete"],
            "BRIDGE_POPULATION:" + key,
        )
    out = dict(
        metrics.evaluate(arrays, targets, previous),
        paths=paths,
        target_sha256=hashes,
        **{k: previous[k] for k in FLAGS},
    )
    need(
        check_result(out, p)
        and not guard["denied_attempts"]
        and guard["physical_payload_opens"] == {v["path"]: 2 for v in p["inputs"].values()}
        and p["expected_boot"] == h.current_live_boot(),
        "BRIDGE_COMPLETE",
    )
    return out


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "BRIDGE_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "BRIDGE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
