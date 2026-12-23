"""Joint errors of two frozen directional forecasts on identical eligible pairs."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_di_close_v1 as price
from gx1.audit import native_m5_post_hit_dev_rank_v1 as dev

h, read, ref, need, diag, boot = dev.h, dev.read, dev.ref, dev.need, dev.diag, dev.boot
blocks, scored, pool = dev.blocks, dev.scored, price.pool
NAME = "M5_FIRST_PASSAGE_POST_HIT_AGREEMENT_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    h.EVIDENCE / (NAME + "_" + k + ".json") for k in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(h.EVIDENCE / boot.DIFIT / "TERMINAL.json"),
    sha256="8f7c5a83dd26b8b477a19a9057a859caeb8fdae6421da20450e4c1eb10376c4b",
)
PRIMARY = (*pool.WINDOWS[:-1], *dev.PRIMARY)
ARMS = ("recent", "pcontrast")


def protocol():
    return dict(
        scope="Existing +5 to +60 calls and outcomes only. H2 2022-24 TRAIN separately, reused DEV 2025, H1 and Q2 2026 separately. June descriptive. Zero model forwards, no fitting, threshold change, selection, TEST or scaling.",
        cells="Recent then PCONTRAST. U is a positive gap, D negative. Require no ties on known unequal pairs. Audit both error directions, rescues and lost calls. Verify all sign counts and first and opposite results on the original 50 issue-time groups.",
        decision="Each primary window and both UU and DD require at least 100 outcomes of each sign over eight UTC weeks and chronological AUC lower 2.5 percentile above 0.5. All must pass. No inference for June, subgroups, PCONTRAST or disagreements. No positive independent claim.",
        blocks=pool.protocol()["blocks"],
        seed=blocks.SEED,
        primary=list(PRIMARY),
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, p = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    scored.score.recent.require_dev(goal)
    prog = goal["direction_program"]
    bound = goal["evidence"]["post_hit_difit"]["agreement_bounds"]
    folds, inputs, evidence = pool.folds(p)

    def closed(name, terminal, tag):
        item = scored.check.closed(p, name, terminal)
        need(
            item["result"]
            == goal["evidence"]["post_hit_" + tag]["result"]
            == prog["decade"][tag + "_evidence"]
            == bound["references"][tag],
            "AGREEMENT_LINK",
        )
        diag.context.archive_verified(
            item["final_archive"], item["plan"], "FINAL", name=name
        )
        if name != boot.DIFIT:
            evidence.extend(
                item[k] for k in ("terminal", "plan", "result", "final_archive")
            )
        return item

    lane = closed(boot.DIFIT, PARENT, "difit")
    base = closed(scored.NAME, blocks.PARENT, "ten_score")
    group = closed(blocks.NAME, dev.SCORES, "ten_blocks")
    train = read(lane["result"])
    data = read(lane["plan"])
    src = read(base["plan"], scored.PLAN)
    old = read(group["plan"], blocks.PLAN)
    valid = read(base["result"], scored.ROOT / "RESULT.json")
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and q["first_comparison"] == prog["first_comparison"]
        and q["bounds"] == bound
        and not prog["launch_authority"]
        and not prog["decade"]["scaling_authorized"]
        and lane["result"]["sha256"]
        == "3049e18ff1a4a6b848f51fc79f096472d6f81a0c22c36977649eda7adc34aec5"
        and data["trajectory"]["recipe"] == price.price_recipe()
        and data["folds"] == folds
        and data["inputs"] == inputs
        and train["plan"] == lane["plan"]
        and train["decision"] == price.price_verdict(train["pages"], train["months"])
        and train["decision"]["status"] == "FAIL"
        and train["first_and_turn_unchanged"]
        and not train["dev_scored"]
        and not train["test_data_used"]
        and src["protocol"] == scored.protocol()
        and old["protocol"] == blocks.protocol()
        and valid["plan"] == base["plan"] == old["parent_plan"]
        and base["result"] == old["parent_result"]
        and scored.check_result(valid, src)
        and old["inputs"] == {k: valid["outputs"][k]["arrays"] for k in scored.FILES}
        and all(old[k] == src[k] for k in ("axes", "cutoffs", "regimes"))
        and old["years"] == list(dev.a.DEV) == [2025, 2026]
        and all(
            ax["last_target_maturity_ns"] < scored.init.base.TEST_START
            for ax in old["axes"].values()
        ),
        "AGREEMENT_SCOPE",
    )
    for k, v in old["inputs"].items():
        h.typed(v, scored.ROOT / k)
        inputs[k] = v
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        bounds=bound,
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        evidence=[q["host_observation"], *evidence, src["cutoffs"], src["regimes"]],
        folds=folds,
        inputs=inputs,
        score_result=base["result"],
        dev_control=group["result"],
        axes=old["axes"],
        cutoffs=src["cutoffs"],
        regimes=src["regimes"],
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        dev_scored=True,
        dev_fit=False,
        selection=False,
        TEST_authorized=False,
    )


def joint(d, take, calendar, sampling=None):
    use = take & (d["side"] > 0)
    up = d["side"][use] == 1
    gaps = [d[k][use] for k in ARMS]
    need(
        d["issued"][use].all()
        and all(np.isfinite(g).all() and (g != 0).all() for g in gaps),
        "AGREEMENT_CALL",
    )
    out = {}
    for key in ("UU", "UD", "DU", "DD"):
        inside = ((gaps[0] > 0) == (key[0] == "U")) & ((gaps[1] > 0) == (key[1] == "U"))
        y = up[inside]
        weeks = calendar[use][inside]
        ok = all(m.sum() >= 100 and len(np.unique(weeks[m])) >= 8 for m in (y, ~y))
        cell = out[key] = dict(
            up=int(y.sum()),
            down=int((~y).sum()),
            supported=ok,
            auc=[scored.score.w.side_metrics.exact_auc(g[inside], y) for g in gaps],
        )
        if sampling is not None and key in ("UU", "DD") and ok:
            slots, wt = sampling
            auc = blocks.weighted_auc(
                slots[use][inside],
                gaps[0][inside],
                y,
                np.vstack([np.ones(wt.shape[1]), wt]),
            )
            need(abs(auc[0] - cell["auc"][0]) < 1e-12, "AGREEMENT_RANK")
            cell["interval"] = blocks.summary(auc[0], auc[1:], test=False)
    return out


def verdict(pages):
    need(set(pages) == set(PRIMARY) | {"June_2026"}, "AGREEMENT_WINDOWS")
    stops, missing = [], []
    for y in PRIMARY:
        for sign in ("UU", "DD"):
            z = pages[y]["all"][sign]
            if not z["supported"] or not z.get("interval"):
                missing.append(y + "_" + sign)
            elif z["interval"]["lo"] <= 0.5:
                stops.append(y + "_" + sign)
    return dict(
        status="FAIL" if stops else "UNRESOLVED" if missing else "DIAGNOSTIC_ONLY",
        stops=stops,
        missing=missing,
    )


def window(label, d, sl, cuts, limits, control):
    data = {k: v[sl] for k, v in d.items()}
    weeks, slots, wt = pool.stratified([data["issue"]])
    groups = {}
    for k, take in blocks.masks(data, cuts, limits):
        report = scored.panel(data, take)
        if label in pool.WINDOWS:
            old = control[k]
            need(
                old["path"] == report["path"]["recent"]
                and all(
                    all(
                        old["arms"][arm][field] == value
                        for field, value in report["direction"][name].items()
                    )
                    for arm, name in zip(("control", "pcontrast"), ARMS, strict=True)
                ),
                "AGREEMENT_TRAIN",
            )
        else:
            need(report == control[k]["report"], "AGREEMENT_DEV")
        cells = groups[k] = joint(
            data, take, weeks, (slots, wt) if k == "all" and label in PRIMARY else None
        )
        for i, name in enumerate(ARMS):
            original = report["direction"][name]
            for truth in ("up", "down"):
                need(
                    sum(v[truth] for v in cells.values()) == report[truth],
                    "AGREEMENT_OUTCOMES",
                )
            need(
                sum(v["up"] + v["down"] for key, v in cells.items() if key[i] == "U")
                == original.get("up_calls", 0)
                and sum(
                    v["up" if key[i] == "U" else "down"] for key, v in cells.items()
                )
                == original.get("correct", 0),
                "AGREEMENT_TOTALS",
            )
    need(groups.keys() == control.keys() and len(groups) == 50, "AGREEMENT_GROUPS")
    return groups


def measure(p, guard):
    train = read(p["parent_result"])
    pages = {}
    for y, entry in p["folds"].items():
        raw = dev.a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        _, later = price.r.prior.split(raw["issue"], int(y))
        prev = read(entry["plan"])
        need(
            price.r.state.decade.year_axis(y, raw["rows"], raw["issue"])
            == entry["axis"]
            and train["axis"][y]["first_assessed"] == int(raw["issue"][later.start])
            and scored.tables(raw, int(y)) == read(entry["result"])["table"],
            "AGREEMENT_TRAIN_AXIS",
        )
        pages[y] = window(
            y, raw, later, prev["cuts"], prev["limits"], train["pages"][y]
        )
    src = read(p["score_result"])
    prior = read(p["dev_control"])["pages"]
    cuts, limits = read(p["cutoffs"])["cuts"], read(p["regimes"])["limits"]
    for yr, file in zip(dev.a.DEV, scored.FILES, strict=True):
        y = str(yr)
        raw = dev.a.load_named(
            p["inputs"][file], guard, tuple(src["outputs"][file]["array_headers"])
        )
        issue = raw["issue"]
        axis = p["axes"][y]
        need(
            len(issue) == axis["rows"]
            and scored.check.decade.digest(issue) == axis["issue_ns_sha256"]
            and scored.check.decade.digest(raw["rows"]) == axis["source_rows_sha256"]
            and issue[-1] + scored.check.decade.DAY
            == axis["last_target_maturity_ns"]
            < scored.init.base.TEST_START
            and scored.tables(raw, yr) == src["years"][y],
            "AGREEMENT_DEV_AXIS",
        )
        times = dev.w._issue_months(issue, yr)
        intervals = (
            {"2025": slice(None)}
            if yr == 2025
            else {
                "H1_2026": slice(None),
                "Q2_2026": slice(times["2026-04"].start, None),
                "June_2026": times["2026-06"],
            }
        )
        for label, sl in intervals.items():
            pages[label] = window(label, raw, sl, cuts, limits, prior[label]["groups"])
    for y, m in pages.items():
        old = p["bounds"]["windows"][y]
        z = m["all"]
        need(
            sum(v["up"] + v["down"] for v in z.values()) == old["n"]
            and all(
                z["UU"]["down"] >= v["fp"] and z["DD"]["up"] >= v["fn"]
                for v in old["errors_shared_at_least"].values()
            ),
            "AGREEMENT_LOWER",
        )
    need(
        not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()}
        and h.current_live_boot() == p["expected_boot"],
        "AGREEMENT_COMPLETE",
    )
    return dict(
        pages=pages,
        decision=verdict(pages),
        order_rejected=True,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=True,
        dev_fit=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "AGREEMENT_ENTRY")
    q = read(ref(QUALIFICATION))
    host = read(q["host_observation"])
    h.fresh(host["observation"]["completed_utc"])
    boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    need(host["boot"] == h.current_live_boot(), "AGREEMENT_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
