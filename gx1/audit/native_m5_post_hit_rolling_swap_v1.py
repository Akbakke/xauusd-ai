"""Isolate the first-side conditional of the frozen rolling M5 readout."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_rolling_readout_v1 as x

r, read, need, pool, a = x.r, x.read, x.need, x.pool, x.a
h, ref, boot, diag = x.hour.h, x.hour.ref, x.hour.boot, x.hour.diag
NAME = "M5_FIRST_PASSAGE_POST_HIT_ROLLING_SWAP_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(h.EVIDENCE / boot.RREAD / "TERMINAL.json"),
    sha256="0b3eb422b7edb80ecba85d14b946dd7d98add0fb98eeddea4b104d0d9192a209",
)
EXTRA = dict(both=([3, 4, 5], [0, 1, 2]), single_up=([1], [2]))


def protocol():
    return dict(
        scope="ROLLING_SWAP 001. Replace only the frozen RREAD trial first-UP conditional with its range control. Compare the original pair, swap versus control and swap versus trial on identical later TRAIN hours. Verify joint outcomes, both marginal touches, fresh 15-minute reversals, first calls, both levels and direction on singles. No fit, selection, threshold search, DEV, TEST or scaling.",
        base=x.recipe(),
        invariant="Replay RREAD counts, monthly and regime scores, joint predictions and 15m moves. Require exact integers and 1e-12 numerical agreement. Independent recomposition from unchanged probability factors. No outcome in forecasts.",
        survival="For each UP and DOWN event in every later half require higher AUC than 0.5 and range with positive paired lower bounds, and Brier and log loss below prior and range with negative paired upper bounds. Require joint losses below range. Test at fresh returns separately. Failure of any required cell stops that claim.",
        first="Against unchanged trial require lower absolute UP call bias, higher balanced accuracy, neither recall nor calibration worse and both probability losses lower with upper bounds below zero every year. Strict comparison of the larger probability. Report original RREAD stop rules including groups against both references.",
        secondary="Both levels vs rest, and UP vs DOWN on exactly one hit. Both compared with range with the same rank and loss criteria. Conditional diagnostics only. Calibration errors and group vetoes retained separately. No positive verdict authorizes scaling.",
        uncertainty=pool.protocol()["blocks"],
        seed=r.blocks.SEED,
        draws=r.blocks.DRAWS,
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    previous = pool.scored.check.closed(policy, boot.RREAD, PARENT)
    pl, out = read(previous["plan"]), read(previous["result"])
    lane, raw, inputs, evidence = x.sources(policy, boot.passage_boot(boot.RREAD))
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(i)) == i for i in q["sources"])
        and q["first_comparison"] == goal["direction_program"]["first_comparison"]
        and not goal["direction_program"]["launch_authority"]
        and not goal["direction_program"]["regime_robustness"]["scale_authority"]
        and previous["result"]
        == goal["evidence"]["post_hit_rread"]["result"]
        == goal["direction_program"]["decade"]["rread_evidence"]
        and PARENT == work["latest_terminal"]
        and pl["trajectory"]["recipe"] == x.recipe()
        and pl["inputs"] == inputs
        and pl["folds"] == raw["folds"]
        and pl["source_spec"] == raw["source_spec"]
        and pl["previous_result"] == lane["result"]
        and pl["evidence"] == evidence
        and out["plan"] == previous["plan"]
        and out["decision"] == x.decision(out["pages"])
        and out["decision"]["status"] == "FAIL"
        and out["source_unchanged"]
        and out["optimizer_updates"] == 288
        and not any(
            out[k]
            for k in (
                "sequence_updates",
                "test_data_used",
                "dev_scored",
                "selection",
                "scaling_authorized",
            )
        )
        and not pl["TEST_authorized"],
        "SWAP_SOURCE",
    )
    diag.context.archive_verified(
        previous["final_archive"], previous["plan"], "FINAL", name=boot.RREAD
    )
    inputs[r.ROLL_CK] = out["outputs"][r.ROLL_CK]["arrays"]
    h.typed(inputs[r.ROLL_CK], h.EVIDENCE / boot.RREAD / r.ROLL_CK)
    return dict(
        raw,
        name=NAME,
        output_root=str(ROOT),
        source_commit=head,
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=previous["plan"],
        parent_result=previous["result"],
        parent_final=previous["final_archive"],
        inputs=inputs,
        expected_boot=read(q["host_observation"])["boot"],
        evidence=[q["host_observation"], *evidence],
        protocol=protocol(),
    )


def substitute(features, ck, pair):
    # The range column uses the same training moments and offset in both arms.
    beta = np.zeros_like(ck["first_up_trial"])
    beta[0] = ck["first_up_control"].item()
    changed = x.predict(features, dict(ck, first_up_trial=beta))
    control, trial = pair.transpose(1, 0, 2)
    swap = changed[:, 1]
    need(
        np.array_equal(changed[:, 0], control)
        and np.array_equal(swap[:, [0, 5]], trial[:, [0, 5]]),
        "SWAP_KEEP",
    )
    # Independently reconstruct the two ordered branches from the saved pair.
    for left, right in ((1, 3), (2, 4)):
        target = control[:, [left, right]].sum(1) / control[:, 1:5].sum(1)
        branch = trial[:, [left, right]]
        expected = (
            branch / branch.sum(1)[:, None] * (target * trial[:, 1:5].sum(1))[:, None]
        )
        need(
            np.allclose(swap[:, [left, right]], expected, rtol=0, atol=1e-13),
            "SWAP_MASS",
        )
    return changed


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(
            matches(i, j) for i, j in zip(a, b, strict=True)
        )
    if isinstance(a, float):
        return abs(a - b) <= 1e-12
    return a == b


def advantage(v):
    if not v["supported"] or not v["bounds"] or not all(v["bounds"]):
        return "UNRESOLVED"
    ok = (
        v["auc"] > max(0.5, v["control_auc"])
        and min(t["lo"] for t in v["bounds"]) > 0
        and all(
            e["trial"] < min(e["control"], e["prior"]) and e["ci"][1] < 0
            for e in (v["brier"], v["log_loss"])
        )
    )
    return "PASS" if ok else "FAIL"


def first_check(v):
    if not v["supported"]:
        return dict(status="UNRESOLVED")
    n, u = v["n"], v["positive"]
    arms = []
    for i in range(2):
        up = v["true_positive"][i] / u
        down = v["true_negative"][i] / (n - u)
        arms.append(
            dict(
                bias=(v["calls"][i] - u) / n, up=up, down=down, balanced=(up + down) / 2
            )
        )
    old, new = arms
    ok = (
        abs(new["bias"]) < abs(old["bias"])
        and new["balanced"] > old["balanced"]
        and all(new[k] >= old[k] for k in ("up", "down"))
        and v["ece"][1] <= v["ece"][0]
        and all(v[k]["delta"] < 0 and v[k]["ci"][1] < 0 for k in ("brier", "log_loss"))
    )
    return dict(status="PASS" if ok else "FAIL", original=old, swapped=new)


def verdict(pages):
    out = {}
    for year, page in pages.items():
        base = page["range"]
        out[year] = dict(
            events={
                k: advantage(base["primary"][k])
                for k in (*x.MAIN, *EXTRA)
                if k != "first"
            },
            joint=all(base["joint"][k]["delta"] < 0 for k in ("brier", "log_loss")),
            first=first_check(page["original"]["primary"]["first"]),
            frozen={k: advantage(page["extra"][k]) for k in EXTRA},
        )
    return dict(
        years=out,
        **{
            k: x.decision({y: p[k] for y, p in pages.items()})
            for k in ("range", "original")
        },
    )


def measure(p, guard, *, center=None, detail=None, probe=None, decide=verdict, h1=False):
    t, prices, m5 = x.moves.size_source(p, guard)
    atr = m5
    if h1:
        from gx1.audit import native_m5_post_hit_fresh_scale_v1 as scale

        need(probe is not None and center is detail is None, "SWAP_H1_SCOPE")
        bound = scale.h1_scale(t, prices)
        atr = bound[0]
    old = read(p.get("frozen_result", p["parent_result"]))
    source = read(read(p.get("frozen_plan", p["parent_plan"]))["previous_result"])
    checkpoint = old["outputs"][r.ROLL_CK]
    saved = a.load_named(
        checkpoint["arrays"], guard, tuple(checkpoint["array_headers"])
    )
    need(r.w.digest(saved) == old["checkpoint_sha256"], "SWAP_CK")
    pages = {}
    for year, file in zip(x.m.grad.YEARS, x.m.grad.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        cache = a.load_named(p["inputs"][file], guard, x.m.grad.KEYS)
        rows, issue = d["rows"], d["issue"]
        need(
            x.moves.decade.year_axis(key, rows, issue) == entry["axis"]
            and np.array_equal(t[rows], issue)
            and all(np.array_equal(cache[k], d[k]) for k in ("rows", "issue"))
            and pool.scored.tables(d, year) == read(entry["result"])["table"],
            "SWAP_AXIS",
        )
        _, cut, _ = a.base.year_bounds(year)
        z = x.task.targets(t, prices, rows, atr[rows], cutoff=int(cut))
        prefix, sl = r.prior.split(issue, year)
        if h1:
            axis = old["axis"][key]
            need(
                r.w.digest(z) == axis["target_sha256"] == source["h1_target_sha256"][key]
                and scale.verify_context(t, prices, rows, m5, bound, d["context"])
                == axis["context"] == source["context"][key]
                and prefix.stop == axis["fit"] and len(rows) - sl.start == axis["later"]
                and issue[sl.start] == axis["first_assessed"] > axis["last_fit_mature"]
                and issue[-1] == axis["last_issue"],
                "SWAP_H1_TARGET",
            )
            expected = x.h1_expected(z, rows, issue, prices, atr, sl, count_events=True)
            del expected["multiplicity"]
            fit_counts = axis["fit_states"]
        else:
            target = source["pages"][key]
            need(r.w.digest(z) == target["target_sha256"], "SWAP_TARGET")
            expected, fit_counts = target["later"], target["fit"]["full_states"]
        state = np.where(z["seen"].all(1), z["state"], -1)[sl]
        sub = {k: v[sl] for k, v in d.items()}
        back = x.previous_move(issue[sl], rows[sl], prices, atr)
        tag = "hour_" + key + "_"
        ck = {k.removeprefix(tag): v for k, v in saved.items() if k.startswith(tag)}
        features = x.input_matrix(rows, prices, m5, cache["hidden"])
        pair = x.predict(features, ck)
        counts = np.asarray(fit_counts)
        need(np.array_equal(ck["frequency"], counts / counts.sum()), "SWAP_FREQUENCY")
        if probe is None:
            changed = (substitute if center is None else center)(features, ck, pair)[sl]
        pair = pair[sl]
        fold = read(entry["plan"])
        _, week, wt = pool.stratified([sub["issue"]])

        def score(q):
            report = x.assess(
                sub, state, q, ck["frequency"], back, fold, year, expected, first_monthly=h1
            )
            for k, ev in EXTRA.items():
                report["primary"][k] = x.panel(state, q, week, ck["frequency"], *ev, wt)
            return report

        replay = score(pair)
        extra = {k: replay["primary"].pop(k) for k in EXTRA}
        need(
            matches(replay, {k: v for k, v in old["pages"][key].items() if k != "fit"}),
            "SWAP_REPLAY",
        )
        if probe is not None:
            args = (sub, state, pair, back, week, wt, fold, year, replay)
            if h1:
                later = {k: z[k][sl] for k in ("state", "first", "seen")}
                pages[key] = probe(*args, ck["frequency"], expected, later)
            else:
                pages[key] = probe(*args)
            continue
        comparison = np.stack((pair[:, 1], changed[:, 1]), axis=1)
        versus = score(comparison)
        control = score(changed)
        before = old["pages"][key]["primary"]["first"]
        now = versus["primary"]["first"]
        pages[key] = dict(range=control, original=versus, extra=extra)
        if detail is not None:
            pages[key]["offset"] = detail(
                sub, state, comparison, week, wt, ck, now, year
            )
        else:
            need(
                all(
                    now[k] == before[k][::-1]
                    for k in ("calls", "true_positive", "true_negative")
                )
                and matches(now["mean"], before["mean"][::-1]),
                "SWAP_FIRST",
            )
    need(
        r.w.digest(saved) == old["checkpoint_sha256"]
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()},
        "SWAP_COMPLETE",
    )
    return dict(
        pages=pages,
        decision=decide(pages),
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        readout_replays=6 if probe is None else 3,
        selection=False,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "SWAP_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "SWAP_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
