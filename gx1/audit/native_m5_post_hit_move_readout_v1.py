"""Compare large-move forecasts from a closed M5 range with and without the frozen sequence."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_move_prior_v1 as moves
from gx1.audit import native_m5_post_hit_state_readout_v1 as r

need, read, pool, a = r.need, r.read, r.pool, r.a
grad = r.prior.grad


def recipe():
    return dict(
        role=r.MOVE,
        scope="MREAD 002. Test direct supervision of large versus smaller known +5 to +60 moves. Pair the last closed M5 range divided by issue ATR14 with and without 128 frozen chronological sequence coordinates. Fit only on mature first-half TRAIN in 2022, 2023, 2024, score later halves. Keep all directions, quiet states and ordered events unchanged. No threshold search, DEV, TEST, sequence update, selection or scaling.",
        target="Exactly MOVE_SIZE >=1 issue M5 ATR14 in absolute change from +5 to +60. Include equal as smaller. Unknown masked. Realized sign and reversal never predictors.",
        backbones=r.prior.recipe()["backbones"],
        split="Per year, issue plus one day strictly before July 1 UTC for learning. Assess July to December on all known pairs mature before January 1. HREAD split and frozen inputs. Report fit separately.",
        control="Logistic on last closed M5 high-low over issue ATR14. Trial adds 128 frozen coordinates. Common fit-only standardization and empirical large log odds offset. Same ridge rule, 12 zero-start Newton updates, unit weights, checkpoint reload before evaluation.",
        decision="One conjunction. Each year and each realized side including both together require AUC above 0.5 and control both annual and within month. Positive paired lower bounds for annual AUC differences in each later half. Require lower Brier and log loss on all known each year with upper bounds below zero. Report descriptive regimes, sessions, MTF and ordered. Any missing primary support unresolved. No threshold, tuning or scale.",
        support=moves.rank_protocol()["support"],
        uncertainty=pool.protocol()["blocks"],
        draws=r.blocks.DRAWS,
        seed=r.blocks.SEED,
    )


def sources(policy, ctx):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    links = []
    for name, tag in ((moves.RANK_NAME, "move_rank"), (r.boot.HREAD, "hread")):
        link = goal["evidence"]["post_hit_" + tag]
        lane = pool.scored.check.closed(policy, name, link["terminal"])
        need(
            lane["result"]
            == link["result"]
            == goal["direction_program"]["decade"][tag + "_evidence"],
            "MREAD_BINDING",
        )
        moves.diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=name
        )
        links.append(lane)
    parent, hidden = links
    aborted = policy[r.boot.MREAD_INITIAL.lower()]
    first = read(aborted["plan"])
    need(
        aborted
        == policy["current_work"]["direction_low_adverse_work"][
            r.boot.MREAD_INITIAL.lower()
        ]
        and aborted["state"] == "ABORTED_CONSUMED"
        and aborted["remaining_invocations"] == 0
        and aborted["terminal"]
        == ctx.previous_terminal
        == goal["evidence"]["post_hit_mread_abort"]["terminal"]
        and first["previous_terminal"] == parent["terminal"]
        and first["trajectory"]["recipe"]
        == dict(recipe(), scope=recipe()["scope"].replace("002.", "001."))
        and first["output_names"] == [r.MOVE_CK],
        "MREAD_RECOVERY",
    )
    moves.diag.context.archive_verified(
        aborted["final_archive"], aborted["plan"], "FINAL", name=r.boot.MREAD_INITIAL
    )
    pl = read(parent["plan"])
    prior = read(hidden["plan"])
    old = read(parent["result"])
    folds, inputs, evidence = pool.folds(policy)
    need(
        first["previous_result"] == parent["result"]
        and pl["protocol"] == moves.rank_protocol()
        and old["plan"] == parent["plan"]
        and old["decision"] == moves.rank_decision(old["pages"])
        and old["decision"]["status"] == "FAIL"
        and old["source_unchanged"]
        and hidden["terminal"]["sha256"]
        == "416bddff7f7feb60e6007af926fa5cceaa548b4bafcace1aed62aba65ea8d6c9"
        and prior["trajectory"]["recipe"] == r.prior.recipe()
        and prior["folds"] == folds == pl["folds"]
        and all(prior["inputs"][k] == pl["inputs"][k] == v for k, v in inputs.items())
        and pl["source_spec"]["cutoff_ns"] == moves.decade.END
        and len(pl["inputs"]) == 19
        and goal["automatic_offline"]["train_on_train"]
        and not goal["direction_program"]["decade"]["scaling_authorized"],
        "MREAD_CONTEXT",
    )
    for year, fold in folds.items():
        arm = read(fold["plan"])["arms"]["recent"]
        need(
            arm["steps"] == recipe()["backbones"][year]
            and read(arm["plan"])["chronology"][year]["recent"][
                "last_target_maturity_ns"
            ]
            < fold["axis"]["first_issue_ns"],
            "MREAD_TIME",
        )
    inputs = {**pl["inputs"], **prior["inputs"]}
    need(len(inputs) == 22 and all(f in inputs for f in grad.FILES), "MREAD_INPUTS")
    evidence.extend(
        x[k] for x in links for k in ("terminal", "plan", "result", "final_archive")
    )
    evidence.extend([pl["source_spec"]["manifest"], pl["parent_result"]])
    need(
        first["inputs"] == inputs
        and first["folds"] == folds
        and first["evidence"] == evidence
        and all(first[k] == pl[k] for k in ("source_metadata", "source_spec")),
        "MREAD_IDENTICAL",
    )
    evidence.extend(aborted[k] for k in ("terminal", "plan", "claim", "final_archive"))
    return parent, pl, inputs, evidence


def checkpoint_prefix(year):
    return f"move_{year}_"


def fit(x, net, *, backtrack=False):
    known = net >= 0
    z = x[known]
    y = net[known] == 2
    need(
        z.shape == (len(y), 129) and np.isfinite(z).all() and 0 < y.sum() < len(y),
        "MREAD_FIT",
    )
    mu = z.mean(0)
    sd = z.std(0)
    sd[sd == 0] = 1.0
    z = (z - mu) / sd
    prior = np.log(y.mean() / (1 - y.mean()))
    ck = dict(mu=mu, sd=sd, prior=np.array([prior]))
    trace = {}
    for k, width in (("control", 1), ("trial", 129)):
        ck[k], trace[k] = r.solver.fit(
            z[:, :width], y, np.ones(len(y)), np.full(len(y), prior),
            steps=r.STEPS, backtrack=backtrack,
        )
    return ck, trace


def predict(x, ck):
    z = (x - ck["mu"]) / ck["sd"]
    return np.column_stack((z[:, :1] @ ck["control"], z @ ck["trial"])) + ck["prior"][0]


def errors(logits, net, slots, wt):
    ok = net >= 0
    y = (net[ok] == 2)[:, None]
    z = logits[ok]
    p = np.exp(-np.logaddexp(0.0, -z))
    return {
        k: r.losses(e, slots[ok], wt)
        for k, e in (
            ("brier", (p - y) ** 2),
            ("log_loss", np.logaddexp(0.0, np.where(y, -z, z))),
        )
    }


def decision(pages):
    out = moves.rank_decision(pages)
    for year, page in pages.items():
        for metric, s in page["losses"].items():
            if s["delta"] >= 0 or s["ci"][1] >= 0:
                out["stops"].append(year + "_" + metric)
    out["status"] = (
        "UNRESOLVED" if out["missing"] else "FAIL" if out["stops"] else "SIZE_ONLY"
    )
    return out


def measure(p, guard):
    need(
        p["role"] == r.MOVE
        and p["trajectory"]["recipe"] == recipe()
        and p["updates_per_arm"] == r.STEPS == 12
        and p["output_names"] == [r.MOVE_CK]
        and not any(
            p[k]
            for k in (
                "TEST_authorized",
                "full_epoch",
                "selection",
                "dev_scored",
                "scaling_authorized",
            )
        ),
        "MREAD_PLAN",
    )
    t, prices, atr = moves.size_source(p, guard)
    previous = read(p["previous_result"])["pages"]
    data, coeff, trace, axis = {}, {}, {}, {}
    for year, file in zip(grad.YEARS, grad.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        cache = a.load_named(p["inputs"][file], guard, grad.KEYS)
        rows, issue = d["rows"], d["issue"]
        need(
            moves.decade.year_axis(key, rows, issue) == entry["axis"]
            and np.array_equal(t[rows], issue)
            and all(np.array_equal(cache[k], d[k]) for k in ("rows", "issue"))
            and pool.scored.tables(d, year) == read(entry["result"])["table"],
            "MREAD_AXIS",
        )
        b = moves.size_bands(t, prices, issue, atr[rows], d["side"], d["state"])
        net = b["net"]
        x = np.column_stack(
            ((prices[rows, 1] - prices[rows, 2]) / atr[rows], cache["hidden"])
        )
        ref = previous[key]["primary"]["all"]
        need(
            (net >= 0).sum() == ref["n"]
            and (net == 2).sum() == ref["large"]
            and pool.scored.score.w.side_metrics.exact_auc(
                x[net >= 0, 0], net[net >= 0] == 2
            )
            == ref["reference"],
            "MREAD_REFERENCE",
        )
        prefix, later = r.prior.split(issue, year)
        ck, trace[key] = fit(x[prefix], net[prefix])
        coeff.update({checkpoint_prefix(key) + k: v for k, v in ck.items()})
        axis[key] = dict(
            fit=prefix.stop,
            purged=later.start - prefix.stop,
            later=len(issue) - later.start,
            last_fit_mature=int(issue[prefix.stop - 1] + grad.DAY),
            first_assessed=int(issue[later.start]),
            last_issue=int(issue[-1]),
            last_mature=int(issue[-1] + grad.DAY),
        )
        data[key] = (d, x, net, prefix, later, r.w.digest(d))
    item = a.save(p, r.MOVE_CK, coeff)
    back = a.load_named(item["arrays"], guard, tuple(coeff))
    digest = r.w.digest(coeff)
    need(digest == r.w.digest(back), "MREAD_READBACK")
    pages = {}
    for key, (d, x, net, prefix, later, sig) in data.items():
        tag = checkpoint_prefix(key)
        ck = {k.removeprefix(tag): v for k, v in back.items() if k.startswith(tag)}
        logits = predict(x, ck)
        z = logits[later]
        subset = {k: v[later] for k, v in d.items()}
        _, slots, wt = pool.stratified([subset["issue"]])
        page = moves.rank_page(
            subset,
            dict(net=net[later]),
            x[later, 0],
            slots,
            wt,
            read(p["folds"][key]["plan"]),
            int(key),
            paired=z,
        )
        need(
            ck["control"][0] > 0
            and abs(
                page["primary"]["all"]["reference"]
                - pool.scored.score.w.side_metrics.exact_auc(
                    x[later, 0][net[later] >= 0], net[later][net[later] >= 0] == 2
                )
            )
            < 1e-12,
            "MREAD_RANGE_ORDER",
        )
        page["losses"] = errors(z, net[later], slots, wt)
        _, fit_slots, _ = pool.stratified([d["issue"][prefix]], draws=1)
        page["fit"] = moves.rank_panel(
            (logits[prefix, 1], logits[prefix, 0]),
            net[prefix],
            net[prefix] >= 0,
            fit_slots,
        )
        need(r.w.digest(d) == sig, "MREAD_PRESERVE")
        pages[key] = page
    need(r.w.digest(back) == digest and not guard["denied_attempts"], "MREAD_COMPLETE")
    return dict(
        role=r.MOVE,
        trajectory=p["trajectory"],
        outputs={r.MOVE_CK: item},
        checkpoint_sha256=digest,
        trace=trace,
        axis=axis,
        pages=pages,
        decision=decision(pages),
        matched_inputs_unchanged=True,
        first_and_turn_unchanged=True,
        direction_unchanged=True,
        native_forwards=0,
        sequence_updates=0,
        updates_per_arm=r.STEPS,
        optimizer_updates=6 * r.STEPS,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )


h, boot, diag, ref = moves.h, moves.boot, moves.diag, moves.ref
NAME = "M5_FIRST_PASSAGE_POST_HIT_MOVE_ABSTAIN_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(h.EVIDENCE / boot.MREAD / "TERMINAL.json"),
    sha256="7838b08b3d88be122446110b06c47d4ef8a7c731559996f8ed9d5bbc3bcea515",
)


def protocol():
    return dict(
        clock="Check the rolling next hour from each current M5 close versus the delayed +5 anchor. All 12 exact high-low bars for the comparison. Record incomplete hours separately. Fixed half and one issue M5 ATR. Order ambiguous on the same bar. Any target disagreement rules out equivalence. No transfer of delayed probabilities to current-close targets.",
        scope="MOVE_ABSTAIN 001. On the frozen MREAD later TRAIN halves, report direction only if the predicted probability of a move of at least one M5 ATR is strictly above one half. Compare with no abstention. Keep FLAT, first and ordered labels unchanged. No fitting, threshold search, DEV, TEST or scaling.",
        rule="Fixed even odds. Retain scheduled original direction if MREAD trial log odds > 0. All other scheduled issues marked abstain only. Missing, equal, simultaneous and ordered outcomes separate. No direction input into the rule.",
        size="Each year on the later half, all known and separately true UP and DOWN. Require a larger proportion retained among large than smaller known pairs, with strictly positive paired lower 2.5 percentile in all nine. Report counts and costs in missed moves, not economic value.",
        direction="Separate stop. Among retained unequal pairs and separately retained large pairs each year require strictly lower absolute UP call bias and strictly higher balanced accuracy versus all in each set. Neither recall, Brier nor log loss may worsen. No improvements inferred from dropping rows alone. Monthly and market strata descriptive.",
        support="Each size needs 100 examples over eight weeks. Each direction panel needs 100 outcomes and calls each side over eight weeks. Insufficient support unresolved.",
        seed=r.blocks.SEED,
        draws=r.blocks.DRAWS,
        uncertainty=pool.protocol()["blocks"],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    previous = pool.scored.check.closed(policy, boot.MREAD, PARENT)
    pl = read(previous["plan"])
    out = read(previous["result"])
    lane, raw, inputs, evidence = sources(policy, boot.passage_boot(boot.MREAD))
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == goal["direction_program"]["first_comparison"]
        and not goal["direction_program"]["launch_authority"]
        and not goal["direction_program"]["regime_robustness"]["scale_authority"]
        and PARENT == work["latest_terminal"]
        and previous["result"]
        == goal["evidence"]["post_hit_mread"]["result"]
        == goal["direction_program"]["decade"]["mread_evidence"]
        and pl["inputs"] == inputs
        and pl["trajectory"]["recipe"] == recipe()
        and pl["folds"] == raw["folds"]
        and pl["previous_result"] == lane["result"]
        and out["plan"] == previous["plan"]
        and out["decision"]
        == decision(out["pages"])
        == dict(status="SIZE_ONLY", stops=[], missing=[])
        and out["source_unchanged"]
        and not out["sequence_updates"]
        and not out["test_data_used"]
        and not out["dev_scored"]
        and not pl["TEST_authorized"],
        "ABSTAIN_SOURCE",
    )
    diag.context.archive_verified(
        previous["final_archive"], previous["plan"], "FINAL", name=boot.MREAD
    )
    inputs[r.MOVE_CK] = out["outputs"][r.MOVE_CK]["arrays"]
    h.typed(inputs[r.MOVE_CK], h.EVIDENCE / boot.MREAD / r.MOVE_CK)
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


def comparison(net, select, mask, slots, wt):
    vals = []
    result = {}
    for key, big in (("large", True), ("smaller", False)):
        take = mask & (net >= 0) & ((net == 2) == big)
        ids = slots[take]
        result[key] = dict(
            n=len(ids), kept=int(select[take].sum()), weeks=len(np.unique(ids))
        )
        if len(ids) < 100 or result[key]["weeks"] < 8:
            continue
        total = wt @ np.bincount(ids, minlength=wt.shape[1])
        if (total > 0).all():
            vals.append(
                (
                    select[take].mean(),
                    (wt @ np.bincount(ids[select[take]], minlength=wt.shape[1]))
                    / total,
                )
            )
    result["interval"] = (
        r.blocks.summary(vals[0][0] - vals[1][0], vals[0][1] - vals[1][1], test=False)
        if len(vals) == 2
        else None
    )
    return result


def audit_page(d, net, logit, slots, wt, fold, year):
    need(
        np.isfinite(logit).all()
        and logit.shape == net.shape
        and not ((net >= 0) & ~d["issued"]).any(),
        "ABSTAIN_ISSUED",
    )
    keep = d["issued"] & (logit > 0)
    side = d["side"]
    masks = dict(all=side >= 0, up=side == 1, down=side == 2)
    contrast = {k: comparison(net, keep, take, slots, wt) for k, take in masks.items()}

    def panel(mask):
        known = mask & (side > 0)
        return dict(
            issued=int((mask & d["issued"]).sum()),
            missing=int((mask & d["issued"] & (side < 0)).sum()),
            equal=int((mask & (side == 0)).sum()),
            large=int((mask & (net == 2)).sum()),
            ordered=int((mask & np.isin(d["state"], [5, 6]) & (side >= 0)).sum()),
            simultaneous=int((mask & (d["state"] == 3) & (side >= 0)).sum()),
            direction=pool.scored.score.binary(d["recent"][known], side[known] == 1),
        )

    splits = {"all": d["issued"], "large": net == 2}
    splits.update(
        {
            k: v
            for k, v in r.blocks.masks(d, fold["cuts"], fold["limits"])
            if k.startswith(("regime_", "session_", "volatility_", "mtf_"))
        }
    )
    for mo, sl in r.w._issue_months(d["issue"], year).items():
        if sl.stop > sl.start:
            splits[mo] = np.zeros(len(net), bool)
            splits[mo][sl] = True
    groups = {}
    for name, v in splits.items():
        pair = {}
        for arm, mask in (("base", v), ("keep", v & keep)):
            pair[arm] = panel(mask)
            use = mask & (side > 0)
            pair[arm]["supported"] = r.blocks.counts(
                d["recent"][use], side[use] == 1, slots[use]
            )["supported"]
        groups[name] = pair
    return dict(size=contrast, groups=groups)


def verdict(pages):
    out = {}
    for year in ("2022", "2023", "2024"):
        page = pages[year]
        effects = [page["size"][k]["interval"] for k in ("all", "up", "down")]
        size = (
            "UNRESOLVED"
            if not all(effects)
            else "PASS"
            if all(min(e["lo"], e["point"]) > 0 for e in effects)
            else "FAIL"
        )
        checks = {}
        for k in ("all", "large"):
            x, y = (page["groups"][k][arm] for arm in ("base", "keep"))
            if not (x["supported"] and y["supported"]):
                checks[k] = "UNRESOLVED"
                continue
            a, b = x["direction"], y["direction"]
            checks[k] = (
                "PASS"
                if (
                    abs(b["up_bias"]) < abs(a["up_bias"])
                    and b["balanced"] > a["balanced"]
                    and all(b[t] >= a[t] for t in ("recall_up", "recall_down"))
                    and all(b[t] <= a[t] for t in ("brier", "log_loss"))
                )
                else "FAIL"
            )
        out[year] = dict(size=size, direction=checks)
    return out


def hour_paths(t, prices, atr, d, keep):
    """Same issues. Only full wall-clock hours enter comparisons of the two anchors."""
    issue, rows = d["issue"], d["rows"]
    need(
        np.array_equal(t[rows], issue)
        and np.all(np.diff(rows) == 1)
        and np.all(issue % moves.BAR == 0)
        and np.all(np.diff(issue) > 0)
        and keep.shape == issue.shape,
        "HOUR_CLOCK",
    )
    grid = issue[:, None] + moves.BAR * np.arange(1, 13)
    at = np.minimum(np.searchsorted(t, grid), len(t) - 1)
    whole = (t[at] == grid).all(1)
    need(
        d["issued"][whole].all()
        and np.isfinite(atr[rows]).all()
        and (atr[rows] > 0).all(),
        "HOUR_OBSERVABLE",
    )
    bars = prices[at[whole]]
    width = atr[rows[whole], None]
    current = prices[rows[whole], 3:4]
    later = bars[:, 0, 3, None]
    result = dict(
        rows=len(issue),
        steps_m5=int((np.diff(issue) == moves.BAR).sum()),
        gaps=int((np.diff(issue) > moves.BAR).sum()),
        full=int(whole.sum()),
        incomplete=int((~whole).sum()),
    )

    def hits(anchor, start, dist):
        up = bars[:, start:, 1] - anchor >= dist
        down = anchor - bars[:, start:, 2] >= dist
        return tuple(
            np.where(a.any(1), a.argmax(1) + start + 1, 13) for a in (up, down)
        )

    for name, scale in (("half", 0.5), ("one", 1.0)):
        u, v = hits(current, 0, scale * width)
        a, b = hits(later, 1, scale * width)
        if scale == 0.5:
            prev = np.select(
                [(a == 13) & (b == 13), b == 13, a == 13, a == b, a < b],
                [0, 1, 2, 3, 5],
                default=6,
            )
            need(np.array_equal(prev, d["state"][whole]), "HOUR_ORDER")
        up, down = u <= 12, v <= 12
        both = up & down
        legacy = (a <= 12).astype(int) + 2 * (b <= 12)
        now = up.astype(int) + 2 * down
        matrix = np.bincount(4 * now + legacy, minlength=16).reshape(4, 4)
        result[name] = dict(
            now_by_delayed=matrix.tolist(),
            up_first=int((u < v).sum()),
            down_first=int((u > v).sum()),
            simultaneous=int((both & (u == v)).sum()),
            ordered=int((both & (u != v)).sum()),
            first_bar=int(((u == 1) | (v == 1)).sum()),
            net_small_after_touch=int(
                (
                    (now != 0)
                    & (abs(bars[:, -1, 3] - later[:, 0]) < scale * width[:, 0])
                ).sum()
            ),
            kept=np.bincount(now[keep[whole]], minlength=4).tolist(),
        )
    return result


def assess(p, guard):
    t, prices, atr = moves.size_source(p, guard)
    old = read(p["parent_result"])
    ck = old["outputs"][r.MOVE_CK]
    arrays = a.load_named(ck["arrays"], guard, tuple(ck["array_headers"]))
    need(r.w.digest(arrays) == old["checkpoint_sha256"], "ABSTAIN_RESTORE")
    pages = {}
    for year, file in zip(grad.YEARS, grad.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        cache = a.load_named(p["inputs"][file], guard, grad.KEYS)
        rows, issue = d["rows"], d["issue"]
        need(
            moves.decade.year_axis(key, rows, issue) == entry["axis"]
            and np.array_equal(t[rows], issue)
            and all(np.array_equal(d[k], cache[k]) for k in ("issue", "rows"))
            and pool.scored.tables(d, year) == read(entry["result"])["table"],
            "ABSTAIN_AXIS",
        )
        _, sl = r.prior.split(issue, year)
        x = np.column_stack(
            ((prices[rows, 1] - prices[rows, 2]) / atr[rows], cache["hidden"])
        )
        tag = checkpoint_prefix(key)
        z = predict(
            x, {k.removeprefix(tag): v for k, v in arrays.items() if k.startswith(tag)}
        )[sl]
        net = moves.size_bands(t, prices, issue, atr[rows], d["side"], d["state"])[
            "net"
        ][sl]
        sub = {k: v[sl] for k, v in d.items()}
        _, slots, wt = pool.stratified([sub["issue"]])
        fold = read(entry["plan"])
        before = old["pages"][key]
        need(
            errors(z, net, slots, wt) == before["losses"]
            and moves.rank_page(
                sub, dict(net=net), x[sl, 0], slots, wt, fold, year, paired=z
            )
            == {k: before[k] for k in ("primary", "groups", "months")},
            "ABSTAIN_REPLAY",
        )
        pages[key] = audit_page(sub, net, z[:, 1], slots, wt, fold, year)
        pages[key]["hour"] = hour_paths(
            t, prices, atr, sub, sub["issued"] & (z[:, 1] > 0)
        )
    need(
        r.w.digest(arrays) == old["checkpoint_sha256"]
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"]
        and set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()},
        "ABSTAIN_COMPLETE",
    )
    return dict(
        pages=pages,
        decision=verdict(pages),
        model_forwards=0,
        readout_replays=3,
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "ABSTAIN_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "ABSTAIN_BOOT")
    diag.execute(NAME, PARENT, plan, assess, FIREWALL)
