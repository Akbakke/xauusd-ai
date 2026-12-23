"""Do fixed active-state direction scores transfer to observed +5 to +60 closes?"""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_side_prior_v1 as source

r, h, boot, diag = source.r, source.h, source.boot, source.diag
read, ref, need = r.read, r.ref, r.need
pool, blocks = r.pool, r.blocks
NAME = "M5_FIRST_PASSAGE_POST_HIT_DI_CLOSE_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    h.EVIDENCE / (NAME + "_" + k + ".json") for k in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(h.EVIDENCE / boot.DIREAD / "TERMINAL.json"),
    sha256="e760fc5bc42e5d45cefa14b2453475772d8663c9fb253d7f47366e358217b598",
)
ARMS = ("control", "trial", "recent", "pcontrast")
LOSSES = ("brier", "log_loss")


def protocol():
    return dict(
        scope="Zero-update transfer from DIREAD M5 to actual +5 to +60 close direction. All issued known unequal pairs, July-December 2022, 2023 and 2024 TRAIN. Account for unscheduled, unknown and equal separately. Never filter by future activity.",
        frozen=r.recipe(r.DIRECT),
        references="Compare trial to the uncentered OREAD control. Also report chronological recent and PCONTRAST on exactly the same rows. Keep the original first and ordered opposite forecasts intact.",
        support=blocks.protocol()["support"],
        uncertainty=pool.protocol()["blocks"],
        seed=blocks.SEED,
        decision="All years and pooled require both classes and calls supported, higher AUC above 0.5, balanced accuracy above 0.5, strictly lower Brier, log loss and absolute UP bias, neither recall nor mean absolute monthly bias worse. In 2024 and pooled require both upper 97.5 percentiles below zero. Stop for jointly worse balanced accuracy and both losses in any supported group. Missing support is unresolved. No selection, scaling, refit, DEV or TEST.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = pool.scored.check.closed(policy, boot.DIREAD, PARENT)
    old = read(lane["plan"], r.run.side(boot.DIREAD, "PLAN"))
    out = read(lane["result"], h.EVIDENCE / boot.DIREAD / "RESULT.json")
    prev, base, inputs, evidence = source.direct_sources(policy, boot.direct_di_boot())
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and q["first_comparison"] == goal["direction_program"]["first_comparison"]
        and lane["result"]
        == goal["evidence"]["post_hit_diread"]["result"]
        == goal["direction_program"]["decade"]["diread_evidence"]
        and lane["result"]["sha256"]
        == "02752dd6c15e028167e5f9efe84a146aa253640267865e5cce4b919e30af9320"
        and out["plan"] == lane["plan"]
        and out["claim"] == lane["claim"]
        and out["source_unchanged"]
        and out["matched_inputs_unchanged"]
        and not out["payload"]["denied_attempts"]
        and not any(
            out[k]
            for k in (
                "dev_scored",
                "test_data_used",
                "sequence_updates",
                "scaling_authorized",
                "selection",
            )
        )
        and out["decision"]["status"] == "FAIL"
        and out["decision"]
        == source.check_branch(
            read(old["parent_result"]),
            "control",
            out["pages"],
            out["months"],
            out["regimes"],
        )
        and old["trajectory"]["recipe"] == r.recipe(r.DIRECT)
        and old["previous_result"] == prev["result"]
        and old["inputs"] == inputs
        and old["evidence"] == evidence
        and all(
            old[k] == base[k]
            for k in (
                "parent_result",
                "state_result",
                "folds",
                "state_certificate",
                "train_rows",
            )
        ),
        "DI_CLOSE_PARENT",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=boot.DIREAD
    )
    inputs[r.DI_CK] = out["outputs"][r.DI_CK]["arrays"]
    h.typed(inputs[r.DI_CK], h.EVIDENCE / boot.DIREAD / r.DI_CK)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        parent_result=lane["result"],
        state_result=old["state_result"],
        oriented_result=old["parent_result"],
        folds=old["folds"],
        state_certificate=old["state_certificate"],
        train_rows=old["train_rows"],
        inputs=inputs,
        evidence=[q["host_observation"], *evidence],
        expected_boot=read(q["host_observation"])["boot"],
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
    )


def close_panel(d, take, weeks, sampling=None, *, arms=ARMS):
    side = d["side"][take]
    issued = d["issued"][take]
    need(
        np.isin(side, [-1, 0, 1, 2]).all() and (issued | (side == -1)).all(),
        "DI_CLOSE_COVERAGE",
    )
    use = take & (d["side"] > 0)
    up = d["side"][use] == 1
    gaps = {k: d[k][use] for k in arms}
    stats = {
        k: dict(
            pool.scored.score.binary(v, up), counts=blocks.counts(v, up, weeks[use])
        )
        for k, v in gaps.items()
    }
    page = dict(
        rows=len(side),
        unscheduled=int((~issued).sum()),
        unknown=int((issued & (side < 0)).sum()),
        equal=int((side == 0).sum()),
        n=len(up),
        arms=stats,
        path=pool.scored.path_scores(
            *(d[k][take] for k in ("recent_first", "recent_turn", "event", "state"))
        ),
    )
    ordered = np.isin(d["state"][use], [5, 6])
    page["ordered"] = dict(
        n=int(ordered.sum()),
        **{
            k: int((ordered & np.where(up, gaps[k] > 0, gaps[k] < 0)).sum())
            for k in arms
        },
    )
    if sampling is not None:
        slots, wt = sampling
        idx = slots[use]
        need(len(up) and up.any() and not up.all(), "DI_CLOSE_OUTCOMES")
        for k, g in gaps.items():
            stats[k]["vs_neutral"] = blocks.accounting(g, 0.0, up, stats[k])

        def losses(g):
            return (
                np.square(blocks.prob(g) - up),
                np.logaddexp(0, np.where(up, -g, g)),
            )

        trial = losses(gaps["trial"])
        page["paired"] = {
            k: {
                name: r.paired(a - b, idx, wt)
                for name, a, b in zip(LOSSES, trial, losses(gaps[k]), strict=True)
            }
            for k in arms
            if k != "trial"
        }
        rank = [
            blocks.weighted_auc(idx, gaps[k], up, np.vstack([np.ones(wt.shape[1]), wt]))
            for k in arms[:2]
        ]
        need(
            all(
                abs(v[0] - stats[k]["auc"]) < 1e-12
                for k, v in zip(ARMS[:2], rank, strict=True)
            ),
            "DI_CLOSE_AUC",
        )
        diff = rank[1] - rank[0]
        page["auc_change"] = blocks.summary(diff[0], diff[1:], test=False)
    return page


def verdict(pages, months):
    stops, missing = [], []
    for y in pool.WINDOWS:
        group = pages[y]
        overall = group["all"]
        items = [
            v
            for k, v in sorted(months.items())
            if y == "pooled" or k.startswith(y + "-")
        ]
        need(
            len(items) == (18 if y == "pooled" else 6) and len(group) == 50,
            "DI_CLOSE_WINDOWS",
        )
        for key, m in sorted(group.items()):
            c, t = (m["arms"][k] for k in ARMS[:2])
            if not (c["counts"]["supported"] and t["counts"]["supported"]):
                missing.append(y + "_" + key)
            elif (
                key != "all"
                and t["balanced"] < c["balanced"]
                and all(t[k] > c[k] for k in LOSSES)
            ):
                stops.append(y + "_group_" + key)
        c, t = (overall["arms"][k] for k in ARMS[:2])
        if not all(a["counts"]["supported"] for a in (c, t)) or any(
            not m["n"] for m in items
        ):
            missing.append(y + "_coverage")
            continue

        def monthly(k):
            return sum(abs(v["arms"][k]["up_bias"]) for v in items)

        tests = dict(
            auc=t["auc"] > max(0.5, c["auc"]),
            balanced=t["balanced"] > 0.5,
            recall_up=t["recall_up"] >= c["recall_up"],
            recall_down=t["recall_down"] >= c["recall_down"],
            bias=abs(t["up_bias"]) < abs(c["up_bias"]),
            monthly_bias=monthly("trial") <= monthly("control"),
        )
        for loss, z in overall["paired"]["control"].items():
            tests[loss] = z["delta"] < 0 and (
                y not in ("2024", "pooled") or z["ci"][1] < 0
            )
        stops.extend(y + "_" + k for k, v in tests.items() if not v)
    return dict(
        status="FAIL" if stops else "UNRESOLVED" if missing else "DIAGNOSTIC_ONLY",
        stops=stops,
        missing=missing,
    )


def replay(d, raw, cache, later, year, weights, parent):
    saved, pair, direct = weights
    k = f"beta_{year}_M5_side"
    j = r.SCALES.index("M5")
    ids = r.cells(d, j)
    before = r.orient_predict(
        ids, cache["hidden"], saved[k], pair[k], pair[k + "_oriented"]
    )[later, 0]
    x = raw["context"][
        later, :, blocks.regimes.FIELDS.index("di_spread_signed")
    ].astype(float)
    gap = source.direct_predict(
        x, d["current_direction_known"][later, j], before, direct[k]
    )
    # The separate label is only a replay check, never a forecast input or filter.
    active, up = r.labels(d, j)["side"]
    active = active[later]
    for i, arm in enumerate(ARMS[:2]):
        old = parent["pages"][year]["M5"]["side"][arm]
        actual = pool.first.dm.stats(gap[active, i], up[later][active])
        need(all(old[key] == v for key, v in actual.items()), "DI_CLOSE_FROZEN")
    data = {
        k: raw[k][later]
        for k in (
            "issue",
            "issued",
            "side",
            "recent",
            "pcontrast",
            "recent_first",
            "recent_turn",
            "event",
            "state",
        )
    }
    return dict(data, control=gap[:, 0], trial=gap[:, 1])


def assess(rows, masks, *, arms=ARMS):
    pages, months = {}, {}
    for y in pool.WINDOWS:
        pooled = y == "pooled"

        def combine(parts):
            return (
                {
                    k: np.concatenate([v[k] for v in parts.values()])
                    for k in parts["2022"]
                }
                if pooled
                else parts[y]
            )

        d, groups = combine(rows), combine(masks)
        weeks, slots, wt = pool.stratified(
            [v["issue"] for v in rows.values()] if pooled else [d["issue"]]
        )
        pages[y] = {
            k: close_panel(
                d, mask, weeks, (slots, wt) if k == "all" else None, arms=arms
            )
            for k, mask in groups.items()
        }
        if not pooled:
            for m, sl in r.w._issue_months(d["issue"], int(y)).items():
                if sl.stop > sl.start:
                    mask = np.zeros(len(weeks), bool)
                    mask[sl] = True
                    months[m] = close_panel(d, mask, weeks, arms=arms)
    return pages, months


def measure(p, guard):
    results = [read(p[k]) for k in ("state_result", "oriented_result", "parent_result")]
    weights = [
        r.a.load_named(p["inputs"][name], guard, tuple(out["trace"]))
        for name, out in zip((r.CK, r.PAIR, r.DI_CK), results, strict=True)
    ]

    def unchanged():
        return all(
            r.w.digest(w) == z["checkpoint_sha256"]
            for w, z in zip(weights, results, strict=True)
        )

    need(unchanged() and tuple(blocks.regimes.TF) == tuple(r.SCALES), "DI_CLOSE_DIGEST")
    states = r.state.states(p, guard)
    rows, masks = {}, {}
    for year, file in zip(r.prior.grad.YEARS, r.prior.grad.FILES, strict=True):
        y = str(year)
        entry = p["folds"][y]
        old = read(entry["plan"])
        d, raw, cache, _, later, axis = r.read_fold(p, guard, states, year, file)
        need(
            axis == results[-1]["axis"][y]
            and pool.scored.tables(raw, year) == read(entry["result"])["table"],
            "DI_CLOSE_AXIS",
        )
        rows[y] = replay(d, raw, cache, later, y, weights, results[-1])
        masks[y] = {
            k: v[later] for k, v in blocks.masks(raw, old["cuts"], old["limits"])
        }
    pages, months = assess(rows, masks)
    need(
        unchanged()
        and len(months) == 18
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()}
        and h.current_live_boot() == p["expected_boot"],
        "DI_CLOSE_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        axis=results[-1]["axis"],
        decision=verdict(pages, months),
        order_rejected=True,
        matched_inputs_unchanged=True,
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


def price_recipe():
    spec = protocol()
    return dict(
        role=r.PRICE,
        field="di_spread_signed",
        scales=list(r.SCALES),
        control="Original chronological recent logit for known unequal +5 to +60 close, matched to DI_CLOSE. PCONTRAST is a separate reference.",
        trial="Add five slopes using the last closed signed DI spreads. Standardize on issued earlier rows and train only known unequal pairs. No intercept. Per-year unit-weight 12 zero-start Newton steps using initial mean diagonal ridge. Do not alter threshold, other horizons, equal mass, first or ordered hit.",
        split="TRAIN 2022-24 separately. Fit only issue + 24h strictly before July 1. Reload all three heads before assessing July to December. No sequence updates, selection, DEV, TEST or scaling.",
        support=spec["support"],
        uncertainty=spec["uncertainty"],
        seed=spec["seed"],
        decision=spec["decision"]
        + " Also reject fewer correct ordered double-hit cases. No scale or selection.",
    )


def price_sources(policy, ctx):
    lane = pool.first.pcfit.ten.previous(ctx, policy)
    old = read(lane["plan"], PLAN)
    out = read(lane["result"], ROOT / "RESULT.json")
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    folds, inputs, evidence = pool.folds(policy)
    need(
        lane["result"]
        == goal["evidence"]["post_hit_di_close"]["result"]
        == goal["direction_program"]["decade"]["di_close_evidence"]
        and out["decision"] == verdict(out["pages"], out["months"])
        and out["source_unchanged"]
        and out["matched_inputs_unchanged"]
        and not out["payload"]["denied_attempts"]
        and old["protocol"] == protocol()
        and old["parent_terminal"] == PARENT
        and old["folds"] == folds
        and all(old["inputs"][k] == v for k, v in inputs.items()),
        "DIFIT_SOURCE",
    )
    evidence.extend(
        lane[k] for k in ("terminal", "plan", "claim", "result", "final_archive")
    )
    return lane, old, inputs, evidence


def price_verdict(pages, months):
    v = verdict(pages, months)
    for y in pool.WINDOWS:
        ordered = pages[y]["all"]["ordered"]
        if ordered["trial"] < ordered["control"]:
            v["stops"].append(y + "_ordered")
            v["status"] = "FAIL"
    return v


def fit_price(p, guard):
    need(
        p["role"] == r.PRICE
        and p["trajectory"]["recipe"] == price_recipe()
        and p["output_names"] == [r.PRICE_CK]
        and p["updates_per_arm"] == r.STEPS == 12
        and not any(
            p[k]
            for k in (
                "selection",
                "dev_scored",
                "TEST_authorized",
                "full_epoch",
                "scaling_authorized",
            )
        )
        and tuple(blocks.regimes.TF) == tuple(r.SCALES),
        "DIFIT_PLAN",
    )
    parent = read(p["previous_result"])
    coeff, trace, rows, masks = {}, {}, {}, {}
    for y in pool.WINDOWS[:-1]:
        entry = p["folds"][y]
        raw = r.a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        fit, later = r.prior.split(raw["issue"], int(y))
        axis = parent["axis"][y]
        need(
            r.state.decade.year_axis(y, raw["rows"], raw["issue"]) == entry["axis"]
            and axis["fit"] == fit.stop
            and axis["purged"] == later.start - fit.stop
            and axis["first_assessed"] == int(raw["issue"][later.start])
            and axis["last_fit_mature"] == int(raw["issue"][fit.stop - 1] + r.prior.DAY)
            and np.isin(raw["side"], [-1, 0, 1, 2]).all()
            and (raw["issued"] | (raw["side"] == -1)).all(),
            "DIFIT_AXIS",
        )
        x = raw["context"][
            :, :, blocks.regimes.FIELDS.index("di_spread_signed")
        ].astype(float)
        need(
            x.shape == (len(raw["side"]), 5) and (np.abs(x) <= 1).all(), "DIFIT_DOMAIN"
        )
        key = "beta_" + y
        side = raw["side"][fit]
        digest = r.w.digest(raw)
        coeff[key], trace[key] = source.direct_fit(
            x[fit], raw["issued"][fit], side > 0, side == 1, raw["recent"][fit]
        )
        rows[y] = (raw, x, later, digest)
    need(
        len(coeff) == 3
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()},
        "DIFIT_INPUTS",
    )
    item = r.a.save(p, r.PRICE_CK, coeff)
    back = r.a.load_named(item["arrays"], guard, tuple(coeff))
    digest = r.w.digest(coeff)
    need(r.w.digest(back) == digest, "DIFIT_CHECKPOINT")
    for y, (raw, x, later, initial) in rows.items():
        entry = p["folds"][y]
        old = read(entry["plan"])
        before = raw["recent"][later]
        gap = source.direct_predict(
            x[later], raw["issued"][later], before, back["beta_" + y]
        )
        rows[y] = {
            k: raw[k][later]
            for k in (
                "issue",
                "issued",
                "side",
                "pcontrast",
                "recent_first",
                "recent_turn",
                "event",
                "state",
            )
        }
        rows[y].update(control=before, trial=gap[:, 1])
        masks[y] = {
            k: v[later] for k, v in blocks.masks(raw, old["cuts"], old["limits"])
        }
        need(
            initial == r.w.digest(raw)
            and pool.scored.tables(raw, int(y)) == read(entry["result"])["table"],
            "DIFIT_UNCHANGED",
        )
    pages, months = assess(rows, masks, arms=("control", "trial", "pcontrast"))
    for group, previous in [(months, parent["months"])] + [
        (pages[k], parent["pages"][k]) for k in pool.WINDOWS
    ]:
        need(
            group.keys() == previous.keys()
            and all(
                v["arms"]["control"] == previous[k]["arms"]["recent"]
                and v["arms"]["pcontrast"] == previous[k]["arms"]["pcontrast"]
                and v["path"] == previous[k]["path"]
                for k, v in group.items()
            ),
            "DIFIT_MATCH",
        )
    need(r.w.digest(back) == digest, "DIFIT_DIGEST")
    return dict(
        role=r.PRICE,
        trajectory=p["trajectory"],
        outputs={r.PRICE_CK: item},
        checkpoint_sha256=digest,
        trace=trace,
        axis=parent["axis"],
        pages=pages,
        months=months,
        decision=price_verdict(pages, months),
        matched_inputs_unchanged=True,
        first_and_turn_unchanged=True,
        native_forwards=0,
        sequence_updates=0,
        updates_per_arm=r.STEPS,
        optimizer_updates=len(coeff) * r.STEPS,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "DI_CLOSE_ENTRY")
    q = read(ref(QUALIFICATION))
    host = read(q["host_observation"])
    h.fresh(host["observation"]["completed_utc"])
    boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    need(host["boot"] == h.current_live_boot(), "DI_CLOSE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
