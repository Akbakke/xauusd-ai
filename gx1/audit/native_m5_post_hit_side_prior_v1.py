"""Replay frozen OREAD branches for the prior and direct DI controls."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_state_readout_v1 as r

h, read, ref, need, boot = r.h, r.read, r.ref, r.need, r.boot
diag = r.state.diag
NAME = "M5_FIRST_PASSAGE_POST_HIT_SIDE_PRIOR_20261223_001"
PARENT = dict(
    path=str(h.EVIDENCE / boot.OREAD / "TERMINAL.json"),
    sha256="070625ea7dc00909dabff2f9d644d1afba48f6e1440ce1ded88ec66b576d68fc",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    h.EVIDENCE / (NAME + "_" + k + ".json") for k in ("PLAN", "SOURCE_QUALIFICATION")
)
ARMS = ("control", "trial")


def protocol():
    return dict(
        scope="Decompose the common UP log odds of OREAD frozen side priors on later TRAIN. No refit, selection, DEV, TEST, scale or trading.",
        parent=r.recipe(r.ORIENT),
        change="Within known activity at issue, subtract the equal mean of the two opposite starting direction offsets from the issued UP logit. Both prior cells must have been observed on earlier fit rows. Otherwise preserve the exact source. Leave every other term including 0.5 threshold unchanged.",
        comparison="Replay each of the two parent branches against its own centered copy on every scale. Reconstruct control counts, scores, monthly and regime tables. No selection across branches.",
        decision="Keep all inherited OREAD gates including held-year and pooled paired intervals. Also require strictly lower absolute M5 bias in each window. Partial bias reductions without both recalls and later loss evidence do not pass.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = r.pool.scored.check.closed(policy, boot.OREAD, PARENT)
    prev = read(lane["plan"], r.run.side(boot.OREAD, "PLAN"))
    out = read(lane["result"], h.EVIDENCE / boot.OREAD / "RESULT.json")
    source, old, inputs, evidence = r.oriented_sources(
        policy, boot.oriented_readout_boot()
    )
    replay = r.decision(out["pages"], out["months"], out["regimes"])
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == goal["direction_program"]["first_comparison"]
        and lane["result"]
        == goal["evidence"]["post_hit_oread"]["result"]
        == goal["direction_program"]["decade"]["oread_evidence"]
        and lane["result"]["sha256"]
        == "db8529c085aed938cf2254ba8f6a6a255c37fb3e9b1707170a9d3555a94cc58f"
        and out["plan"] == lane["plan"]
        and out["source_unchanged"]
        and out["matched_inputs_unchanged"]
        and not any(
            out[k]
            for k in (
                "dev_scored",
                "test_data_used",
                "sequence_updates",
                "scaling_authorized",
            )
        )
        and replay["status"] == out["decision"]["status"] == "FAIL"
        and replay["missing"] == out["decision"]["missing"]
        and sorted(replay["stops"]) == sorted(out["decision"]["stops"])
        and prev["trajectory"]["recipe"] == protocol()["parent"]
        and prev["previous_result"] == source["result"]
        and prev["inputs"] == inputs
        and prev["folds"] == old["folds"]
        and prev["evidence"] == evidence
        and prev["state_certificate"] == old["state_certificate"]
        and prev["train_rows"] == old["train_rows"],
        "SIDE_PRIOR_SOURCE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=boot.OREAD
    )
    inputs[r.PAIR] = out["outputs"][r.PAIR]["arrays"]
    h.typed(inputs[r.PAIR], h.EVIDENCE / boot.OREAD / r.PAIR)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        state_result=source["result"],
        folds=old["folds"],
        state_certificate=old["state_certificate"],
        train_rows=old["train_rows"],
        evidence=[q["host_observation"], *evidence],
        inputs=inputs,
        expected_boot=read(q["host_observation"])["boot"],
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        optimizer_updates=0,
        model_forwards=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
    )


def center(ids, offset, counts):
    n = np.array(counts).reshape(3, 3)
    paired = (n[:, 1:] > 0).all(axis=1)
    paired[0] = False
    # Opposite starting signs have equal weight, irrespective of the later mix.
    shift = offset.reshape(3, 3)[:, 1:].mean(axis=1)
    kept = paired[ids // 3] & (ids % 3 != 0)
    delta = np.where(kept, shift[ids // 3], 0.0)
    return delta, dict(
        active=shift[2].item() if paired[2] else None,
        quiet=shift[1].item() if paired[1] else None,
        available=kept,
    )


def check_branch(original, branch, pages, months, regimes):
    stops = r.decision(pages, months, regimes)
    for key in r.pool.WINDOWS:
        for tf in r.SCALES:
            old, now = original["pages"][key][tf], pages[key][tf]
            need(
                now["side"]["control"] == old["side"][branch]
                and now["switches"]["control"] == old["switches"][branch]
                and all(
                    now[task][loss]["control"] == old[task][loss][branch]
                    for task in ("side", "market")
                    for loss in ("log", "brier")
                )
                and all(
                    v["control"] == original["regimes"][key][tf][group][branch]
                    for group, v in regimes[key][tf].items()
                ),
                "SIDE_PRIOR_REPRODUCE",
            )
        m = regimes[key]["M5"]["all"]
        if abs(m["trial"]["bias"]) >= abs(m["control"]["bias"]):
            stops["stops"].append(key + "_M5_bias_not_lower")
            stops["status"] = "FAIL"
    need(
        all(
            data[tf]["control"] == original["months"][month][tf][branch]
            for month, data in months.items()
            for tf in r.SCALES
        ),
        "SIDE_PRIOR_MONTHS",
    )
    return stops


def direct_sources(policy, ctx):
    lane = r.pool.first.pcfit.ten.previous(ctx, policy)
    old = read(lane["plan"], PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    source, original, inputs, evidence = r.oriented_sources(
        policy, boot.oriented_readout_boot()
    )
    parent = r.pool.scored.check.closed(policy, boot.OREAD, PARENT)
    inputs[r.PAIR] = read(parent["result"])["outputs"][r.PAIR]["arrays"]
    h.typed(inputs[r.PAIR], h.EVIDENCE / boot.OREAD / r.PAIR)
    need(
        lane["result"]
        == goal["evidence"]["post_hit_side_prior"]["result"]
        == goal["direction_program"]["decade"]["side_prior_evidence"]
        and old["protocol"] == protocol()
        and old["parent_terminal"] == PARENT
        and old["parent_result"] == parent["result"]
        and old["parent_plan"] == parent["plan"]
        and old["parent_final"] == parent["final_archive"]
        and old["state_result"] == source["result"]
        and old["inputs"] == inputs
        and old["evidence"][1:] == evidence
        and all(
            old[k] == original[k] for k in ("folds", "state_certificate", "train_rows")
        ),
        "DIREAD_PARENT",
    )
    refs = list(old["evidence"])
    for item in (parent, lane):
        refs.extend(
            item[k] for k in ("terminal", "plan", "claim", "result", "final_archive")
        )
    return lane, old, inputs, refs


def direct_fit(x, issued, use, y, offset):
    mu, sd = x[issued].mean(axis=0), x[issued].std(axis=0)
    need((sd > 0).all() and not (use & ~issued).any(), "DIREAD_SCALE")
    z = (x[use] - mu) / sd
    y, offset = y[use], offset[use]
    beta, tr = r.solver.fit(z, y, np.ones(len(y)), offset, steps=r.STEPS)
    tr["fit"] = {
        name: r.pool.first.dm.forecast_stats(gap, y)
        for name, gap in zip(ARMS, (offset, offset + z @ beta), strict=True)
    }
    return np.concatenate((mu, sd, beta)), tr


def direct_predict(x, known, before, coeff):
    mu, sd, beta = np.split(coeff, 3)
    after = before.copy()
    after[known] += ((x[known] - mu) / sd) @ beta
    return np.column_stack((before, after))


def fit_direct(p, guard):
    need(
        p["role"] == r.DIRECT
        and p["trajectory"]["recipe"] == r.recipe(r.DIRECT)
        and p["output_names"] == [r.DI_CK]
        and p["updates_per_arm"] == r.STEPS == 12
        and tuple(r.blocks.regimes.TF) == tuple(r.SCALES)
        and not any(
            p[k]
            for k in (
                "selection",
                "dev_scored",
                "TEST_authorized",
                "full_epoch",
                "scaling_authorized",
            )
        ),
        "DIREAD_PLAN",
    )
    return _frozen(p, guard, direct=True)


def measure(p, guard):
    return _frozen(p, guard, direct=False)


def _frozen(p, guard, *, direct):
    parent, base = read(p["parent_result"]), read(p["state_result"])
    saved, pair = (
        r.a.load_named(p["inputs"][name], guard, tuple(out["trace"]))
        for name, out in ((r.CK, base), (r.PAIR, parent))
    )

    def unchanged():
        return (
            r.w.digest(saved) == base["checkpoint_sha256"]
            and r.w.digest(pair) == parent["checkpoint_sha256"]
        )

    need(unchanged(), "SIDE_PRIOR_WEIGHTS")
    states = r.state.states(p, guard)
    rows, masks, levels = {}, {}, {}
    coeff, trace = {}, {}
    for year, file in zip(r.prior.grad.YEARS, r.prior.grad.FILES, strict=True):
        key = str(year)
        d, raw, cache, fit, later, axis = r.read_fold(p, guard, states, year, file)
        entry = p["folds"][key]
        old = read(entry["plan"])
        need(
            axis == parent["axis"][key]
            and r.pool.scored.tables(raw, year) == read(entry["result"])["table"],
            "SIDE_PRIOR_AXIS",
        )
        masks[key] = {
            k: v[later] for k, v in r.blocks.masks(raw, old["cuts"], old["limits"])
        }
        levels[key] = {}
        if direct:
            field = r.blocks.regimes.FIELDS.index(p["trajectory"]["recipe"]["field"])
            x = d["direct_di"] = raw["context"][:, :, field].astype(float)
            need(
                x.shape == (len(d["issued"]), 5) and (np.abs(x) <= 1).all(),
                "DIREAD_DOMAIN",
            )
            before_hash = (r.w.digest(raw), r.w.digest(cache))
        for j, tf in enumerate(r.SCALES):
            ids = r.cells(d, j)
            for task in r.TASKS:
                k = f"beta_{key}_{tf}_{task}"
                d[tf + task + "_unseen"] = (
                    np.array(base["trace"][k]["counts"])[ids] == 0
                )
                if task != "side":
                    d[tf + task] = np.repeat(
                        r.predict(ids, cache["hidden"], saved[k])[:, 1:2], 2, axis=1
                    )
                    continue
                d[tf + "_frozen"] = r.orient_predict(
                    ids, cache["hidden"], saved[k], pair[k], pair[k + "_oriented"]
                )
                if direct:
                    use, y = r.labels(d, j)["side"]
                    mask = use[fit] & d["current_direction_known"][fit, j]
                    coeff[k], trace[k] = direct_fit(
                        x[fit],
                        d["issued"][fit],
                        mask,
                        y[fit],
                        d[tf + "_frozen"][fit, 0],
                    )
                    need(
                        trace[k]["fit"]["control"] == parent["trace"][k]["fit"],
                        "DIREAD_MATCHED_FIT",
                    )
                    continue
                delta, level = center(ids, pair[k][:9], parent["trace"][k]["counts"])
                d[tf + "_shift"] = delta
                mask = r.labels(d, j)["side"][0][later]
                level.update(
                    affected=int(level.pop("available")[later][mask].sum()),
                    n=int(mask.sum()),
                )
                levels[key][tf] = level
        rows[key] = {k: v[later] for k, v in d.items()}
        if direct:
            need(
                before_hash == (r.w.digest(raw), r.w.digest(cache)), "DIREAD_UNCHANGED"
            )
    if direct:
        need(
            len(coeff) == 15
            and not guard["denied_attempts"]
            and set(guard["physical_payload_opens"])
            == {x["path"] for x in p["inputs"].values()},
            "DIREAD_INPUTS",
        )
        item = r.a.save(p, r.DI_CK, coeff)
        back = r.a.load_named(item["arrays"], guard, tuple(coeff))
        digest = r.w.digest(coeff)
        need(r.w.digest(back) == digest, "DIREAD_CHECKPOINT")
        for key, d in rows.items():
            for j, tf in enumerate(r.SCALES):
                d[tf + "side"] = direct_predict(
                    d["direct_di"],
                    d["current_direction_known"][:, j],
                    d[tf + "_frozen"][:, 0],
                    back[f"beta_{key}_{tf}_side"],
                )
        pages, months, regimes = r.assess(rows, masks, parent)
        verdict = check_branch(parent, "control", pages, months, regimes)
        need(unchanged() and r.w.digest(back) == digest, "DIREAD_WEIGHTS")
        return dict(
            role=r.DIRECT,
            trajectory=p["trajectory"],
            outputs={r.DI_CK: item},
            checkpoint_sha256=digest,
            trace=trace,
            axis=parent["axis"],
            pages=pages,
            months=months,
            regimes=regimes,
            decision=verdict,
            matched_inputs_unchanged=True,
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
    branches = {}
    for i, branch in enumerate(ARMS):
        for d in rows.values():
            for tf in r.SCALES:
                before = d[tf + "_frozen"][:, i]
                d[tf + "side"] = np.column_stack((before, before - d[tf + "_shift"]))
        pages, months, regimes = r.assess(rows, masks, parent)
        verdict = check_branch(parent, branch, pages, months, regimes)
        branches[branch] = dict(
            pages=pages, months=months, regimes=regimes, decision=verdict
        )
    need(
        unchanged()
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()}
        and h.current_live_boot() == p["expected_boot"],
        "SIDE_PRIOR_COMPLETE",
    )
    return dict(
        branches=branches,
        levels=levels,
        decision={k: v["decision"]["status"] for k, v in branches.items()},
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "SIDE_PRIOR_ENTRY")
    q = read(ref(QUALIFICATION))
    host = read(q["host_observation"])
    h.fresh(host["observation"]["completed_utc"])
    boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    need(host["boot"] == h.current_live_boot(), "SIDE_PRIOR_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
