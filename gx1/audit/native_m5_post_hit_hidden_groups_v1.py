"""Account for a failed hidden readout across the fixed, causal TRAIN masks."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_hidden_v1 as prior

pool = prior.pool

h, diag, need, read, ref = pool.h, pool.diag, pool.need, pool.read, pool.ref
boot, a, blocks, scored = pool.boot, pool.a, pool.blocks, pool.scored
NAME = "M5_FIRST_PASSAGE_POST_HIT_HIDDEN_GROUPS_20261222_001"
PARENT_NAME = prior.run.ROLES[prior.ROLE]
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="416bddff7f7feb60e6007af926fa5cceaa548b4bafcace1aed62aba65ea8d6c9",
)
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
SCOPE = "Account for the frozen rejected HREAD correction on all existing TRAIN groups for July through December of 2022, 2023 and 2024. No refit, selection, DEV, TEST, trading or scaling."
grad = prior.grad


def protocol():
    return dict(
        scope=SCOPE,
        reference=prior.recipe(),
        groups="All 50 existing masks from each prior-year fit, including confidence of fold PCONTRAST. Use masks at issue before joining outcomes. Coverage out of all scheduled issues. Keep first hit and ordered forecasts unchanged.",
        uncertainty="Same stratified 4-week blocks, seed and 10000 draws as the parent. Report worst supported point Brier degradation. Require both UP and DOWN calls and outcomes on >=100 rows over >=8 weeks per model. Unadjusted intervals are descriptive after group inspection.",
        decision="Preserve rejection regardless of any subgroup. Report weaker regimes, never select them.",
    )


def frozen(policy):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = scored.check.closed(policy, PARENT_NAME, PARENT)
    old = read(lane["plan"], prior.run.side(PARENT_NAME, "PLAN"))
    out = read(lane["result"], h.EVIDENCE / PARENT_NAME / "RESULT.json")
    previous, folds, inputs, evidence = prior.frozen(policy, prior.boot.passage_boot(PARENT_NAME))
    need(
        lane["result"]
        == goal["evidence"]["post_hit_hread"]["result"]
        == goal["direction_program"]["decade"]["hread_evidence"]
        and old["trajectory"]["recipe"] == prior.recipe()
        and old["previous_terminal"] == previous["terminal"]
        and old["inputs"] == inputs
        and old["folds"] == folds
        and old["evidence"] == evidence
        and out["plan"] == lane["plan"]
        and out["source_unchanged"]
        and out["decision"] == prior.decision(out["pages"], out["months"])
        and out["decision"]["status"] == "FAIL"
        and out["optimizer_updates"] == 12
        and out["first_and_turn_unchanged"]
        and out["equal_unchanged"]
        and not any(
            out[k]
            for k in (
                "sequence_updates",
                "native_forwards",
                "dev_scored",
                "test_data_used",
                "scaling_authorized",
            )
        ),
        "HG_PARENT",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=PARENT_NAME)
    inputs[prior.CK] = out["outputs"][prior.CK]["arrays"]
    h.typed(inputs[prior.CK], h.EVIDENCE / PARENT_NAME / prior.CK)
    return folds, inputs, evidence


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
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
        and program["decade"]["one_epoch_gate"] == scored.ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"],
        "HG_SCOPE",
    )
    results, inputs, evidence = frozen(policy)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        folds=results,
        years=[job.YEAR for job in pool.FOLDS],
        axes={k: v["axis"] for k, v in results.items()},
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
    )


def groups(data, masks, weights):
    total = int(data["issued"].sum())
    result = {}
    for name, take in masks.items():
        scheduled = take & data["issued"]
        valid = take & (data["side"] > 0)
        need((~valid | scheduled).all() and total > 0, "HG_SCHEDULE")
        p = grad.previous.paired(data, valid, weights)
        report = scored.panel(data, take)
        need(
            all(
                report["direction"][k] == p["scores"][k]
                for k in ("history", "recent", "pcontrast", "recent_prior")
            )
            and report["issued"] == int(scheduled.sum()),
            "HG_MATCH",
        )
        supported = all(v["supported"] for v in p["support"].values())
        p.update(
            scheduled=report["issued"],
            rows=report["rows"],
            coverage=report["issued"] / total,
            ordered=int((valid & np.isin(data["state"], [5, 6])).sum()),
            path=report["path"]["recent"],
            supported=supported,
        )
        result[name] = p
    return result


def describe(panels):
    supported = [k for k, v in panels.items() if k != "all" and v["supported"]]
    comparable = [k for k in supported if panels[k]["delta"].get("brier") is not None]

    def extreme(field):
        return max(comparable, key=lambda k: (field(panels[k]), k)) if comparable else None

    return dict(
        supported=len(supported),
        comparable=len(comparable),
        worse_brier=sum(panels[k]["delta"]["brier"]["point"] > 0 for k in comparable),
        worst=extreme(lambda x: x["delta"]["brier"]["point"]),
        largest_original_bias=extreme(lambda x: abs(x["scores"]["recent"]["up_bias"])),
        weakest_original_balanced=extreme(lambda x: -x["scores"]["recent"]["balanced"]),
    )


def measure(p, guard):
    origin = read(p["parent_result"])
    beta = a.load_named(p["inputs"][prior.CK], guard, tuple("beta_" + y for y in pool.WINDOWS[:-1]))
    need(prior.w.digest(beta) == origin["checkpoint_sha256"], "HG_WEIGHTS")
    rows, masks, months = [], [], {}
    for year, file in zip(grad.YEARS, grad.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        old, base = read(entry["plan"]), read(entry["result"])
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        cached = a.load_named(p["inputs"][file], guard, grad.KEYS)
        issue = d["issue"]
        need(
            all(np.array_equal(cached[k], d[k]) for k in ("rows", "issue"))
            and scored.check.decade.digest(issue) == entry["axis"]["issue_ns_sha256"]
            and scored.check.decade.digest(d["rows"]) == entry["axis"]["source_rows_sha256"]
            and scored.tables(d, year) == base["table"],
            "HG_AXIS",
        )
        _, sl = prior.split(issue, year)
        select = dict(blocks.masks(d, old["cuts"], old["limits"]))
        need(
            set(select) == set(base["analysis"]["groups"]) and len(select) == 50 and select["all"].all(),
            "HG_MASKS",
        )
        masks.append({k: v[sl] for k, v in select.items()})
        pred = prior.predict(d["recent"], cached["hidden"], cached["probs"], beta["beta_" + key])
        row = {k: v[sl] for k, v in d.items()}
        row["candidate"] = pred[sl]
        rows.append(row)
        for m, z in prior.w._issue_months(row["issue"], year).items():
            if z.stop > z.start:
                months[m] = grad.previous.scores({k: v[z] for k, v in row.items()}, row["side"][z] > 0)
    need(
        months == origin["months"]
        and len(months) == 18
        and prior.w.digest(beta) == origin["checkpoint_sha256"],
        "HG_MONTHS",
    )
    _, slots, weights = pool.stratified([d["issue"] for d in rows])
    pages = {}
    cursor = 0
    for key, d, sel in zip(pool.WINDOWS[:-1], rows, masks, strict=True):
        n = len(d["issue"])
        x = slots[cursor : cursor + n]
        cursor += n
        d["week"] = x
        pages[key] = groups(dict(d, week=x - x[0]), sel, weights[:, x[0] : x[-1] + 1])
    joint = {k: np.concatenate([d[k] for d in rows]) for k in rows[0]}
    combined = {k: np.concatenate([v[k] for v in masks]) for k in masks[0]}
    pages["pooled"] = groups(joint, combined, weights)
    for key, v in pages.items():
        panel = v["all"]
        page = origin["pages"][key]
        need(
            panel["scores"]["recent"] == page["scores"]["control"]
            and panel["scores"]["candidate"] == page["scores"]["trial"]
            and panel["scheduled"] == page["scheduled"]
            and panel["ordered"] == page["ordered"]
            and panel["delta"] == page["delta"],
            "HG_REPLAY",
        )
    for k, v in pages["pooled"].items():
        annual = [pages[y][k] for y in pool.WINDOWS[:-1]]
        need(
            all(v[f] == sum(g[f] for g in annual) for f in ("rows", "scheduled", "ordered"))
            and all(
                v["scores"][m]["n"] == sum(g["scores"][m]["n"] for g in annual)
                for m in ("recent", "candidate")
            ),
            "HG_POOL",
        )
    need(
        set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "HG_FINAL",
    )
    return dict(
        pages=pages,
        summary={k: describe(v) for k, v in pages.items()},
        months=len(months),
        decision="KEEP_REJECTED",
        model_forwards=0,
        optimizer_updates=0,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "HIDDEN_GROUPS_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "HIDDEN_GROUPS_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
