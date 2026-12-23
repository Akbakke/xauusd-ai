"""Separate head length from projected variation on the exact frozen TRAIN gaps."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import json
import sys
import numpy as np
from gx1.audit import native_m5_post_hit_spread_score_v1 as score

h, need, ref, read, diag = score.h, score.need, score.ref, score.read, score.diag
boot, blocks, pool, w, a = score.boot, score.blocks, score.pool, score.w, score.a
NAME = "M5_FIRST_PASSAGE_POST_HIT_SPREAD_VARIANCE_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(score.ROOT / "TERMINAL.json"),
    sha256="9c93cd1d070a12d85d11a3e43e0397298da45975350abad1731bec97e483bc40",
)
ARMS = ("recent", "spread")


def protocol():
    return dict(
        scope="Only the six frozen one-epoch checkpoints and six paired TRAIN score files. Exact known unequal +5 to +60 pairs, months of issue, 2022/23/24 separately and pooled.",
        hypothesis="A larger norm of the UP minus DOWN close weight at +60 accounts for most of the stratified excess logit variance within months.",
        method="Within each issue month remove the observed mean logit. Divide by the checkpoint contrast norm for the effective unit-axis projection. Split the change of the product norm squared times projected variance symmetrically. Weight by known rows, never mix monthly levels.",
        uncertainty=pool.protocol()["blocks"],
        draws=blocks.DRAWS,
        seed=blocks.SEED,
        block=blocks.BLOCK,
        gate="Recenter inside each resample. Require positive lower 2.5 percentile for excess variance and norm contribution minus projection contribution, in all years and pooled. Reverse dominance requires the opposite contrast in all four. Otherwise unresolved. Report every month. Missing support or score drift stops.",
        limits="Effective projection includes changes of direction, hidden states and rounding. This is a decomposition, not a causal intervention. Preserve rejection. No updates, forecast, selection, DEV, TEST or scaling.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    lane = score.scored.check.closed(policy, score.NAME, PARENT)
    prev = read(lane["plan"], score.PLAN)
    out = read(lane["result"], score.ROOT / "RESULT.json")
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
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"]
        and lane["result"]
        == goal["evidence"]["post_hit_spread_score"]["result"]
        == program["decade"]["spread_score_evidence"]
        and out["plan"] == lane["plan"]
        and out["source_unchanged"]
        and out["decision"]["status"] == "REJECT"
        and score.check_result(out, prev),
        "VARIANCE_SCOPE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=score.NAME
    )
    folds, inputs, evidence = pool.folds(policy)
    inputs["archive"] = prev["inputs"]["archive"]
    for key, entry in folds.items():
        score.matched(policy, key, entry, prev["metadata"]["runtime"], inputs, evidence)
    need(folds == prev["folds"] and inputs == prev["inputs"], "VARIANCE_LINEAGE")
    inputs = {k: v for k, v in inputs.items() if k.endswith(("_final", ".npz"))}
    for file in score.FILES:
        inputs[file] = out["outputs"][file]["arrays"]
        h.typed(inputs[file], score.ROOT / file)
    need(
        len(inputs) == len({v["path"] for v in inputs.values()}) == 12, "VARIANCE_FILES"
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        evidence=[q["host_observation"], *evidence],
        years=list(score.YEARS),
        folds=folds,
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        optimizer_updates=0,
        model_forwards=0,
        training_authorized=False,
        dev_scored=False,
        selection=False,
        TEST_authorized=False,
    )


def head(p, key, owner, guard):
    entry = p["folds"][key]
    old = read(entry["plan"]) if owner == "recent" else entry["spread"]
    arm = old["arms"]["recent"]
    tr = read(arm["plan"])["trajectory"]
    record = read(arm["result"])
    item = record["outputs"][score.pair.pcfit.source(int(key))[0].CHECKPOINT]
    binding = p["inputs"][key + "_" + owner + "_final"]
    need(item["arrays"] == binding == old["inputs"]["recent"], "VARIANCE_CHECKPOINT")
    data = a.load_named(binding, guard, tuple(item["array_headers"]))
    manifest = json.loads(data["manifest"].tobytes())
    need(
        w.digest(data) == record["final_sha256"] == old["weights"]["recent"]
        and manifest["cursor"] == arm["steps"]
        and manifest["contract"] == tr
        and manifest["recipe"] == tr["post_hit_recipe"]
        and set(manifest["owners"]) == {"sequence"},
        "VARIANCE_MANIFEST",
    )

    def contrast(k, width):
        v = data["sequence_model_readout__close_" + k]
        need(v.dtype == np.float32 and np.isfinite(v).all(), "VARIANCE_TENSOR")
        z = v.astype(float).reshape(288, 3, width)[score.scored.AT]
        return z[1] - z[2]

    return (
        contrast("weight", 128),
        contrast("base", 1).item(),
        contrast("bias", 1).item(),
    )


def split(gaps, squared, slot, weights):
    """Sums of squares, including the all-ones draw. Empty month in a draw has zero mass."""
    need(
        gaps.shape == (len(slot), 2)
        and len(slot) > 0
        and np.isfinite(gaps).all()
        and squared.shape == (2,)
        and (squared > 0).all()
        and np.isfinite(squared).all(),
        "VARIANCE_SUPPORT",
    )
    weeks = weights.shape[1]

    def total(x):
        return weights @ np.bincount(slot, weights=x, minlength=weeks)

    mass = total(None)
    sse = []
    for g in gaps.T:
        z = g - g.mean()
        u = total(z)
        sse.append(
            total(z * z) - np.divide(u * u, mass, out=np.zeros_like(u), where=mass > 0)
        )
    sums = np.column_stack(sse)
    proj = sums / squared
    norm_part = (squared[1] - squared[0]) * proj.mean(1)
    projection_part = (proj[:, 1] - proj[:, 0]) * squared.mean()
    need(
        np.allclose(
            norm_part + projection_part, sums[:, 1] - sums[:, 0], rtol=1e-10, atol=1e-10
        )
        and np.allclose(
            proj[0],
            len(slot) * np.var(gaps / np.sqrt(squared), axis=0),
            rtol=1e-10,
            atol=1e-10,
        ),
        "VARIANCE_PRODUCT",
    )
    return np.column_stack([mass, sums, proj, norm_part, projection_part])


def report(total):
    n = total[:, 0]
    need((n > 0).all(), "VARIANCE_MASS")
    control, spread, cproj, sproj, scale, signal = (total[:, 1:] / n[:, None]).T

    def interval(x):
        return dict(
            point=float(x[0]),
            lo=float(np.quantile(x[1:], 0.025)),
            hi=float(np.quantile(x[1:], 0.975)),
        )

    return dict(
        n=int(n[0]),
        control=float(control[0]),
        spread=float(spread[0]),
        control_projection=float(cproj[0]),
        spread_projection=float(sproj[0]),
        change=interval(spread - control),
        norm=interval(scale),
        projection=interval(signal),
        difference=interval(scale - signal),
    )


def verdict(pages):
    need(set(pages) == set(pool.WINDOWS), "VARIANCE_YEARS")
    if all(v["change"]["lo"] > 0 for v in pages.values()):
        if all(v["difference"]["lo"] > 0 for v in pages.values()):
            return "NORM_DOMINANT"
        if all(v["difference"]["hi"] < 0 for v in pages.values()):
            return "PROJECTION_DOMINANT"
    return "UNRESOLVED"


def measure(p, guard):
    prev = read(p["parent_result"])
    pages, heads, months = {}, {}, {}
    offset = 0
    rng = np.random.default_rng(blocks.SEED)
    joint = []
    for year, file in zip(score.YEARS, score.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        old = a.load_named(p["inputs"][entry["file"]], guard, score.pair.KEYS)
        new = a.load_named(p["inputs"][file], guard, score.KEYS)
        issue = old["issue"]
        need(
            all(np.array_equal(new[k], old[k]) for k in ("issue", "rows"))
            and score.pair.init.decade.year_axis(key, old["rows"], issue)
            == entry["axis"]
            and score.scored.tables(old, year) == read(entry["result"])["table"],
            "VARIANCE_AXIS",
        )
        (wc, pc, bc), (ws, ps, bs) = (head(p, key, k, guard) for k in ARMS)
        squared = np.array([wc @ wc, ws @ ws])
        need(
            pc == ps and np.all(old["recent_prior"] == pc) and (squared > 0).all(),
            "VARIANCE_BASE",
        )
        heads[key] = dict(
            prior=pc,
            bias=[bc, bs],
            norm=np.sqrt(squared).tolist(),
            cosine=float(wc @ ws / np.sqrt(squared.prod())),
        )
        week = (issue + 3 * score.pair.init.decade.DAY) // blocks.WEEK
        slot = week - week[0]
        wt = blocks.draws(int(slot[-1]) + 1, rng)
        weights = np.vstack([np.ones(wt.shape[1]), wt])
        annual = []
        for m, sl in w._issue_months(issue, year).items():
            y = old["side"][sl]
            known = y > 0
            gaps = np.column_stack([old["recent"][sl], new["spread"][sl]])[known]
            need(
                all(
                    score.scored.score.binary(g, y[known] == 1)
                    == prev["months"][m]["direction"][k]
                    for g, k in zip(gaps.T, ("recent", "history"), strict=True)
                ),
                "VARIANCE_MONTH",
            )
            item = split(gaps, squared, slot[sl][known], weights)
            months[m] = dict(
                n=int(item[0, 0]),
                control=float(item[0, 1] / item[0, 0]),
                spread=float(item[0, 2] / item[0, 0]),
            )
            annual.append(item)
        total = np.sum(annual, axis=0)
        pages[key] = report(total)
        need(
            pages[key]["n"]
            == prev["pages"][key]["all"]["report"]["direction"]["recent"]["n"],
            "VARIANCE_PAIRS",
        )
        joint.append(total)
        offset += pages[key]["n"]
    pages["pooled"] = report(np.sum(joint, axis=0))
    need(
        pages["pooled"]["n"] == offset == 203026
        and len(months) == 36
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()},
        "VARIANCE_COMPLETE",
    )
    return dict(
        pages=pages,
        heads=heads,
        months=months,
        decision=verdict(pages),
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "VARIANCE_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "VARIANCE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
