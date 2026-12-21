"""Actual annual changes and AdamW slots of the frozen close head. No optimizer step."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import json
import sys
import numpy as np
from gx1.audit import native_m5_post_hit_ten_overlap_v1 as prev

h, diag, boot, need, read, ref = (
    prev.h,
    prev.diag,
    prev.boot,
    prev.need,
    prev.read,
    prev.ref,
)
s, init, ten, w, H = prev.s, prev.init, prev.ten, prev.w, prev.H
NAME = "M5_FIRST_PASSAGE_POST_HIT_TEN_MOMENTS_20261221_001"
PARENT_NAME = prev.NAME
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="31771338bc3a7ca721e04f065dc4a6dd961953afdbf3d9f0805967cb6226094c",
)
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
ROOT = h.EVIDENCE / NAME
FIELDS = ("close_bias", "close_weight")
AT = 11


def protocol():
    return dict(
        scope="TRAIN 2015-24. Ten retained year-end sequence states. Verify original state digests, identities, owners, annual steps and start, including the audited TRESUME boundary. No model calls or updates.",
        question="Does the energy difference between the final 276 and first 12 leads persist in actual AdamW second moments and annual UP minus DOWN displacements?",
        energy="For each year recover exponentially weighted mean squares of clipped gradients from adjacent second moments. Report sum of the UP and DOWN marginal mean squares, not the unavailable second moment of their difference. Average per lead and coordinate, equal weight per year.",
        movement="Also measure squared UP minus DOWN first-moment contrast, adaptive AdamW direction implied at the stored step (before decoupled decay and float32 rounding) and observed annual net parameter displacement. Separate bias and 128 hidden weights. Show fixed +60 prior, learned bias and weight norm.",
        limitation="Ten endpoint samples. Annual displacement includes cancellation. Marginal energies do not supply cross moments or the effect through hidden inputs. No causality or generalization inference. No DEV, TEST, selection or scale.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = s.check.closed(policy, PARENT_NAME, PARENT)
    resumed = s.check.closed(policy, s.audit.PARENT_NAME, s.audit.PARENT)
    complete = read(resumed["result"])
    stopped = read(ten.boot.TEN_STOP)
    source = read(parent["plan"], prev.PLAN)
    tr = complete["trajectory"]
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
        and not program["regime_robustness"]["scale_authority"],
        "MOMENTS_SOURCES",
    )
    need(
        parent["result"] == program["decade"]["ten_overlap_evidence"]
        and complete["resumed_from"] == ten.boot.TEN_STOP
        and tr == read(stopped["plan"])["trajectory"]
        and tr["post_hit_recipe"] == ten.recipe(True)
        and tr["post_hit_recipe"]["parameters"] == w.OPT
        and tr["visits"] == ten.visits(source["schedule"], True)
        and complete["cursor"] == ten.TOTAL
        and complete["annual_sha256"]["2024"]
        == complete["final_sha256"]
        == s.audit.FINAL
        and complete["annual_sha256"]["2023"] == ten.LAST_STATE
        and not complete["dev_scored"]
        and source["protocol"] == prev.protocol(),
        "MOMENTS_BIND",
    )
    diag.context.archive_verified(
        parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME
    )
    files = {init.KEY: source["inputs"][init.KEY]}
    checkpoints = {}
    cursor = 0
    for row in source["schedule"]:
        yr = row["year"]
        k = str(yr)
        cursor += row["batches"]
        filename = init.epoch.checkpoint(yr)
        if yr == 2024:
            item = complete["outputs"][filename]["arrays"]
            folder = s.audit.PARENT_NAME
        else:
            early = stopped["checkpoints"][k]
            need(
                early["state_sha256"] == complete["annual_sha256"][k]
                and early["cursor"] == cursor,
                "MOMENTS_EARLY",
            )
            item = early["arrays"]
            folder = ten.boot.TEN_STAGES[2]
        h.typed(item, h.EVIDENCE / folder / filename)
        files[k] = item
        checkpoints[k] = dict(cursor=cursor, sha256=complete["annual_sha256"][k])
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[
            s.audit.PARENT,
            resumed["plan"],
            resumed["result"],
            ten.boot.TEN_STOP,
            ten.boot.TEN_STOP_FINAL,
            stopped["plan"],
            source["starts"],
        ],
        training=resumed["result"],
        starts=source["starts"],
        checkpoints=checkpoints,
        years=list(ten.YEARS),
        inputs=files,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        dev_scored=False,
        selection=False,
        training_authorized=False,
        TEST_authorized=False,
    )


def annual_energy(previous, current, steps, beta):
    need(
        0 < beta < 1
        and steps > 0
        and current.shape == previous.shape
        and np.isfinite(current).all()
        and (current >= 0).all()
        and (previous >= 0).all(),
        "MOMENTS_SLOT",
    )
    factor = beta**steps
    change = current - factor * previous
    need((change >= -5e-5 * current).all(), "MOMENTS_DECAY")
    return np.maximum(change, 0.0) / (1 - factor)


def normalized(first, second, cursor, opts):
    b1, b2 = opts["betas"]
    return (
        -opts["lr"]
        * (first / (1 - b1**cursor))
        / (np.sqrt(second / (1 - b2**cursor)) + opts["eps"])
    )


def contrast(x):
    return x[:, 1] - x[:, 2]


def powers(x):
    """x has one nonnegative entry per lead and hidden coordinate."""
    need(
        x.ndim == 2 and len(x) == H and np.isfinite(x).all() and (x >= 0).all(),
        "MOMENTS_POWER",
    )
    early, late = float(x[:12].mean()), float(x[12:].mean())
    return dict(
        first_hour=early,
        later=late,
        at_60=float(x[AT].mean()),
        ratio=late / early if early > 0 else None,
    )


def measure_field(data, owners, kind, before, var, step, last, opts):
    need(owners.count("readout." + kind) == 1, "MOMENTS_OWNER")
    i = owners.index("readout." + kind)
    slot = "sequence_adam_" + str(i) + "_"
    need(data[slot + "step"].item() == step > last, "MOMENTS_CURSOR")

    def view(key):
        z = data[key]
        need(
            z.shape == before.shape and z.dtype == np.float32 and np.isfinite(z).all(),
            "MOMENTS_SHAPE",
        )
        return z.astype(np.float64).reshape(H, 3, -1)

    value = view("sequence_model_readout__" + kind)
    first = view(slot + "exp_avg")
    second = view(slot + "exp_avg_sq")
    energy = annual_energy(var.reshape(H, 3, -1), second, step - last, opts["betas"][1])
    jump = contrast(value - before.reshape(H, 3, -1))
    delta = contrast(normalized(first, second, step, opts))
    report = dict(
        gradient_marginals=powers(energy[:, 1] + energy[:, 2]),
        first_moment=powers(contrast(first) ** 2),
        normalized_step=powers(delta**2),
        annual_change=powers(jump**2),
        cumulative=powers(contrast(value) ** 2),
    )
    hour = contrast(value)[AT]
    report["hour"] = dict(
        norm=float(np.linalg.norm(hour)),
        change_norm=float(np.linalg.norm(jump[AT])),
        implied_step_norm=float(np.linalg.norm(delta[AT])),
    )
    if kind == "close_bias":
        report["hour"].update(
            gap=float(hour.item()),
            change=float(jump[AT].item()),
            implied_step=float(delta[AT].item()),
        )
    return value.reshape(before.shape), second.reshape(before.shape), report


def checkpoint(p, k, guard, trajectory):
    item = p["inputs"][k]
    path = h.typed(item)
    guard["active_inputs"] = [item["path"]]
    need(ref(path) == item, "MOMENTS_FILE")
    with np.load(path, allow_pickle=False) as z:
        need(len(z.files) == len(set(z.files)), "MOMENTS_KEYS")
        data = {name: z[name] for name in z.files}
    need(
        ref(path) == item and w.digest(data) == p["checkpoints"][k]["sha256"],
        "MOMENTS_DIGEST",
    )
    guard["active_inputs"] = []
    m = json.loads(data["manifest"].tobytes())
    need(
        m["contract"] == trajectory
        and m["cursor"] == p["checkpoints"][k]["cursor"]
        and m["recipe"] == ten.recipe(True)
        and set(m["owners"]) == {"sequence"},
        "MOMENTS_MANIFEST",
    )
    return data, m["owners"]["sequence"]


def measure(p, guard):
    training = read(p["training"])
    tr = training["trajectory"]
    record = read(p["starts"])["starts"][init.KEY]
    initial = prev.a.load_named(
        p["inputs"][init.KEY], guard, tuple(record["output"]["array_headers"])
    )
    values = {k: initial["model_readout__" + k].astype(np.float64) for k in FIELDS}
    prior = initial["model_readout__close_base"]
    base = float(prior[AT, 1]) - float(prior[AT, 2])
    need(
        all(not z.any() for z in values.values())
        and prior.shape == (H, 3)
        and values["close_weight"].shape == (H * 3, 128)
        and values["close_bias"].shape == (H * 3,),
        "MOMENTS_START",
    )
    var = {k: np.zeros_like(v) for k, v in values.items()}
    del initial
    years, owners, last = {}, None, 0
    for yr in p["years"]:
        k = str(yr)
        item = p["checkpoints"][k]
        data, names = checkpoint(p, k, guard, tr)
        if owners is None:
            owners = names
        need(
            owners == names
            and len(owners) == len(set(owners))
            and np.array_equal(data["sequence_model_readout__close_base"], prior),
            "MOMENTS_SAME",
        )
        step = item["cursor"]
        row = years[k] = dict(cursor=step)
        for kind in FIELDS:
            values[kind], var[kind], row[kind] = measure_field(
                data, owners, kind, values[kind], var[kind], step, last, w.OPT
            )
        row["constant_gap"] = base + row["close_bias"]["hour"]["gap"]
        last = step
        del data
    summary = {}
    for kind in FIELDS:
        report = summary[kind] = {}
        for metric in (
            "gradient_marginals",
            "first_moment",
            "normalized_step",
            "annual_change",
            "cumulative",
        ):
            early, late = np.array(
                [
                    [v[kind][metric][z] for z in ("first_hour", "later")]
                    for v in years.values()
                ]
            ).mean(0)
            report[metric] = dict(
                first_hour=float(early),
                later=float(late),
                ratio=float(late / early) if early > 0 else None,
            )
    need(
        last == ten.TOTAL
        and len(years) == 10
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()}
        and h.current_live_boot() == p["expected_boot"],
        "MOMENTS_COMPLETE",
    )
    return dict(
        years=years,
        summary=summary,
        prior_gap=base,
        optimizer_updates=0,
        model_forwards=0,
        dev_scored=False,
        test_data_used=False,
        training_authorized=False,
        selection=False,
        economic_edge_proven=False,
        scaling_authorized=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "TEN_MOMENTS_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "TEN_MOMENTS_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
