"""Exact overlap accounting at the ten-year close-head INITIAL. TRAIN only."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_ten_blocks_v1 as prev

h, diag, boot, need, read, ref = prev.h, prev.diag, prev.boot, prev.need, prev.read, prev.ref
s = prev.scored
init, ten, a, w = s.init, s.ten, s.a, s.w
NAME = "M5_FIRST_PASSAGE_POST_HIT_TEN_OVERLAP_20261221_001"
PARENT_NAME = prev.NAME
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="e86c9ed833afedad425c43b654f27e10267921a562add6db8597329efbd9ec1f",
)
INITIAL = dict(
    path=str(init.ROOT / "TERMINAL.json"),
    sha256="de961cd1bcc3ca15193c3f3b832123567a15f44b0a636ff02b9d90cfdd206d86",
)
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
ROOT = h.EVIDENCE / NAME
H = init.task.H
LEADS = (1, 2, 12, 48, 288)


def protocol():
    return dict(
        hypothesis="In chronological updates the +60 close-bias gradient may vary more than under random assignment within a year, with most excess from pairs whose price-change intervals overlap.",
        comparison="Frozen 2015-24 INITIAL only. Use all ten label partitions and the stored close prior. Same yearly tails and masks. Differentiate every loss with respect to an equal and opposite UP/DOWN logit movement at every lead and check against the closed form.",
        attribution="Center within valid labels of each year and lead. Compare total squared batch sums against exact permutation expectation with fixed support per batch. Split the excess covariance by positive-duration overlap of [t+5,t+lead] for lead>=10 and [t,t+5] for lead=5. Endpoint contact alone is disjoint.",
        leads=list(LEADS),
        unit="M5",
        controls="No overlap is possible at +5 and +10. Also report +240 and +1440. Report all years and sums before interpretation.",
        limitation="Exact finite-population description of the INITIAL directional bias parameter. No new ordering, forward, update or proof of learned weight motion, threshold behavior, generalization or improvement. Never reuse the closed 48 pairs.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    program = node["paired_path_goal"]["direction_program"]
    parent = s.check.closed(policy, PARENT_NAME, PARENT)
    start = s.check.closed(policy, init.NAME, INITIAL)
    source = read(start["plan"], init.PLAN)
    baseline = read(start["result"], init.ROOT / "RESULT.json")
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
        "OVERLAP_SOURCES",
    )
    need(
        parent["result"] == program["decade"]["ten_blocks_evidence"]
        and start["result"] == program["decade"]["initial_evidence"]
        and source["label_result"] == program["decade"]["label_evidence"]
        and baseline["plan"] == start["plan"]
        and init.check_result(baseline, source)
        and source["protocol"] == init.protocol()
        and len(ten.visits(source["schedule"], True)) == ten.TOTAL
        and read(source["starts"])["starts"][init.KEY]["initial_sha256"] == source["initial_sha256"],
        "OVERLAP_INITIAL",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    files = {k: source["inputs"][k] for k in (init.KEY, *map(str, ten.YEARS))}
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[INITIAL, start["plan"], start["result"], source["starts"], source["label_result"]],
        initial=start["result"],
        starts=source["starts"],
        label_result=source["label_result"],
        years=list(ten.YEARS),
        axes=source["axes"],
        schedule=source["schedule"],
        inputs=files,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        close_gradient_calls=ten.TOTAL,
        optimizer_updates=0,
        dev_scored=False,
        selection=False,
        training_authorized=False,
        TEST_authorized=False,
    )


def derivatives(logits, side, clock):
    """Each independent contrast increases the UP and decreases the DOWN bias by one unit."""
    n = len(side)
    need(0 < n <= a.B and logits.shape == (H, 3), "OVERLAP_SHAPE")
    delta = torch.zeros(H, dtype=torch.float64, requires_grad=True)
    change = torch.stack((torch.zeros_like(delta), delta, -delta), dim=1)
    value = init.task.path.close_nll(
        (logits.double() + change).expand(n, -1, -1), side, clock, nominal_batch_rows=a.B
    )
    (grad,) = torch.autograd.grad(value, delta)
    prior = logits.double().softmax(-1)
    gap = prior[:, 1] - prior[:, 2]
    valid = side >= 0
    label = (side == 1).long() - (side == 2).long()
    predicted = (valid.sum(0) * gap - label.sum(0)) / (H * a.B)
    err = float((predicted - grad).abs().max())
    need(err < 1e-14, "OVERLAP_GRADIENT")
    return grad.numpy(), float(value.detach()) * a.B, err


def moments(t, known, raw, lead, batch=a.B):
    """The comparison randomizes valid labels only in expectation. No realized permutation."""
    need(
        lead in LEADS
        and raw.shape == t.shape == known.shape
        and known.dtype == bool
        and np.isfinite(raw).all()
        and (raw[~known] == 0).all()
        and (np.diff(t) >= init.task.TICK).all()
        and batch > 0,
        "OVERLAP_INPUT",
    )
    ids = np.flatnonzero(known)
    n = len(ids)
    need(n > 1, "OVERLAP_SUPPORT")
    clock = t[ids]
    group = ids // batch
    x = raw[ids] - raw[ids].mean()
    variance = float(x @ x / n)
    size = np.bincount(group, minlength=(len(t) + batch - 1) // batch).astype(np.int64)
    sums = np.bincount(group, weights=x, minlength=len(size))
    power = float(sums @ sums)
    pairs = int((size @ (size - 1)) // 2)
    expectation = variance * float(size @ (n - size)) / (n - 1)
    # For each valid issue intersect the earlier part of its batch with its open time interval.
    width = max(1, lead - 1) * init.task.TICK
    start = np.maximum(np.searchsorted(clock, clock - width, side="right"), np.cumsum(size)[group] - size[group])
    count = int((np.arange(n) - start).sum())
    prefix = np.r_[0.0, np.cumsum(x)]
    cross = float(x @ (prefix[:-1] - prefix[start]))
    overlap = 2 * (cross + count * variance / (n - 1))
    disjoint = power - expectation - overlap
    need(
        0 <= count <= pairs
        and (lead > 2 or (count == 0 and overlap == 0))
        and abs((n * variance - 2 * pairs * variance / (n - 1)) - expectation) < 1e-8,
        "OVERLAP_COMPONENTS",
    )
    full = np.bincount(np.arange(len(t)) // batch, weights=raw)
    lag = float(full[1:] @ full[:-1])
    scale = float(np.linalg.norm(full[1:]) * np.linalg.norm(full[:-1]))
    return dict(
        known=n,
        pairs=pairs,
        overlap_pairs=count,
        observed=power,
        expected=expectation,
        overlap_excess=overlap,
        other_excess=disjoint,
        variance_ratio=power / expectation if expectation > 0 else None,
        consecutive_cosine=lag / scale if scale > 0 else None,
    )


def totals(rows):
    z = {
        k: sum(x[k] for x in rows)
        for k in ("known", "pairs", "overlap_pairs", "observed", "expected", "overlap_excess", "other_excess")
    }
    need(
        z["expected"] > 0 and abs(z["observed"] - z["expected"] - z["overlap_excess"] - z["other_excess"]) < 1e-5,
        "OVERLAP_TOTAL",
    )
    return dict(
        z,
        variance_ratio=z["observed"] / z["expected"],
        overlap_share=z["overlap_excess"] / (z["observed"] - z["expected"])
        if z["observed"] > z["expected"]
        else None,
    )


def year(data, meta, year, labels, original, logits):
    t, rows = data["issue_ns"], data["source_rows"]
    targets = tuple(torch.from_numpy(data[k]) for k in init.warm.labels.FIELDS)
    clock = torch.from_numpy(data["clock"])
    need(
        init.decade.year_axis(year, rows, t) == meta
        and torch.equal(a.clock(t), clock)
        and init.task.target_digest(data, clock, targets) == labels["label_sha256"]
        and torch.equal(targets[-1] >= 0, targets[2] & targets[2][:, :1]),
        "OVERLAP_LABEL",
    )
    side = targets[-1].long()
    counts = torch.stack([(side == k).sum(0) for k in range(3)], 1)
    need(counts.tolist() == labels["counts"], "OVERLAP_COUNTS")
    sequence = [derivatives(logits, side[sl], clock[sl]) for sl in a.batches(len(rows))]
    gradients = np.stack([v[0] for v in sequence])
    error = abs(sum(v[1] for v in sequence) - original["loss_sums"][2])
    need(len(gradients) == original["batches"] and error < 1e-6, "OVERLAP_COST")
    rates = logits.double().softmax(-1).numpy()
    leads = {}
    for lead in LEADS:
        i = lead - 1
        y = data["close"][:, i]
        valid = y >= 0
        raw = np.where(valid, rates[i, 1] - rates[i, 2], 0.0) - (y == 1).astype(float) + (y == 2)
        manual = np.add.reduceat(raw, np.arange(0, len(rows), a.B)) / (H * a.B)
        need(np.allclose(manual, gradients[:, i], rtol=0, atol=1e-14), "OVERLAP_BATCH")
        leads[str(5 * lead)] = moments(t, valid, raw, lead)
    return dict(
        rows=len(rows),
        batches=len(sequence),
        loss_error=error,
        max_gradient_error=max(v[2] for v in sequence),
        first_hour_power=float(np.square(gradients[:, :12]).sum()),
        other_power=float(np.square(gradients[:, 12:]).sum()),
        leads=leads,
    )


def measure(p, guard):
    a.reset()
    labels = read(p["label_result"])["years"]
    initial = read(p["initial"])
    start = read(p["starts"])["starts"][init.KEY]
    saved = a.load_named(p["inputs"][init.KEY], guard, tuple(start["output"]["array_headers"]))
    counts = np.asarray([x["counts"] for x in labels.values()], np.int64).sum(0)
    logits = torch.from_numpy(saved["model_readout__close_base"])
    need(
        np.array_equal(counts, saved["counts"])
        and (counts > 0).all()
        and torch.equal(logits, torch.from_numpy(counts / counts.sum(1, keepdims=True)).log().float())
        and not any(saved["model_readout__close_" + key].any() for key in ("weight", "bias")),
        "OVERLAP_PRIOR",
    )
    years = {}
    for item in p["schedule"]:
        k = str(item["year"])
        data = a.load_named(p["inputs"][k], guard, init.warm.KEYS)
        result = year(data, p["axes"][k], k, labels[k], initial["years"][k], logits)
        need(result["batches"] == item["batches"] and result["rows"] == item["rows"], "OVERLAP_VISIT")
        years[k] = result
        del data
    summary = {str(5 * z): totals([v["leads"][str(5 * z)] for v in years.values()]) for z in LEADS}
    need(
        sum(v["batches"] for v in years.values()) == ten.TOTAL
        and set(years) == set(labels)
        and sum(v["rows"] for v in years.values()) == init.decade.ROWS
        and summary["60"]["known"] == int(counts[11].sum())
        and not torch.cuda.is_initialized()
        and set(guard["physical_payload_opens"]) == {x["path"] for x in p["inputs"].values()}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "OVERLAP_COMPLETE",
    )
    return dict(
        years=years,
        summary=summary,
        close_gradient_calls=ten.TOTAL,
        training_order_changed=False,
        model_forwards=0,
        dev_scored=False,
        test_data_used=False,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        scaling_authorized=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "TEN_OVERLAP_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "TEN_OVERLAP_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
