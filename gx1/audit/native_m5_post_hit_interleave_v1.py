"""Frozen TRAIN check for overlapping targets in chronological batches."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import torch
import numpy as np
from gx1.audit import native_m5_post_hit_hidden_groups_v1 as prior
from gx1.audit import native_m5_post_hit_ten_overlap_v1 as ov
from gx1.audit import native_m5_post_hit_ten_moments_v1 as mom

pool = prior.pool

h, diag, need, read, ref = pool.h, pool.diag, pool.need, pool.read, pool.ref
boot, a, blocks, scored = pool.boot, pool.a, pool.blocks, pool.scored
NAME = "M5_FIRST_PASSAGE_POST_HIT_INTERLEAVE_20261222_001"
PARENT_NAME = prior.NAME
PARENT = dict(
    path=str(prior.ROOT / "TERMINAL.json"),
    sha256="13a918ca460f91cc29d2f8f9e83f7d1fd5b2ccbdc9760650b0a78773d0aa928c",
)
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
SCOPE = "Prebound comparison of chronological and one deterministic year-stratified assignment at fixed TRAIN weights. All examples once per arm, same yearly batch sizes. No optimizer updates, new sequence passes, DEV, TEST, selection, trading or scaling."
grad = prior.grad
B = ov.a.B
SEED = blocks.SEED
ALPHA = ov.w.OPT["betas"][0]
LEADS = tuple(str(i * 5) for i in ov.LEADS)


def protocol():
    return dict(
        scope=SCOPE,
        hypothesis="Overlap within chronological batches amplifies the frozen +60 UP-minus-DOWN derivative, both in the INITIAL intercept and in the actual 128 close weights at later checkpoints.",
        schedule="One partition per year into 256 contiguous strata by floor(i*n/256). Permute each stratum independently from a single fresh PCG64([seed,year]) stream. Take column j across strata in order for batch j. Last column takes remaining rows. Rank only, no outcomes, fixed seed, no search. Causal histories stay with their issue.",
        seed=SEED,
        leads=list(LEADS),
        beta1=ALPHA,
        normalizer=B * ov.H,
        reference="Replay TEN_OVERLAP on mature 2015-24 INITIAL. Verify equal masked losses and total derivatives at all 288 leads. Use the same exact finite population expectation conditional on support within each arm.",
        representation="Use all three original 2022-24 TRAIN folds of CLOCK_GRAD 002, separate backbones fit only on earlier data. Compare the 128-dimensional weight derivative at +60 with the actual frozen probabilities. Include zeros for unknown, retain equality.",
        metric="Sum squared norms of batch derivative after subtracting the average valid row within each year and coordinate. Also filter these signed vectors with beta1=0.9 and zero initial value per year. Report adjacent cosine and raw energy. This is a noise diagnostic, no adaptive normalization, clipping or weight changes.",
        gate="All ten years must remove >=99 percent of valid +60 overlapping pairs and halve centered +60 power and beta1-filtered power in the bias. Require less +240 and +1440 power and no +5 or +10 overlaps. For each of 2022, 2023, 2024 require at least halving both +60 powers on the 128 actual weight coordinates. Fail on any loss or aggregate gradient drift. A pass only warrants mechanics verification.",
        limitation="Same reused TRAIN rows, distinct annual fits frozen. Deterministic comparison with full support, not a sampling claim or a test of predictive direction, AdamW, net edge or future regimes. Do not select a seed or tune to subsets.",
    )


def frozen(policy):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]["decade"]
    lane = scored.check.closed(policy, PARENT_NAME, PARENT)
    origin = read(lane["plan"], prior.PLAN)
    out = read(lane["result"], prior.ROOT / "RESULT.json")
    folds, inputs, evidence = prior.frozen(policy)
    need(
        origin["folds"] == folds
        and origin["inputs"] == inputs
        and origin["evidence"] == evidence
        and origin["protocol"] == prior.protocol()
        and out["plan"] == lane["plan"]
        and out["source_unchanged"]
        and lane["result"]
        == goal["evidence"]["post_hit_hidden_groups"]["result"]
        == program["hidden_groups_evidence"]
        and out["months"] == 18
        and out["decision"] == "KEEP_REJECTED"
        and not any(
            out[k] for k in ("dev_scored", "test_data_used", "optimizer_updates", "scaling_authorized")
        ),
        "INTERLEAVE_PARENT",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=PARENT_NAME)
    del inputs[prior.prior.CK]
    evidence.extend([origin["parent_plan"], origin["parent_result"], origin["parent_final"]])
    old = scored.check.closed(policy, ov.NAME, mom.PARENT)
    start = scored.check.closed(policy, ov.init.NAME, ov.INITIAL)
    src = read(start["plan"], ov.init.PLAN)
    prev = read(old["plan"], ov.PLAN)
    control = read(old["result"], ov.ROOT / "RESULT.json")
    need(
        old["result"]
        == program["ten_overlap_evidence"]
        == goal["evidence"]["post_hit_ten_overlap"]["result"]
        and control["plan"] == old["plan"]
        and control["source_unchanged"]
        and not control["training_order_changed"]
        and prev["protocol"] == ov.protocol()
        and prev["initial"] == start["result"] == program["initial_evidence"]
        and prev["label_result"] == src["label_result"] == program["label_evidence"]
        and src["protocol"] == ov.init.protocol()
        and ov.init.check_result(read(start["result"]), src)
        and prev["axes"] == src["axes"]
        and prev["schedule"] == src["schedule"]
        and prev["starts"] == src["starts"]
        and prev["inputs"] == {k: src["inputs"][k] for k in (ov.init.KEY, *map(str, ov.ten.YEARS))}
        and control["close_gradient_calls"] == len(ov.ten.visits(src["schedule"], True)) == ov.ten.TOTAL
        and not any(
            control[k] for k in ("test_data_used", "dev_scored", "optimizer_updates", "scaling_authorized")
        ),
        "INTERLEAVE_TEN",
    )
    diag.context.archive_verified(old["final_archive"], old["plan"], "FINAL", name=ov.NAME)
    inputs.update(prev["inputs"])
    evidence.extend([mom.PARENT, old["plan"], old["result"], old["final_archive"], *prev["evidence"]])
    need(len(inputs) == len({v["path"] for v in inputs.values()}) == 17, "INTERLEAVE_FILES")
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
        "INTERLEAVE_SCOPE",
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
        years=list(ov.ten.YEARS),
        axes=read(read(mom.PARENT)["plan"])["axes"],
        overlap_plan=read(mom.PARENT)["plan"],
        overlap_result=read(mom.PARENT)["result"],
        close_gradient_calls=ov.ten.TOTAL,
        head_gradient_calls=sum((v["axis"]["rows"] + B - 1) // B for v in results.values()),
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


def allocation(n, year):
    """Issue indices only. Preserve full batch widths and every annual tail."""
    need(type(n) is int and n >= B and year in ov.ten.YEARS, "INTERLEAVE_AXIS")
    q, r = divmod(n, B)
    edges = np.arange(B + 1, dtype=np.int64) * n // B
    rng = np.random.Generator(np.random.PCG64([SEED, year]))
    grid = np.full((q + int(r > 0), B), -1, np.int64)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        grid[: hi - lo, i] = rng.permutation(hi - lo) + lo
    order = grid[grid >= 0]
    need(
        np.array_equal(np.sort(order), np.arange(n))
        and (grid[:q] >= 0).all()
        and (np.diff(grid[:q], axis=1) > 0).all()
        and (np.diff(order[q * B :]) > 0).all(),
        "INTERLEAVE_VISIT",
    )
    return order


def energy(v):
    filtered = np.empty_like(v)
    carry = np.zeros(v.shape[1], dtype=np.float64)
    for i, z in enumerate(v):
        carry = ALPHA * carry + (1 - ALPHA) * z
        filtered[i] = carry
    scale = float(np.linalg.norm(v[:-1]) * np.linalg.norm(v[1:]))
    return dict(
        power=float(np.square(v).sum()),
        filtered=float(np.square(filtered).sum()),
        adjacent=float((v[:-1] * v[1:]).sum() / scale) if scale > 0 else None,
    )


def compare(raw, valid, order):
    # Same stratum-free annual mean in both arms. Missing labels remain exactly zero.
    need(
        raw.ndim == 2
        and raw.shape[0] == len(order) == len(valid)
        and valid.dtype == bool
        and valid.any()
        and np.isfinite(raw).all()
        and not raw[~valid].any(),
        "INTERLEAVE_SUPPORT",
    )
    mu = raw[valid].mean(axis=0)
    result = {}
    totals = []
    for name, idx in (("control", np.arange(len(order))), ("spread", order)):
        starts = np.arange(0, len(order), B)
        support = np.add.reduceat(valid[idx].astype(np.int64), starts)
        sums = np.add.reduceat(raw[idx], starts, axis=0)
        totals.append(sums.sum(0))
        centered = sums - support[:, None] * mu
        need(np.abs(centered.sum(0)).max() < 1e-7, "INTERLEAVE_CENTER")
        result[name] = dict(
            energy(centered),
            raw_power=float(np.square(sums).sum()),
            min_known=int(support.min()),
            max_known=int(support.max()),
        )
    need(np.allclose(*totals, rtol=0, atol=1e-9), "INTERLEAVE_SUMS")
    return result


def overlap(t, known, raw, lead, order):
    """Count positive-duration overlaps inside each sorted batch using actual UTC time."""
    control = ov.moments(t, known, raw, lead)
    trial = compare(raw[:, None], known, order)
    need(abs(trial["control"]["power"] - control["observed"]) < 1e-6, "INTERLEAVE_POWER")
    n = int(known.sum())
    var = float(raw[known].var())
    width = max(lead - 1, 1) * ov.init.task.TICK
    pairs = count = 0
    for sl in a.batches(len(order)):
        ix = order[sl]
        times = t[ix[known[ix]]]
        m = len(times)
        need((np.diff(times) > 0).all(), "INTERLEAVE_BATCH")
        pairs += m * (m - 1) // 2
        count += int((np.arange(m) - np.searchsorted(times, times - width, side="right")).sum())
    expected = var * (n - 2 * pairs / (n - 1))
    need(0 <= count <= pairs and expected > 0, "INTERLEAVE_EXPECTATION")
    trial["control"].update(
        pairs=control["pairs"],
        overlap_pairs=control["overlap_pairs"],
        expected=control["expected"],
        ratio=control["variance_ratio"],
    )
    trial["spread"].update(
        pairs=pairs, overlap_pairs=count, expected=expected, ratio=trial["spread"]["power"] / expected
    )
    return trial, control


def initial(data, axis, year, labels, base, refyear, logits):
    t, rows = data["issue_ns"], data["source_rows"]
    clock = torch.from_numpy(data["clock"])
    targets = tuple(torch.from_numpy(data[k]) for k in ov.init.warm.labels.FIELDS)
    side = targets[-1].long()
    need(
        ov.init.decade.year_axis(year, rows, t) == axis
        and torch.equal(a.clock(t), clock)
        and ov.init.task.target_digest(data, clock, targets) == labels["label_sha256"]
        and torch.equal(side >= 0, targets[2] & targets[2][:, :1])
        and torch.stack([(side == k).sum(0) for k in range(3)], 1).tolist() == labels["counts"],
        "INTERLEAVE_TARGET",
    )
    order = allocation(len(t), int(year))
    seq = [ov.derivatives(logits, side[order[sl]], clock[order[sl]]) for sl in a.batches(len(t))]
    loss_error = abs(sum(x[1] for x in seq) - base["loss_sums"][2])
    g = np.stack([x[0] for x in seq])
    rates = logits.double().softmax(-1).numpy()
    c = np.asarray(labels["counts"])
    total = (c.sum(1) * (rates[:, 1] - rates[:, 2]) - c[:, 1] + c[:, 2]) / (B * ov.H)
    err = float(np.max(abs(g.sum(0) - total)))
    need(
        len(seq) == base["batches"] == refyear["batches"] and loss_error < 1e-6 and err < 1e-12,
        "INTERLEAVE_COST",
    )
    report = {}
    for lead, k in zip(ov.LEADS, LEADS, strict=True):
        i = lead - 1
        y = data["close"][:, i]
        valid = y >= 0
        raw = np.where(valid, rates[i, 1] - rates[i, 2], 0.0) - (y == 1).astype(float) + (y == 2)
        manual = np.add.reduceat(raw[order], np.arange(0, len(t), B)) / (B * ov.H)
        trial, control = overlap(t, valid, raw, lead, order)
        need(
            np.allclose(manual, g[:, i], rtol=0, atol=1e-14) and control == refyear["leads"][k],
            "INTERLEAVE_REPLAY",
        )
        report[k] = trial
    return dict(
        rows=len(t),
        batches=len(seq),
        tail=len(t) % B,
        order_sha256=scored.check.decade.digest(order),
        loss_error=loss_error,
        total_error=err,
        derivative_error=max(x[2] for x in seq),
        leads=report,
    )


def hidden(d, cache, year):
    side = d["side"]
    p = cache["probs"]
    x = cache["hidden"].astype(np.float64)
    order = allocation(len(side), year)
    need(
        p.shape == (len(side), 3)
        and (p > 0).all()
        and np.isfinite(p).all()
        and np.max(abs(p.sum(1) - 1)) < 1e-12
        and x.shape == (len(side), 128)
        and np.allclose(np.log(p[:, 1]) - np.log(p[:, 2]), d["recent"], rtol=0, atol=1e-12)
        and np.isin(side, [-1, 0, 1, 2]).all()
        and d["issued"][side >= 0].all(),
        "INTERLEAVE_HEAD",
    )
    valid = side >= 0
    raw = np.where(valid, p[:, 1] - p[:, 2], 0.0) - (side == 1).astype(float) + (side == 2)
    weights = raw[:, None] * x
    scale = B * ov.H
    errors = []
    for sl in a.batches(len(order)):
        ids = order[sl]
        delta = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
        shift = torch.from_numpy(x[ids]) @ delta
        logits = torch.from_numpy(p[ids]).double().log() + torch.stack(
            (torch.zeros_like(shift), shift, -shift), 1
        )
        target = torch.as_tensor(side[ids], dtype=torch.long)
        loss = torch.nn.functional.cross_entropy(logits, target, ignore_index=-1, reduction="sum") / scale
        (g,) = torch.autograd.grad(loss, delta)
        errors.append(float(np.max(abs(g.numpy() - weights[ids].sum(0) / scale))))
    need(max(errors) < 1e-14, "INTERLEAVE_HIDDEN_DERIVATIVE")
    return dict(
        rows=len(side),
        known=int(valid.sum()),
        batches=len(errors),
        derivative_error=max(errors),
        order_sha256=scored.check.decade.digest(order),
        weights=compare(weights, valid, order),
        intercept=compare(raw[:, None], valid, order),
    )


def verdict(years, heads):
    stops = []

    def halves(x):
        return all(
            x["spread"][k] <= 0.5 * x["control"][k] and x["control"][k] > 0 for k in ("power", "filtered")
        )

    for year, v in years.items():
        z = v["leads"]
        if not halves(z["60"]):
            stops.append(year + "_power")
        if 100 * z["60"]["spread"]["overlap_pairs"] > z["60"]["control"]["overlap_pairs"]:
            stops.append(year + "_overlap")
        if any(z[k]["spread"]["power"] >= z[k]["control"]["power"] for k in ("240", "1440")):
            stops.append(year + "_long")
        need(
            all(z[k][s]["overlap_pairs"] == 0 for k in ("5", "10") for s in ("control", "spread")),
            "INTERLEAVE_SANITY",
        )
    for year, v in heads.items():
        if not halves(v["weights"]):
            stops.append(year + "_weights")
    return dict(status="FAIL" if stops else "MECHANICS_ONLY", stops=stops)


def measure(p, guard):
    torch.set_num_threads(1)
    a.reset()
    src = read(p["overlap_plan"])
    reference = read(p["overlap_result"])
    labels = read(src["label_result"])["years"]
    baseline = read(src["initial"])
    start = read(src["starts"])["starts"][ov.init.KEY]
    saved = a.load_named(p["inputs"][ov.init.KEY], guard, tuple(start["output"]["array_headers"]))
    counts = np.asarray([v["counts"] for v in labels.values()], np.int64).sum(0)
    logits = torch.from_numpy(saved["model_readout__close_base"])
    need(
        np.array_equal(counts, saved["counts"])
        and (counts > 0).all()
        and torch.equal(logits, torch.from_numpy(counts / counts.sum(1, keepdims=True)).log().float())
        and not any(saved["model_readout__close_" + k].any() for k in ("weight", "bias")),
        "INTERLEAVE_PRIOR",
    )
    years, heads = {}, {}
    for item in src["schedule"]:
        k = str(item["year"])
        data = a.load_named(p["inputs"][k], guard, ov.init.warm.KEYS)
        v = initial(data, p["axes"][k], k, labels[k], baseline["years"][k], reference["years"][k], logits)
        need(all(item[f] == v[f] for f in ("batches", "rows", "tail")), "INTERLEAVE_YEAR")
        years[k] = v
        del data
    for y, file in zip(grad.YEARS, grad.FILES, strict=True):
        k = str(y)
        entry = p["folds"][k]
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        cache = a.load_named(p["inputs"][file], guard, grad.KEYS)
        need(
            all(np.array_equal(d[m], cache[m]) for m in ("issue", "rows"))
            and scored.check.decade.digest(d["issue"]) == entry["axis"]["issue_ns_sha256"]
            and scored.check.decade.digest(d["rows"]) == entry["axis"]["source_rows_sha256"]
            and scored.tables(d, y) == read(entry["result"])["table"],
            "INTERLEAVE_EARLIER",
        )
        heads[k] = hidden(d, cache, y)
    need(
        sum(v["batches"] for v in years.values()) == p["close_gradient_calls"]
        and set(years) == set(labels)
        and sum(v["rows"] for v in years.values()) == ov.init.decade.ROWS
        and sum(v["batches"] for v in heads.values()) == p["head_gradient_calls"]
        and set(heads) == set(p["folds"])
        and not torch.cuda.is_initialized()
        and h.current_live_boot() == p["expected_boot"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"],
        "INTERLEAVE_COMPLETE",
    )
    return dict(
        years=years,
        heads=heads,
        decision=verdict(years, heads),
        model_forwards=0,
        close_gradient_calls=p["close_gradient_calls"],
        head_gradient_calls=p["head_gradient_calls"],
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
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "INTERLEAVE_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "INTERLEAVE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
