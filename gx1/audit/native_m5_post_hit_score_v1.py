"""Predeclared evaluation of the sole post-hit epoch. No model selection."""

import numpy as np
import torch
from gx1.audit import native_m5_first_passage_training_run_v1 as runner
from gx1.audit import native_m5_passage_recent_v1 as recent
from gx1.contracts import market_state_native_m5_targets_v1 as native

ep, post, w = runner.epoch, runner.post, runner.work
a, h, need, ref, read = runner.a, runner.h, runner.need, runner.ref, runner.read
task, path = post.task, post.path
NAME = "M5_FIRST_PASSAGE_POST_HIT_SCORE_20261220_002"
ROOT = h.EVIDENCE / NAME
PLAN = runner.side(NAME, "PLAN")
RUNTIME = runner.side(NAME, "RUNTIME")
QUALIFICATION = runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = "M5_FIRST_PASSAGE_POST_HIT_SCORE_20261220_001"
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="51d04e84eeb6c6e28d811404cdb44d01e96637e468b1fc62c3f65a7a72bbee9a",
)
TRAIN_NAME = runner.ROLES[ep.ROLE]
TRAIN_PARENT = dict(
    path=str(h.EVIDENCE / TRAIN_NAME / "TERMINAL.json"),
    sha256="1bdf1ebf277319f70db9649a65b067e25e73f6f08679fd252895749408385c27",
)
FINAL = "51c90cd4776c8e4f913fb8f5625d97b70289c6a311f7dd533e1fdb3ce1bb3793"
HOUR = 12
YEARS = (*a.TRAIN, *a.DEV)
VERSIONS = ("prior", "compact", "sequence")
FIRST = (*VERSIONS, "control_compact", "control_sequence")


def checked_reference(p):
    tr = p["trajectory"]
    start = read(p["data_result"])["years"]["2025"]["axis"]["first_issue_ns"]
    need(
        p.get("first_later_issue_ns") == start
        and all(x["last_target_maturity_ns"] < start for x in p["axes"].values()),
        "SCORE_CUTOFF",
    )
    values, _, _ = task.year_reference(p, read(tr["initial_result"])["labels"])
    need(
        w.digest({k: v.numpy() for k, v in values.items()}) == tr["reference_sha256"],
        "SCORE_REFERENCE",
    )
    return values


def plan():
    p = read(ref(h.POLICY))
    previous = p[PARENT_NAME.lower()]
    abort = read(PARENT)
    need(
        previous["terminal"] == PARENT
        and abort["status"] == "ABORTED"
        and previous["plan"] == abort["plan"]
        and abort["failure"] == "'first_later_issue_ns'"
        and previous["remaining_invocations"] == abort["remaining_invocations"] == 0
        and not previous["execution_authorized"]
        and "result" not in abort,
        "SCORE_FAILED_PARENT",
    )
    a.diag.context.archive_verified(
        previous["final_archive"], previous["plan"], "FINAL", name=PARENT_NAME
    )
    lane = p[TRAIN_NAME.lower()]
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    recent.require_dev(goal)
    qr = ref(QUALIFICATION)
    q = read(qr)
    head = q["source_commit"]
    h.head_clear(head)
    need(
        q["name"] == NAME
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(b)) == b for b in q["sources"]),
        "SCORE_SOURCE",
    )
    live = read(ref(RUNTIME))
    runner.cuda.core.future_cuda_require_runtime(live)
    term = read(TRAIN_PARENT)
    fit = read(term["plan"])
    out = read(term["result"])
    tr = fit["trajectory"]
    need(
        TRAIN_PARENT
        == lane["terminal"]
        == goal["evidence"]["post_hit_pepoch"]["terminal"]
        and term["status"] == "COMPLETE"
        and term["exit_code"]
        == term["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and not lane["execution_authorized"]
        and term["result"] == lane["result"]
        and term["result"]["sha256"]
        == "ce0e986378a038d7e6e1c2ad188a18bffe720fa3d7c272c48e6cbc215108aed9"
        and term["plan"] == lane["plan"] == out["plan"]
        and term["plan"]["sha256"]
        == "264045172d6aa93177c0c14e969789e4170d30185b5d1ec75aacef3e847aa2f3"
        and out["trajectory"] == tr
        and out["cursor"] == ep.STEPS == 1109
        and out["full_epoch"]
        and out["optimizer_updates"] == 4436
        and out["final_sha256"] == out["checkpoint_sha256"] == FINAL
        and out["test_data_used"] is out["dev_scored"] is False
        and tr["evaluation"] == ep.evaluation()
        and tr["post_hit_recipe"] == ep.recipe(),
        "SCORE_PARENT",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=TRAIN_NAME
    )
    init = read(tr["initial_plan"])
    dev = read(tr["dev_plan"])
    state = out["outputs"][w.CHECKPOINT]["arrays"]
    need(
        h.typed(state, h.EVIDENCE / TRAIN_NAME / w.CHECKPOINT).is_file()
        and live["source_commit"] == head
        and all(
            live[k] == fit["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and init["inputs"] == fit["inputs"] == tr["inputs"]
        and init["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS
        and fit["snapshot"] == init["snapshot"] == dev["snapshot"]
        and fit["data_result"] == init["data_result"] == dev["data_result"]
        and dev["inputs"]["raw_tape"] == fit["inputs"]["raw_tape"]
        and list(a.DEV) == dev["years"] == [2025, 2026],
        "SCORE_DATA",
    )
    inputs = {
        **fit["inputs"],
        w.CHECKPOINT: state,
        **{str(y): dev["inputs"][str(y)] for y in a.DEV},
    }
    keys = (
        "data_terminal",
        "data_result",
        "data_final",
        "statistics",
        "initial_record",
        "epoch1_record",
        "snapshot",
        "timeframes",
        "horizons",
        "raw",
        "execution",
        "basis",
        "factory",
        "scale_result",
        "sequence_result",
        "origins",
        "axes",
        "first_later_issue_ns",
        "function",
    )
    evidence = [
        PARENT,
        previous["plan"],
        previous["final_archive"],
        ref(RUNTIME),
        tr["initial_plan"],
        tr["initial_result"],
        tr["dev_plan"],
        tr["dev_result"],
        fit["sequence_result"],
        fit["scale_result"],
        fit["snapshot"],
        *fit["origins"].values(),
        fit["raw"]["raw_plan"],
        fit["raw"]["raw_result"],
    ]
    need(
        all(ref(h.typed(v)) == v for v in evidence) and len(inputs) == 15,
        "SCORE_EVIDENCE",
    )
    candidate = dict(
        **{k: init[k] for k in keys},
        name=NAME,
        source_commit=head,
        qualification=qr,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        evidence=evidence,
        parent_plan=term["plan"],
        parent_terminal=TRAIN_PARENT,
        parent_result=term["result"],
        parent_final=lane["final_archive"],
        inputs=inputs,
        trajectory=tr,
        years=list(YEARS),
        output_root=str(ROOT),
        output_names=[],
        maximum_invocations=1,
        maximum_native_forwards=2 * (1109 + 413),
        optimizer_updates=0,
        training_authorized=False,
        TEST_authorized=False,
        selection=False,
        dev_scored=True,
        score=ep.evaluation(),
        activity_contract=native.dynamic_transition_contract()["contract_sha256"],
    )
    original = read(previous["plan"])
    need(
        all(
            candidate[k] == original[k]
            for k in (
                "inputs",
                "trajectory",
                "score",
                "execution",
                "parent_terminal",
                "activity_contract",
                "years",
                "basis",
                "maximum_native_forwards",
            )
        ),
        "SCORE_MATCH",
    )
    checked_reference(candidate)
    return candidate


def truth(p, guard, year, tape):
    if year in a.TRAIN:
        pack, z, clock = w.partition(p, guard, year, keep_price_targets=True)
    else:
        pack = a.bind_pack(p, guard, year)
        clock = a.clock(pack["issue_ns"])
        z = a.first.competing_passage(tape, pack, a.base.year_bounds(year)[2], delay=1)
        z.update(issue_ns=pack["issue_ns"], source_rows=pack["source_rows"])
        prior = read(p["trajectory"]["dev_result"])["years"][str(year)]
        need(a.ledger_report(z) == prior["coverage"], "SCORE_LATER_LEDGER")
        w._check_first_support(z, pack["current_sign"] - 1, prior["old_A"]["by_lead"])
    n = len(clock)
    seen = torch.empty_like(clock)
    crossed = torch.empty((n, path.H - 1), dtype=torch.int8)
    close = torch.empty_like(clock, dtype=torch.int8)
    states = np.empty(n, dtype=np.int8)
    for left in range(0, n, 2048):
        s = slice(left, left + 2048)
        values, _, _, states[s] = task.labels(tape, pack, z, clock, s)
        seen[s], crossed[s], close[s] = values[2:]
    del pack["target_bps"]
    y = (*a.tensors(z), seen, crossed, close)
    if year in a.TRAIN:
        origin = read(p["trajectory"]["initial_result"])["labels"][str(year)]
        need(
            task.target_digest(pack, clock, y) == origin["label_sha256"],
            "SCORE_TRAIN_LABELS",
        )
    return pack, y, clock, states


def issue_values(outputs, clock):
    # Only probabilities from the issue clock, with no future side conditioning.
    result = {}
    for k, output in outputs.items():
        trial = k in VERSIONS
        logits = (output.first if trial else output).cpu()
        first = path.risk.cumulative(logits, clock)[:, HOUR - 1].numpy()
        result[k + "_first"] = first
        result[k + "_constant"] = w.side_metrics.constant_gap(
            w.side_metrics.readout_gap(logits, None), clock, HOUR - 1
        )
        if trial:
            states = path.ordered.distribution(logits, output.opposite.cpu(), clock)[
                :, HOUR - 1
            ].numpy()
            need(
                np.allclose(states.sum(1), 1, rtol=0, atol=1e-12)
                and np.allclose(
                    states[:, 1:3] + states[:, 4:6], first[:, 1:3], rtol=0, atol=1e-12
                ),
                "SCORE_ORDER_MASS",
            )
            result[k + "_turn"] = states[:, 4:6].copy()
            close = output.close[:, :HOUR].cpu().double()
            result[k + "_gap"] = (close[:, :, 1] - close[:, :, 2]).numpy()
            result[k + "_close"] = close.softmax(-1).numpy()
    return result


def forward_year(models, provider, pack, y, clock):
    need(
        not torch.is_grad_enabled() and all(not m.training for m in models.values()),
        "SCORE_FROZEN",
    )
    rows = pack["source_rows"]
    need(np.array_equal(provider.issue_ns[rows], pack["issue_ns"]), "SCORE_CLOCK")
    chunks = []
    losses = {k: np.zeros(3 if k in VERSIONS else 1) for k in FIRST}
    head = models["compact"].readout
    for s in a.batches(len(rows)):
        x = torch.from_numpy(pack["values"][s]).to("cuda:0")
        features = {
            k: torch.from_numpy(v).to("cuda:0")
            for k, v in provider.gather(rows[s], max_rows=a.B).items()
        }
        out = {}
        for trial in (False, True):
            for k, v in w.forward(post.group(models, trial), x, features).items():
                out[k if trial else "control_" + k] = v
        out["prior"] = path.Output(
            *(
                v.expand_as(t)
                for v, t in zip(
                    (head.base_logits, head.opposite.reference, head.close_base),
                    out["compact"],
                    strict=True,
                )
            )
        )
        chunks.append(issue_values(out, clock[s]))
        # No target reaches forward or issued probabilities.
        end, code, seen, cross, close = (t[s].to("cuda:0") for t in y)
        opened = clock[s].to("cuda:0")
        for k, values in out.items():
            if k in VERSIONS:
                terms = path.terms(
                    values,
                    end,
                    code,
                    seen,
                    cross.long(),
                    close.long(),
                    opened,
                    nominal_batch_rows=a.B,
                )
                losses[k] += torch.stack(terms).cpu().numpy() * a.B
            else:
                losses[k][0] += (
                    float(
                        path.risk.prefix_nll(
                            values, end, code, opened, nominal_batch_rows=a.B
                        )
                    )
                    * a.B
                )
    need(all(np.isfinite(v).all() for v in losses.values()), "SCORE_NLL")
    curves = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    return curves, {k: v.tolist() for k, v in losses.items()}, 2 * len(chunks)


def binary(gap, up):
    need(
        len(gap) == len(up) and np.isfinite(gap).all() and up.dtype == bool,
        "SCORE_BINARY",
    )
    if not len(gap):
        return dict(n=0)
    prob = np.exp(-np.logaddexp(0.0, -gap))
    hit = (gap > 0) & up | (gap < 0) & ~up
    both = bool(up.any() and (~up).any())
    recall_up = float(hit[up].mean()) if up.any() else None
    recall_down = float(hit[~up].mean()) if (~up).any() else None
    return dict(
        n=len(gap),
        up=int(up.sum()),
        up_calls=int((gap > 0).sum()),
        ties=int((gap == 0).sum()),
        correct=int(hit.sum()),
        accuracy=float(hit.mean()),
        mean_p_up=float(prob.mean()),
        up_bias=float((gap > 0).mean() - up.mean()),
        recall_up=recall_up,
        recall_down=recall_down,
        balanced=(recall_up + recall_down) / 2 if both else None,
        auc=w.side_metrics.exact_auc(gap, up),
        separation=float(prob[up].mean() - prob[~up].mean()) if both else None,
        brier=float(((prob - up) ** 2).mean()),
        log_loss=float(np.logaddexp(0.0, np.where(up, -gap, gap)).mean()),
    )


def close_panel(curves, labels, last, i, subset):
    y = labels[:, i]
    valid = subset & (y >= 0)
    use = subset & (y > 0)
    up = y[use] == 1
    comparable = use & (np.abs(last) == 1)
    out = dict(
        counts=np.bincount(y[subset] + 1, minlength=4).tolist(),
        last_n=int(comparable.sum()),
        last_right=int(((last[comparable] > 0) == (y[comparable] == 1)).sum()),
    )
    for k in VERSIONS:
        gap = curves[k + "_gap"][:, i]
        item = binary(gap[use], up)
        if valid.any():
            p = curves[k + "_close"][valid, i]
            actual = y[valid]
            item.update(
                three_nll=float(-np.log(p[np.arange(len(p)), actual]).mean()),
                three_brier=float(((p - np.eye(3)[actual]) ** 2).sum(1).mean()),
                equal_mass=float(p[:, 0].mean()),
            )
        item["last_common_right"] = int(
            (((gap > 0) & (y == 1) | (gap < 0) & (y == 2)) & comparable).sum()
        )
        out[k] = item
    return out


def first_panel(curves, states, last):
    use = np.isin(states, [1, 2, 5, 6, 7, 8])
    positive = np.isin(states, [1, 5, 7])
    out = {}
    common = use & (np.abs(last) == 1)
    for k in FIRST:
        f = curves[k + "_first"][use]
        gap = w.side_metrics.side_log_odds(
            f[:, 1], f[:, 2], curves[k + "_constant"][use]
        )
        out[k] = binary(gap, positive[use])
        out[k]["last_common_right"] = int(
            (
                ((gap > 0) & positive[use] | (gap < 0) & ~positive[use]) & common[use]
            ).sum()
        )
    out.update(
        last_n=int(common.sum()),
        last_right=int(((last[common] > 0) == positive[common]).sum()),
    )
    return out


def turn_panel(curves, states):
    # A distinct same-bar class does not establish an ordering. Exclude censoring.
    valid = np.isin(states, [0, 1, 2, 3, 5, 6])
    targets = states[valid, None] == np.array([5, 6])
    out = dict(
        n=int(valid.sum()),
        up_down=int(targets[:, 0].sum()),
        down_up=int(targets[:, 1].sum()),
    )
    need(valid.any(), "SCORE_TURN_SUPPORT")
    for k in VERSIONS:
        probs = curves[k + "_turn"][valid]
        signal = probs.sum(1)
        truth = targets.any(1)
        need(
            (signal >= 0).all() and (signal <= 1 + 1e-12).all(),
            "SCORE_TURN_PROBABILITY",
        )
        out[k] = dict(
            brier=float(((signal - truth) ** 2).mean()),
            auc=w.side_metrics.exact_auc(signal, truth),
            p=float(signal.mean()),
            sides=((probs - targets) ** 2).mean(0).tolist(),
        )
    return out


def local(activity, issue, labels):
    # Fully observed local range comes from the native contract at the target close.
    times = issue + HOUR * task.TICK
    at = np.searchsorted(activity["close_ns"], times).clip(
        max=len(activity["close_ns"]) - 1
    )
    observed = activity["close_ns"][at] == times
    out = {}
    for j, tf in enumerate(native.TIMEFRAMES):
        known = observed & activity["activity_known"][at, j]
        active = activity["activity"][at, j]
        flat = known & ~active
        need(activity["window_complete"][at[flat], j].all(), "SCORE_LOCAL_COMPLETE")
        out[tf] = dict(
            flat=int(flat.sum()),
            active=int((known & active).sum()),
            unknown=int((~known).sum()),
            equal_flat=int((flat & (labels == 0)).sum()),
            equal_active=int((known & active & (labels == 0)).sum()),
        )
    return out


def report(curves, y, states, last, issue, activity, deep):
    n = len(states)
    all_rows = np.ones(n, bool)
    close = close_panel(curves, y, last, HOUR - 1, all_rows)
    first = first_panel(curves, states, last)
    turns = turn_panel(curves, states)
    out = dict(
        rows=n,
        states=np.bincount(states, minlength=9).tolist(),
        close=close,
        first=first,
        turns=turns,
    )
    if deep:
        masks = dict(
            unique=np.isin(states, [1, 2, 5, 6, 7, 8]),
            same_bar=states == 3,
            both=np.isin(states, [5, 6]),
            up_down=states == 5,
            down_up=states == 6,
            missing_order=np.isin(states, [4, 7, 8]),
            one_side=np.isin(states, [1, 2]),
        )
        out["after"] = {
            k: close_panel(curves, y, last, HOUR - 1, mask) for k, mask in masks.items()
        }
        out["other_minutes"] = {
            str(5 * (i + 1)): close_panel(curves, y, last, i, all_rows)
            for i in range(HOUR - 1)
        }
        out["local"] = local(activity, issue, y[:, HOUR - 1])
    return out


def score_year(models, provider, p, guard, year, tape, activity):
    pack, y, clock, states = truth(p, guard, year, tape)
    issue = pack["issue_ns"]
    curves, losses, calls = forward_year(models, provider, pack, y, clock)
    last = pack["current_sign"] - 1
    close = y[-1][:, :HOUR].numpy()

    def cut(s, deep):
        return report(
            {k: v[s] for k, v in curves.items()},
            close[s],
            states[s],
            last[s],
            issue[s],
            activity,
            deep,
        )

    main = cut(slice(None), True)
    months = w._issue_months(issue, year)
    if year >= 2024:
        main["months"] = {k: cut(v, k == "2026-06") for k, v in months.items()}
        if year in (2024, 2026):
            main["quarter"] = cut(slice(list(months.values())[-3].start, None), True)
    origin = (
        read(p["trajectory"]["initial_result"])
        if year in a.TRAIN
        else read(p["trajectory"]["dev_result"])
    )
    if year in a.TRAIN:
        prior = origin["years"][str(year)]["loss_sums"]
        need(
            np.allclose(prior, losses["prior"], rtol=1e-11, atol=1e-8),
            "SCORE_PRIOR_TRAIN",
        )
        counts = origin["labels"][str(year)]["counts"]
        need(
            all(
                main["other_minutes"][str(5 * (i + 1))]["counts"][1:] == counts[i]
                for i in range(HOUR - 1)
            )
            and main["close"]["counts"][1:] == counts[HOUR - 1],
            "SCORE_CLOSE_COUNTS",
        )
    else:
        prior = origin["years"][str(year)]["initial"]["prefix_nll_per_issue"]
        need(abs(losses["prior"][0] / len(issue) - prior) < 1e-9, "SCORE_PRIOR_DEV")
    return dict(
        main,
        losses=losses,
        forwards=calls,
        last_issue_ns=int(issue[-1]),
        last_maturity_ns=int(issue[-1]) + path.H * task.TICK,
    )


def check_result(out, p):
    rows = read(p["data_result"])["years"]
    years = out["years"]
    need(
        set(years) == set(map(str, YEARS))
        and out["native_forwards"] == p["maximum_native_forwards"] == 3044
        and out["gradient_calls"] == out["optimizer_updates"] == 0
        and out["model_weights_unchanged"]
        and out["dev_scored"]
        and out["checkpoint_sha256"] == FINAL
        and out["test_data_used"]
        is out["training_authorized"]
        is out["selection"]
        is out["dev_fit"]
        is out["economic_edge_proven"]
        is False
        and 0 < out["cuda_peak_reserved_bytes"] <= w.f.cuda.core.LARGER_VRAM_MAX,
        "SCORE_NO_FIT",
    )
    for k, z in years.items():
        n = z["rows"]
        need(
            n == rows[k]["rows"] == sum(z["states"]) == sum(z["close"]["counts"])
            and z["last_issue_ns"] == rows[k]["axis"]["last_issue_ns"]
            and z["last_maturity_ns"]
            == rows[k]["axis"]["last_target_maturity_ns"]
            < a.first.hit.TEST_START_NS
            and z["turns"]["n"] == n - sum(z["states"][i] for i in (4, 7, 8))
            and all(
                t["flat"] + t["active"] + t["unknown"] == n for t in z["local"].values()
            )
            and all(
                z["close"][arm]["n"] == sum(z["close"]["counts"][2:])
                for arm in VERSIONS
            ),
            "SCORE_COUNTS",
        )
        if int(k) >= 2024:
            monthly = list(z["months"].values())
            need(
                sum(m["rows"] for m in monthly) == n
                and np.array_equal(
                    np.sum([m["states"] for m in monthly], axis=0), z["states"]
                ),
                "SCORE_MONTHS",
            )
            for arm in VERSIONS:
                b = sum(
                    m["close"][arm]["brier"] * m["close"][arm]["n"] for m in monthly
                )
                need(
                    abs(b - z["close"][arm]["brier"] * z["close"][arm]["n"]) < 1e-8,
                    "SCORE_PARTITION",
                )
    return True


@torch.no_grad()
def measure(p, guard):
    original = read(p["parent_result"])
    reference = checked_reference(p)
    loaded, provider, *remaining = w.build(p, guard)
    del remaining
    models, opts = post.twins(loaded, reference)
    item = original["outputs"][w.CHECKPOINT]
    need(item["arrays"] == p["inputs"][w.CHECKPOINT], "SCORE_CHECKPOINT")
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    w.restore(models, opts, arrays, ep.STEPS, p["trajectory"], FINAL)
    del arrays
    for m in models.values():
        m.eval()
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = a.base.raw_owner.load_tape({"inputs": p["raw"]})
    guard["active_inputs"] = []
    activity = native.build_dynamic_transition_tape(
        tape,
        source_closure_contract=native.dynamic_transition_contract()[
            "closure_contract"
        ],
        max_rows=len(tape.issue_ns),
    ).arrays
    years = {}
    for yr in YEARS:
        years[str(yr)] = score_year(models, provider, p, guard, yr, tape, activity)
        print("FROZEN_SCORE", yr, years[str(yr)]["rows"], flush=True)
    need(
        w.digest(w.snapshot(models, opts, ep.STEPS, p["trajectory"])) == FINAL,
        "SCORE_IMMUTABLE",
    )
    out = dict(
        years=years,
        native_forwards=sum(y["forwards"] for y in years.values()),
        gradient_calls=0,
        optimizer_updates=0,
        model_weights_unchanged=True,
        checkpoint_sha256=FINAL,
        dev_scored=True,
        dev_fit=False,
        selection=False,
        training_authorized=False,
        test_data_used=False,
        economic_edge_proven=False,
        outputs={},
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    check_result(out, p)
    return out
