"""One frozen first-step AdamW direction, pre-2024 INITIAL to all 2024 TRAIN."""

import copy
import hashlib
from unittest.mock import patch

import numpy as np
import torch

from gx1.audit import native_m5_passage_conditional_initial_v1 as ci
from gx1.audit import native_m5_passage_prefix_forward_v1 as parent

a, w, h, need, read = ci.a, ci.w, ci.h, ci.need, ci.read
initial, cuda = parent.initial, parent.f.cuda
risk, ref = a.risk, h.file_ref
NAME = "M5_FIRST_PASSAGE_TIMING_ADAMW_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = ci.g.runner.side(NAME, "PLAN")
RUNTIME = ci.g.runner.side(NAME, "RUNTIME")
QUALIFICATION = ci.g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="04b69b6366fb63054f738279c15c5aa6eba9d5a65122c8add70d309af572e790",
)
ARMS = ("pooled", "split")
WINDOWS = ("2024", "Q1", "Q2", "Q3", "Q4")
INDEX = 275


def plan():
    p = initial.session.admission(NAME, PARENT, parent.NAME)
    before = read(p["parent_plan"])
    proof = read(p["parent_result"])
    parent.check_result(proof, before)
    policy = read(ref(h.POLICY))
    prior = policy[initial.seq.WARM.lower()]
    original, _ = a._closed_passage(policy, initial.seq.WARM, policy[a.SCALE.lower()])
    live = read(ref(RUNTIME))
    cuda.core.future_cuda_require_runtime(live)
    axes = {y: read(p["data_result"])["years"][y]["axis"] for y in ("2023", "2024")}
    old = before["inputs"]
    inputs = {
        k: old[k] for k in ("feature_archive", initial.prefix.OUTPUT, *initial.STATES)
    }
    for y in axes:
        for k in (y, f"PASSAGE_{y}.npz"):
            inputs[k] = original["inputs"][k]
    need(
        live["source_commit"] == p["source_commit"]
        and p["parent_result"]["sha256"]
        == "517fa10f6bb4941dd651ad81cebff75ae716a9f508a4dff8a62e53ceede99785"
        and all(
            before[k] == p[k] == original[k]
            for k in ("data_result", "snapshot", "timeframes", "horizons")
        )
        and original["scale_result"] == before["scale_result"]
        and all(
            old[k] == original["inputs"][k]
            for k in ("feature_archive", "2023", "PASSAGE_2023.npz")
        )
        and before["specification"]["cutoff_ns"] == initial.prefix.CUTOFF
        and before["years"] == [2021, 2022, 2023]
        and axes["2023"] == before["cohort"]["axes"]["2023"]
        and axes["2023"]["rows"] // a.B - 1 == INDEX
        and axes["2024"]["rows"] == 70943
        and axes["2023"]["last_target_maturity_ns"]
        < initial.prefix.CUTOFF
        <= axes["2024"]["first_issue_ns"]
        and axes["2024"]["last_target_maturity_ns"] < a.base.FIT_END
        and w.MICRO == 32
        and a.B == 256
        and ci.ht.INDEX == 11,
        "TIMING_LINEAGE",
    )
    source = read(before["scale_result"])["years"]
    p.update(
        years=[2023, 2024],
        axes=axes,
        inputs=inputs,
        specification=before["specification"],
        cohort=before["cohort"],
        scale_result=before["scale_result"],
        train_masks={y: source[y]["control"]["row_masks_sha256"] for y in axes},
        runtime=ref(RUNTIME),
        metadata={"runtime": live},
        execution=before["execution"],
        evidence=[
            ref(RUNTIME),
            p["snapshot"],
            before["scale_result"],
            before["specification"]["prefix_result"],
            prior["terminal"],
            prior["plan"],
            prior["result"],
            prior["final_archive"],
        ],
        proposal=dict(
            year=2023,
            batch_index=INDEX,
            rows=a.B,
            micro=w.MICRO,
            seed=a.base.SEED,
            optimizer=w.OPT,
            clip=w.CLIP,
            step=1,
            previous_moments=False,
            dropout_replay=True,
        ),
        functions=[risk.SHARED_FUNCTION, risk.TIMING_FUNCTION],
        maximum_native_forwards=2 * (a.B // w.MICRO) + (70943 + a.B - 1) // a.B,
        question="Does changing only the no-hit intercept improve first AdamW discrimination on later 2024 TRAIN?",
        metrics="Last intact 2023 batch. All 2024 issues and UTC quarters. At +60 on unique first hits with nonzero prior M5 sign, use derivative of conditional UP. Rank within quarter and hit minute, probability separation, Brier and side NLL derivatives, absolute UP calibration gap. Also show observed hit and full prefix effects. No selection by outcome.",
        stop="Require positive and improved separation and matched rank above 0.5 and control, negative improved Brier and side NLL slopes and no worse absolute UP gap slope for both models over the year and Q4. No tuning, optimizer or later-year data. Local derivatives cannot demonstrate edge.",
        resources="16 native training-mode gradient probes and 278 frozen eval batches including the tail. Guarded 20G/512M. Estimate 4-10 minutes.",
    )
    return p


def slopes(hidden, base, move, target, clock, *, details=False):
    """At INITIAL all open leads have exactly the same conditional side odds.

    The first-hit mass weights do depend on the timing prior. Do not substitute
    a pooled geometric survival or move a closed interval to a different age.
    """
    z = base.double().expand(risk.H - 1, risk.K)
    need(torch.equal(z[:, 1:], z[:1, 1:].expand_as(z[:, 1:])), "TIME_ODDS")
    p = z.softmax(-1)
    dw, db = move
    endpoints = (hidden.double() @ dw.T + db).reshape(-1, 2, 4)
    early = (
        torch.arange(1, risk.H, dtype=torch.float32)
        .reciprocal()
        .double()[None, :, None]
    )
    velocity = early * endpoints[:, :1] + (1 - early) * endpoints[:, 1:]
    dlog = velocity - (p * velocity).sum(-1, keepdim=True)
    k = ci.ht.INDEX
    opened = risk._clock(clock)[:, :k]
    survival = torch.where(opened, p[:k, 0], 1.0).cumprod(1)
    before = torch.cat((torch.ones_like(survival[:, :1]), survival[:, :-1]), dim=1)
    weight = before * opened * p[:k, 1:3].sum(1)
    valid = opened.any(1)
    norm = weight.sum(1)
    need(torch.equal(norm > 0, valid), "TIME_MASS")
    q = (z[0, 1] - z[0, 2]).sigmoid()
    side = (
        (weight * (velocity[:, :k, 1] - velocity[:, :k, 2])).sum(1)
        * q
        * (1 - q)
        / torch.where(valid, norm, 1.0)
    )
    hit = 1 - survival[:, -1]
    d_hit = -survival[:, -1] * (opened * dlog[:, :k, 0]).sum(1)
    use, label = risk._observed(*target, clock)
    prefix = -(use * dlog.gather(2, label[:, :, None]).squeeze(2)).sum(1)
    loss = -(
        use
        * z.log_softmax(-1)
        .expand(len(hidden), -1, -1)
        .gather(2, label[:, :, None])
        .squeeze(2)
    ).sum(1)
    values = torch.stack((side, hit, d_hit, prefix, loss), dim=1)
    if details:
        # Exact NLL factors on the observed prefix. Only hits contribute
        # to ambiguity and only unique hits contribute to direction.
        i = torch.arange(len(hidden))
        j = (target[0] - 2).clamp_min(0)
        y = target[1]
        active = y > 0
        unique = (y == 1) | (y == 2)
        event_v = velocity[i, j]
        hit_v = (p[j, 1:] * event_v[:, 1:]).sum(1) / p[j, 1:].sum(1)
        side_v = (p[j, 1:3] * event_v[:, 1:3]).sum(1) / p[j, 1:3].sum(1)
        timing = -(dlog[:, :, 0] * (use & (label == 0))).sum(1)
        timing += active * ((p[j] * event_v).sum(1) - hit_v)
        ambiguity = active * (hit_v - torch.where(unique, side_v, event_v[:, 3]))
        direction = unique * (side_v - event_v[i, y.clamp_min(0)])
        need(
            torch.allclose(timing + ambiguity + direction, prefix, rtol=0, atol=1e-12),
            "TIME_FACTORS",
        )
        values = torch.cat((values, torch.stack((timing, ambiguity, direction), 1)), 1)
    need(torch.isfinite(values).all(), "TIME_FINITE")
    return values


def independent(hidden, base, move, target, clock, expected):
    """Backpropagate through the actual CDF and prefix NLL with a scalar per row."""
    with torch.enable_grad():
        alpha = torch.zeros(len(hidden), dtype=torch.float64, requires_grad=True)
        dw, db = move
        delta = torch.nn.functional.linear(hidden.double(), dw, db)
        early, late = delta.chunk(2, 1)
        j = torch.arange(1, risk.H, dtype=torch.float32).reciprocal().double()
        z = base.double() + alpha[:, None, None] * (
            late[:, None] + j[None, :, None] * (early - late)[:, None]
        )
        law = risk.cumulative(z, clock)[:, ci.ht.INDEX]
        unique = law[:, 1:3].sum(1)
        prob = law[:, 1] / torch.where(unique > 0, unique, 1.0)
        hit = 1 - law[:, 0]
        loss = risk.prefix_nll(z, *target, clock, nominal_batch_rows=a.B) * a.B

        def grad(v):
            return torch.autograd.grad(v.sum(), alpha, retain_graph=True)[0]

        out = torch.stack((grad(prob), hit.detach(), grad(hit), grad(loss)), 1)
        err = max(
            float((out - expected[:, :4]).abs().max()),
            float((loss.detach() - expected[:, 4].sum()).abs()) / len(hidden),
        )
        need(err < 1e-11, "TIME_DERIVATIVE")
        return err


def summarize(data, target, clock, last, quarter, prior, *, months=None):
    end, y = (t.numpy() for t in target)
    event = (y > 0) & (end <= ci.ht.INDEX + 1)
    known = clock[:, 0].numpy() & (event | (end >= ci.ht.INDEX + 1))
    valid = event & np.isin(y, [1, 2]) & (np.abs(last) == 1)
    d, prob, d_hit, d_prefix, nll = data[:, :5].contiguous().numpy().T
    need(
        np.isin(quarter, [1, 2, 3, 4]).all() and not np.any(valid & ~known), "TIME_AXIS"
    )
    results = {}
    for idx, key in enumerate(WINDOWS):
        rows = (quarter == idx) if idx else np.ones(len(y), dtype=bool)
        take = valid & rows
        hit = known & rows
        delta = d[take]
        up = y[take] == 1
        need(up.any() and (~up).any() and hit.any(), "TIME_SUPPORT")
        pairs = wins = 0
        strata = quarter[take] * 100 + end[take]
        for group in np.unique(strata):
            select = strata == group
            group_up = up[select]
            pairs += int(group_up.sum()) * int((~group_up).sum())
            wins += ci.ht.wins(delta[select], group_up)
        need(pairs > 0, "TIME_RANK")
        gap = prior - up.mean()
        slope = delta.mean()
        error = prior - up
        results[key] = dict(
            issues=int(rows.sum()),
            common=int(take.sum()),
            up=int(up.sum()),
            matched_pairs=pairs,
            matched_wins2=wins,
            matched_auc=wins / (2 * pairs),
            slope_auc=ci.ht.wins(delta, up) / (2 * int(up.sum()) * int((~up).sum())),
            separation=float(delta[up].mean() - delta[~up].mean()),
            up_slope=float(slope),
            initial_up_gap=float(gap),
            abs_gap_slope=float(np.sign(gap) * slope if gap else abs(slope)),
            brier=float((2 * error * delta).mean()),
            side_nll=float((error * delta / (prior * (1 - prior))).mean()),
            prefix_nll=float(nll[rows].mean()),
            prefix_slope=float(d_prefix[rows].mean()),
            hit_rows=int(hit.sum()),
            hit_count=int(event[hit].sum()),
            hit_probability=float(prob[hit].mean()),
            hit_slope=float(d_hit[hit].mean()),
            hit_brier=float((2 * (prob[hit] - event[hit]) * d_hit[hit]).mean()),
        )
        if months is not None:
            # Match within issue month and first-hit minute. Use the same
            # issue-time +60 prediction for every stratum.
            strata = months[take] * 100 + end[take]
            pairs = wins = 0
            for group in np.unique(strata):
                select = strata == group
                pos = up[select]
                if pos.any() and (~pos).any():
                    pairs += int(pos.sum()) * int((~pos).sum())
                    wins += ci.ht.wins(delta[select], pos)
            need(pairs > 0 and data.shape[1] == 8, "TIME_MONTH_PAIRS")
            results[key].update(
                month_pairs=pairs,
                month_wins2=wins,
                month_auc=wins / (2 * pairs),
                timing_nll=float(data.numpy()[rows, 5].mean()),
                ambiguity_nll=float(data.numpy()[rows, 6].mean()),
                direction_nll=float(data.numpy()[rows, 7].mean()),
            )
    return results


def improves(control, trial):
    return (
        trial["separation"] > max(0.0, control["separation"])
        and trial["matched_auc"] > max(0.5, control["matched_auc"])
        and all(trial[k] < min(0.0, control[k]) for k in ("brier", "side_nll"))
        and trial["abs_gap_slope"] <= control["abs_gap_slope"]
    )


def restore_pooled(p, guard):
    a.reset()
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = a.base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    models, states = initial.initialize(p, guard, provider)
    for name, m in models.items():
        initial.readback(
            m, states[name], a.load_named(p["inputs"][name], guard, tuple(states[name]))
        )
    need(
        np.array_equal(states[initial.seq.STATE]["rng"], torch.get_rng_state().numpy())
        and not torch.cuda.is_initialized(),
        "TIME_RESTORE",
    )
    pooled = {k: models[f] for k, f in zip(w.ARMS, initial.STATES, strict=True)}
    return pooled, provider


def timing_variant(p, pooled):
    scale = read(p["scale_result"])["years"]
    ledger = sum(
        torch.tensor(scale[str(y)]["control"]["by_lead"]) for y in initial.prefix.YEARS
    )
    split = copy.deepcopy(pooled)
    for k, m in split.items():
        old = pooled[k].readout
        head = risk.FirstStepTimingReadout(
            old.weight.shape[1], old.train_counts, ledger
        )
        need(
            torch.equal(
                head.base_logits[:, 1:], old.base_logits[1:].expand(risk.H - 1, -1)
            )
            and all(
                torch.equal(u, v)
                for u, v in zip(old.parameters(), head.parameters(), strict=True)
            ),
            "TIME_ONLY",
        )
        m.readout = head.eval()
        a.restore_exact(m, a.state_arrays(m))
    return split


def build(p, guard, *, with_split=True):
    pooled, provider = restore_pooled(p, guard)
    groups = dict(pooled=pooled)
    if with_split:
        groups["split"] = timing_variant(p, pooled)
    runtime = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=a.base.SEED), metadata=p["metadata"])
    )
    torch.set_num_threads(1)
    for group in groups.values():
        for model in group.values():
            before = a.state_arrays(model)
            model.to(runtime["device"])
            a.bookend(model, before)
    return groups, provider, runtime


def partition(p, guard, provider, year):
    pack, z, clock = w.partition(p, guard, year)
    need(
        np.array_equal(provider.issue_ns[pack["source_rows"]], pack["issue_ns"])
        and a.base.previous.model._axis_report(pack["issue_ns"], pack["source_rows"])
        == p["axes"][str(year)],
        "TIME_JOIN",
    )
    return pack, a.tensors(z), clock


@torch.no_grad()
def evaluate(groups, moves, provider, pack, target, clock, *, details=False):
    rows = pack["source_rows"]
    months = (
        pack["issue_ns"].astype("datetime64[ns]").astype("datetime64[M]").astype(int)
    )
    need(np.all(months // 12 + 1970 == 2024) and np.all(np.diff(rows) > 0), "TIME_YEAR")
    quarters = months % 12 // 3 + 1
    last = pack["current_sign"].astype(np.int64) - 1
    offsets = {
        k: group["compact"].readout.base_logits.cpu() for k, group in groups.items()
    }
    prior = float(
        torch.sigmoid(offsets["pooled"][1].double() - offsets["pooled"][2].double())
    )
    single = set(groups) == {"pooled"}
    need(single or set(groups) == set(moves) == set(ARMS), "TIME_GROUPS")
    values = {k: {arm: [] for arm in w.ARMS} for k in moves}
    maximum = 0.0
    batches = 0
    for sl in a.batches(len(rows)):
        features = {
            k: torch.from_numpy(v).to("cuda:0")
            for k, v in provider.gather(rows[sl], max_rows=a.B).items()
        }
        x = torch.from_numpy(pack["values"][sl]).to("cuda:0")
        logits, hidden = ci.forward(groups["pooled"], (x, features))
        batches += 1
        t = tuple(v[sl] for v in target)
        for arm, hid in hidden.items():
            need(
                torch.equal(
                    logits[arm],
                    groups["pooled"][arm].readout.base_logits.expand_as(logits[arm]),
                ),
                "TIME_LAWS",
            )
            if not single:
                out = groups["split"][arm].readout(hid)
                need(
                    torch.equal(out[:, :, 1:], logits[arm][:, :, 1:])
                    and torch.equal(
                        out, groups["split"][arm].readout.base_logits.expand_as(out)
                    ),
                    "TIME_LAWS",
                )
            u = hid.cpu()
            for k in moves:
                args = (
                    u,
                    offsets["pooled" if single else k],
                    moves[k][arm],
                    t,
                    clock[sl],
                )
                obs = slopes(*args, details=details)
                if sl.start == 0 or sl.stop == len(rows):
                    maximum = max(maximum, independent(*args, obs))
                values[k][arm].append(obs)
    reports = {
        k: {
            arm: summarize(
                torch.cat(v),
                target,
                clock,
                last,
                quarters,
                prior,
                months=months if details else None,
            )
            for arm, v in entries.items()
        }
        for k, entries in values.items()
    }
    return reports, batches, maximum


def gate(reports):
    return {
        arm: {
            y: improves(reports["pooled"][arm][y], reports["split"][arm][y])
            for y in WINDOWS
        }
        for arm in w.ARMS
    }


def check_result(out, p):
    need(
        out["optimizer_updates"] == 0
        and out["model_weights_unchanged"] is out["rng_unchanged"] is True
        and out["training_authorized"]
        is out["test_data_used"]
        is out["dev_scored"]
        is out["economic_edge_proven"]
        is False
        and out["outputs"] == {}
        and out["native_forwards"] == p["maximum_native_forwards"] == 294
        and out["states"] == out["final_states"]
        and out["states"]["pooled"] != out["states"]["split"]
        and out["gradient_calls_per_arm"] == 16
        and out["fit_rows"] == 256
        and out["evaluation_batches"] == 278
        and out["max_slope_error"] < 1e-11
        and 0 < out["peak"] <= cuda.core.LARGER_VRAM_MAX
        and out["eval_rows_sha256"] == p["axes"]["2024"]["source_rows_sha256"]
        and out["passes"] == gate(out["reports"])
        and out["qualifies_direction_screen"]
        == all(out["passes"][arm][y] for arm in w.ARMS for y in ("2024", "Q4")),
        "TIME_RESULT",
    )
    for arm in w.ARMS:
        src = [out["start"][k][arm] for k in ARMS]
        need(
            all(
                src[0][k] == src[1][k]
                for k in ("hidden_sha256", "dropout_rng_after", "cells")
            )
            and all(
                v["calls"] == 8 and v["gradient_error"] < 1e-6 and v["cells"] > 0
                for v in src
            ),
            "TIME_PAIR",
        )
        for k in ARMS:
            stats = out["reports"][k][arm]
            total = stats["2024"]
            need(
                set(stats) == set(WINDOWS)
                and total["issues"] == 70943
                and total["up"] == 32784
                and total["common"] == 64831
                and all(
                    total[key] == sum(stats[y][key] for y in WINDOWS[1:])
                    for key in (
                        "issues",
                        "common",
                        "up",
                        "hit_rows",
                        "hit_count",
                        "matched_pairs",
                        "matched_wins2",
                    )
                )
                and all(
                    np.isfinite(list(r.values())).all()
                    and 0 < r["up"] < r["common"] <= r["issues"]
                    and r["matched_auc"]
                    == r["matched_wins2"] / (2 * r["matched_pairs"])
                    for r in stats.values()
                ),
                "TIME_ALL",
            )
    return True


def measure(p, guard):
    with (
        patch.object(torch.optim.AdamW, "step", ci.ht.ea.ad.forbid),
        patch.object(w, "optimizer", ci.ht.ea.ad.forbid),
    ):
        return frozen(p, guard)


def frozen(p, guard):
    groups, provider, runtime = build(p, guard)

    def digests():
        return {
            k: w.digest(ci.state(group, p["proposal"])) for k, group in groups.items()
        }

    before = digests()
    first = partition(p, guard, provider, 2023)
    rows = first[0]["source_rows"][INDEX * a.B : (INDEX + 1) * a.B]
    need(
        len(rows) == a.B and rows[-1] < p["axes"]["2024"]["first_source_row"],
        "TIME_DISJOINT",
    )
    start, moves = {}, {}
    for k, group in groups.items():
        start[k], moves[k] = ci.first_batch(group, (provider, *first), index=INDEX)
    del first
    need(
        digests() == before
        and all(
            not m.training
            for group in groups.values()
            for model in group.values()
            for m in model.modules()
        ),
        "TIME_FROZEN",
    )
    print("PROPOSED", len(rows), flush=True)
    panel = partition(p, guard, provider, 2024)
    reports, batches, error = evaluate(groups, moves, provider, *panel)
    after = digests()
    need(
        before == after
        and all(
            v.grad is None
            for group in groups.values()
            for model in group.values()
            for v in model.parameters()
        ),
        "TIME_BOOKEND",
    )
    passes = gate(reports)
    calls = sum(s["sequence"]["calls"] for s in start.values())
    out = dict(
        outputs={},
        reports=reports,
        passes=passes,
        qualifies_direction_screen=all(
            passes[arm][y] for arm in w.ARMS for y in ("2024", "Q4")
        ),
        states=before,
        final_states=after,
        model_weights_unchanged=True,
        rng_unchanged=True,
        start=start,
        fit_rows=len(rows),
        fit_rows_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
        eval_rows_sha256=hashlib.sha256(panel[0]["source_rows"].tobytes()).hexdigest(),
        gradient_calls_per_arm=calls,
        native_forwards=calls + batches,
        evaluation_batches=batches,
        max_slope_error=error,
        peak=torch.cuda.max_memory_reserved(),
        runtime=runtime,
        optimizer_updates=0,
        training_authorized=False,
        test_data_used=False,
        dev_scored=False,
        economic_edge_proven=False,
        limits="Local at INITIAL. Slopes are not updated forecasts. One prior batch, reused later TRAIN and overlapping windows.",
    )
    check_result(out, p)
    return out
