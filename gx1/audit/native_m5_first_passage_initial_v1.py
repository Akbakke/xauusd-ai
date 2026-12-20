"""One pre-TEST first-passage INITIAL and an independent, zero-update restore."""

import hashlib
import json
from pathlib import Path
import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch
from torch import nn

from gx1.audit import native_m5_historical_path_paired_v1 as paired
from gx1.audit import native_m5_first_hit_opportunity_study_v1 as source
from gx1.models import native_m5_first_passage_risk_v1 as risk
from gx1.features import entry_specialist_feature_groups_v1 as profiles

gates, first, base, event = paired.gates, paired.first, paired.learning, paired.event
diag, host, need, read = gates.diag, gates.host, gates.need, gates.read
INITIAL = "M5_FIRST_PASSAGE_INITIAL_20261218_001"
RESTORE = "M5_FIRST_PASSAGE_RESTORE_20261218_001"
SHARED = "M5_FIRST_PASSAGE_SHARED_20261218_001"
SHARED_COLD = "M5_FIRST_PASSAGE_SHARED_RESTORE_20261218_001"
SHARED_STATE = "PASSAGE_SHARED_INITIAL.npz"
PARENT = dict(
    path=str(host.EVIDENCE / paired.NAME / "TERMINAL.json"),
    sha256="679ffa4db63ef17d361336ea90dd09dd8444a949dfe60262fb094642764619a7",
)
TRAIN = base.YEARS[:4]
DEV = base.YEARS[4:]
TARGETS = tuple(f"PASSAGE_{y}.npz" for y in TRAIN)
STATE = "PASSAGE_INITIAL.npz"
B = base.BATCH


def design():
    return base.path_targets._seal(
        dict(
            function=risk.MODEL_FUNCTION,
            compact="existing technical projection, corrected observed_close_range_v1, linear SiLU",
            weekly=event.specification()["canonical_source"],
            timeframes=list(base.TIMEFRAMES),
            dimensions=[base.WIDTH, base.HIDDEN],
            seed=base.SEED,
            batch_rows=B,
            outcomes=list(risk.CLASSES),
            reference="exact native M5 close at +5 kept out of features",
            threshold=first.hit.THRESHOLD,
            scale="original closed M5 ATR14",
            delay_bars=1,
            horizon_minutes=list(base.HORIZONS),
            exposed_minutes=list(base.HORIZONS[1:]),
            censor="first missing open interval stops risk, no same-bar order, missing reference means no exposure",
            prior="TRAIN pooled observed risk counts; float64 -> log -> float32, no smoothing",
            objective="categorical prefix NLL through event inclusive, sum divided by nominal batch even for tail",
            training_authorized=False,
            optimizer_updates=0,
            TEST_authorized=False,
        )
    )


def initial_plan():
    p = gates.session.admission(INITIAL, PARENT, paired.NAME)
    dt, dr, df, metadata = base.data_parent()
    plan_ref = read(dt)["plan"]
    inputs = read(plan_ref)["inputs"]
    snap = read(p["snapshot"])
    need(
        (dt, dr, df) == (p["data_terminal"], p["data_result"], p["data_final"])
        and inputs["snapshot"] == p["snapshot"]
        and snap["archive"] == inputs["feature_archive"]
        and p["horizons"] == list(base.HORIZONS)
        and p["timeframes"] == list(base.TIMEFRAMES)
        and read(p["parent_result"])["operational_calendar_changed"] is False,
        "SAME_INPUT_SCOPE",
    )
    fit = {str(y): metadata["years"][str(y)]["archive"]["arrays"] for y in TRAIN}
    raw = {
        k: inputs[k] for k in ("raw_plan", "raw_result", "raw_tape", "feature_archive")
    }
    profile = snap["surfaces_metadata"]["provider_contract"]["execution_profile"][
        "contract_sha256"
    ]
    gc = json.loads(
        json.dumps(
            profiles.native_m5_gc_comparison_projection(ta_profile_sha256=profile)
        )
    )
    need(not gc["eligible"] and not gc["gc_inputs_consumed"], "NO_GC_INPUTS")
    p.update(
        inputs={**fit, **raw},
        years=list(TRAIN),
        specification=design(),
        output_names=[*TARGETS, STATE],
        gc_projection=gc,
        evidence=[
            plan_ref,
            p["snapshot"],
            inputs["cache_result"],
            inputs["cache_terminal"],
            inputs["raw_result"],
            inputs["raw_plan"],
        ],
        question="Can identical compact and five-sequence TRAIN origins support an observable joint first passage after the price reference is available?",
        resources="CPU 12G/512M. Serialized annual projections, no optimizer. Estimated 120-600s.",
        stop="Reject any source, axis, support, arithmetic, causality or restore mismatch. Sparse leads not eligible for independent fit. No tuning, DEV scoring or training.",
    )
    return p


def restore_plan(parent):
    p = gates.session.admission(RESTORE, parent, INITIAL)
    warm = read(p["parent_plan"])
    result = read(p["parent_result"])
    old = read(warm["parent_plan"])
    need(
        warm["parent_terminal"] == PARENT
        and result["plan"] == p["parent_plan"]
        and result["specification"] == warm["specification"] == design()
        and result["model_weights_unchanged"]
        and not result["test_data_used"]
        and old["name"] == paired.NAME
        and old["data_result"] == p["data_result"]
        and old["epoch1_record"] == p["epoch1_record"],
        "EXACT_INITIAL",
    )
    inputs = {str(y): warm["inputs"][str(y)] for y in TRAIN}
    inputs.update(
        {
            k: old["inputs"][k]
            for k in ("2025", "2026", "raw_plan", "raw_result", "raw_tape", "epoch1")
        }
    )
    for k in warm["output_names"]:
        inputs[k] = result["outputs"][k]["arrays"]
        host.typed(inputs[k], host.EVIDENCE / INITIAL / k)
    p.update(
        inputs=inputs,
        years=list(DEV),
        specification=design(),
        frozen_result=old["frozen_result"],
        evidence=[
            warm["parent_plan"],
            warm["parent_terminal"],
            p["snapshot"],
            p["origin"],
            old["frozen_result"],
            inputs["raw_plan"],
            inputs["raw_result"],
        ],
        question="Can an independent process reconstruct all INITIAL outputs and gradients, then score the fixed prior and old A after reanchoring on every admissible DEV origin?",
        resources="CPU 12G/512M. Zero updates. Estimated 90-360s.",
        stop="Exact INITIAL parity before either DEV pack. Old A vs last and always UP on identical known outcomes, all 287 leads and each year. No threshold, architecture or horizon selection.",
    )
    return p


def batches(n):
    for i in range(0, n, B):
        yield slice(i, min(i + B, n))


def clock(issue):
    return torch.tensor(first.hit.declared_open_mask(issue, base.HORIZONS))


def tensors(labels):
    return tuple(
        torch.tensor(labels[k], dtype=torch.int64) for k in ("risk_end_lead", "outcome")
    )


def bind_pack(p, guard, year):
    a = base.load_pack(p, year, guard)
    expected = read(p["data_result"])["years"][str(year)]
    need(
        p["inputs"][str(year)] == expected["archive"]["arrays"]
        and base.previous.model._axis_report(a["issue_ns"], a["source_rows"])
        == expected["axis"],
        "ROW_BINDING",
    )
    return a


def inspect_inputs(provider, layout, pack):
    issue, rows = pack["issue_ns"], pack["source_rows"]
    rebuilt = base.previous.genuine._project(provider, layout, issue, rows)
    need(
        np.array_equal(rebuilt.view(np.uint32), pack["values"].view(np.uint32)),
        "COMPACT_SOURCE_BITS",
    )
    del rebuilt
    sizes = {}
    count = 0
    for sl in batches(len(issue)):
        seq = provider.gather(rows[sl], max_rows=B)
        need(
            np.array_equal(seq["seq_x"][:, -1], seq["snap_x"])
            and all("seq_" + tf.lower() in seq for tf in base.TIMEFRAMES),
            "NATIVE_SEQUENCE",
        )
        cur = {k: list(v.shape[1:]) for k, v in seq.items()}
        need(not sizes or cur == sizes, "SAME_NATIVE_AXES")
        sizes = cur
        count += len(seq["snap_x"])
    need(count == len(rows), "SEQUENCE_COVERAGE")
    return dict(
        rows=count,
        axes=sizes,
        compact_bit_exact=True,
        shared_axis=base.previous.model._axis_report(issue, rows),
        sequence_model_run=False,
    )


def verify_original(tape, pack, cutoff):
    # Independent canonical parity at the beginning, middle and end of each year.
    n = len(pack["issue_ns"])
    i = np.unique(np.r_[0:B, n // 2 : n // 2 + B, n - B : n])
    x = {k: pack[k][i] for k in ("issue_ns", "source_rows")}
    z = first.competing_passage(tape, x, cutoff, delay=0)
    facts = base.path_targets.gather_horizon_path(
        tape,
        x["issue_ns"],
        source_rows=x["source_rows"],
        horizon_minutes=base.HORIZONS,
        fold_upper_ns=cutoff,
    )
    need(
        np.array_equal(
            facts["target_bps"].astype(np.float32),
            pack["target_bps"][i],
            equal_nan=True,
        ),
        "CANONICAL_YEAR",
    )
    _, ledger = event.classify(facts, clock(x["issue_ns"]).numpy())
    masks, when = first._outcomes(ledger)
    result = np.select(
        [masks[k][:, -1] for k in ("up", "down", "same_bar", "neither")],
        [1, 2, 3, 0],
        default=-1,
    )
    need(
        np.array_equal(result, z["outcome"])
        and np.array_equal(np.where(result > 0, when, 0), z["event_lead"])
        and np.array_equal(facts["atr_asof"], z["atr_asof"], equal_nan=True),
        "CANONICAL_EVENT",
    )
    for j in (0, 1):
        selected = (result == j + 1) | (result == 3)
        need(
            np.array_equal(
                z["risk_mark_atr"][selected, j], ledger["risk_mark_atr"][selected, j]
            ),
            "CANONICAL_ADVERSE",
        )
    return len(i)


def ledger_report(z):
    code = z["outcome"]
    need(
        np.array_equal(z["event_lead"] > 0, code > 0)
        and np.all(z["risk_end_lead"][code > 0] == z["event_lead"][code > 0])
        and not np.any((code > 0) & ~z["anchor_known"]),
        "EVENT_PARTITION",
    )
    return dict(
        rows=len(code),
        anchor_missing=int((~z["anchor_known"]).sum()),
        censored=int((code < 0).sum()),
        no_hit=int((code == 0).sum()),
        up=int((code == 1).sum()),
        down=int((code == 2).sum()),
        same_bar=int((code == 3).sum()),
    )


class CompactPassage(nn.Module):
    def __init__(self, norm, counts, *, shared_time=False):
        super().__init__()
        for k in ("input_mean", "input_scale", "range_pairs"):
            self.register_buffer(
                k,
                torch.tensor(
                    norm[k], dtype=torch.int64 if k == "range_pairs" else torch.float32
                ),
            )
        self.shared = nn.Sequential(nn.Linear(base.WIDTH, base.HIDDEN), nn.SiLU())
        factory = (
            risk.SharedTimePassageReadout if shared_time else risk.FirstPassageReadout
        )
        self.readout = factory(base.HIDDEN, counts)

    def forward(self, x):
        z = base.normalize_compact(
            x, self.input_mean, self.input_scale, self.range_pairs
        )
        return self.readout(self.shared(z))


def state_arrays(model):
    return {
        base.state_key(k): v.detach().cpu().numpy().copy()
        for k, v in model.state_dict().items()
    }


def bookend(model, before):
    now = state_arrays(model)
    need(
        set(now) == set(before)
        and all(np.array_equal(v, before[k]) for k, v in now.items())
        and all(x.grad is None for x in model.parameters()),
        "FROZEN_INITIAL",
    )


def restore_exact(model, saved):
    bookend(model, saved)
    model.load_state_dict(
        {k: torch.from_numpy(saved[base.state_key(k)]) for k in model.state_dict()},
        strict=True,
    )
    bookend(model, saved)


def save(p, name, arrays):
    need(name in p["output_names"], "DECLARED_OUTPUT")
    return base.data.study._publish_direction_path_npz(
        Path(p["output_root"]), name, arrays
    )


def reset():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(base.SEED)


def cumulative_scores(logits, end, outcome, opened):
    """Observed full competing law, distinct from the conditional side accuracy."""
    prob = risk.cumulative(logits.detach(), opened)[:, 1:]
    need(
        torch.allclose(prob.sum(2), torch.ones_like(prob[..., 0]), rtol=0, atol=1e-12),
        "CUMULATIVE_MASS",
    )
    lead = torch.arange(2, base.H + 1)
    hit = (outcome[:, None] > 0) & (end[:, None] <= lead)
    valid = hit | (end[:, None] >= lead)
    label = torch.where(hit, outcome[:, None], 0)
    realized = torch.gather(prob, 2, label.unsqueeze(-1)).squeeze(-1)
    need(bool((realized[valid] > 0).all()), "OBSERVED_PROBABILITY_ZERO")
    nll = -torch.where(valid, realized, 1.0).log()
    brier = (prob - torch.nn.functional.one_hot(label, num_classes=4)).square().sum(2)
    return torch.stack([valid.sum(0), nll.sum(0), (valid * brier).sum(0)], 1)


def prior_loss_sum(support, logits):
    """Use each lead's own exposure counts when the baseline varies over time."""
    need(
        support.shape == (risk.H - 1, risk.K)
        and logits.shape in ((risk.K,), support.shape),
        "PRIOR_AXIS",
    )
    log_p = torch.log_softmax(logits.double(), dim=-1)
    if logits.ndim == 1:
        return -support.sum(0).double() @ log_p
    return -(support.double() * log_p).sum()


def population_score(model, values, labels, opened, *, gradients):
    """Check the actual forward on every issue and a direct count identity for its log loss."""
    end, outcome = tensors(labels)
    digest = hashlib.sha256()
    support = torch.zeros((risk.H - 1, risk.K), dtype=torch.int64)
    cumulative = torch.zeros((risk.H - 1, 3), dtype=torch.float64)
    visits = contacts = 0
    active_params = None
    if gradients and isinstance(model.readout, risk.SharedTimePassageReadout):
        active_params = [
            torch.zeros_like(v, dtype=torch.bool) for v in model.readout.parameters()
        ]
    grad_hash = hashlib.sha256()
    total = 0.0
    for sl in batches(len(end)):
        x = torch.from_numpy(values[sl])
        with torch.set_grad_enabled(gradients):
            logits = model(x)
            loss = risk.prefix_nll(
                logits, end[sl], outcome[sl], opened[sl], nominal_batch_rows=B
            )
            active, observed = risk._observed(end[sl], outcome[sl], opened[sl])
            for k in range(risk.K):
                support[:, k] += (active & (observed == k)).sum(0)
            if gradients:
                grad = torch.autograd.grad(loss, tuple(model.parameters()))
                need(
                    all(torch.isfinite(g).all() for g in grad)
                    and not any(g.count_nonzero() for g in grad[:2]),
                    "ZERO_RESIDUAL_BACKBONE",
                )
                contacts += int(any(g.count_nonzero() for g in grad[2:]))
                if active_params is not None:
                    for seen, g in zip(active_params, grad[2:], strict=True):
                        seen.logical_or_(g != 0)
                for g in grad:
                    grad_hash.update(g.detach().contiguous().numpy().tobytes())
            need(
                torch.equal(logits, model.readout.base_logits.expand_as(logits)),
                "EXACT_FACTORY",
            )
            digest.update(logits.detach().contiguous().numpy().tobytes())
            cumulative += cumulative_scores(logits, end[sl], outcome[sl], opened[sl])
            total += float(loss.detach()) * B
            visits += 1
    expected = prior_loss_sum(support, model.readout.base_logits)
    need(
        np.isclose(total, float(expected), rtol=1e-11, atol=1e-7)
        and torch.equal(support.sum(0), risk.exposure_counts(end, outcome, opened)),
        "RISK_COUNT_RECONCILIATION",
    )
    result = dict(
        rows=len(end),
        batches=visits,
        tail=len(end) % B,
        sha256=digest.hexdigest(),
        prefix_nll_sum=total,
        prefix_nll_per_issue=total / len(end),
        counts=support.sum(0).tolist(),
        by_lead=support.tolist(),
        cumulative_n_nll_brier_sums=cumulative.tolist(),
    )
    if gradients:
        result.update(
            head_contact_batches=contacts,
            shared_contact_batches=0,
            gradient_sha256=grad_hash.hexdigest(),
        )
    if active_params is not None:
        result.update(
            readout_parameters=sum(a.numel() for a in active_params),
            active_readout_parameters=sum(int(a.sum()) for a in active_params),
        )
    return result


def norm_inputs(p, packs):
    need(set(packs) == set(TRAIN), "FULL_TRAIN_PACKS")
    return compact_moments(
        read(p["statistics"]),
        read(p["data_result"])["columns"],
        [packs[y]["values"] for y in TRAIN],
    )


def compact_moments(stats, columns, blocks):
    """Keep the bound population's moments except for support-aware range values."""
    pairs = base.range_pairs(columns)
    mean, scale, support = base.range_moments(blocks, pairs)
    current = {
        k: np.array(stats[k], dtype=float) for k in ("input_mean", "input_scale")
    }
    need(
        stats["fit_rows"] == sum(len(x) for x in blocks)
        and all(
            v.shape == (base.WIDTH,) and np.isfinite(v).all() for v in current.values()
        ),
        "FIT_AXES",
    )
    at = np.asarray(pairs)[:, 0]
    current["input_mean"][at] = mean
    current["input_scale"][at] = scale
    current["range_pairs"] = np.array(pairs, dtype=np.int64)
    need(np.all(current["input_scale"] > 0), "FIT_SCALE")
    return current, support.tolist()


def load_named(binding, guard, keys):
    guard["active_inputs"] = [binding["path"]]
    x = base.previous.prior.load(binding, keys)
    guard["active_inputs"] = []
    return x


def verified_initial(packs, labels, opened, norm, counts):
    model = CompactPassage(norm, counts).eval()
    state = state_arrays(model)
    scores = {}
    for year in TRAIN:
        report = population_score(
            model, packs[year]["values"], labels[year], opened[year], gradients=True
        )
        need(report["head_contact_batches"] > 0, "NO_HEAD_GRADIENT")
        scores[str(year)] = report
        print(
            "INITIAL", year, report["rows"], report["head_contact_batches"], flush=True
        )
    totals = np.sum([r["by_lead"] for r in scores.values()], axis=0)
    need(np.array_equal(totals.sum(0), counts.numpy()), "TRAIN_SUPPORT")
    bookend(model, state)
    return (
        model,
        state,
        dict(
            years=scores,
            counts=counts.tolist(),
            prior_f64=risk.pooled_prior(counts).tolist(),
            logits_f32=model.readout.base_logits.tolist(),
            by_lead=totals.tolist(),
            leads_with_exposure=int((totals.sum(1) > 0).sum()),
            leads_with_all_classes=int((totals > 0).all(1).sum()),
            leads_with_both_sides=int((totals[:, 1:3] > 0).all(1).sum()),
        ),
    )


def initial_measure(p, guard):
    reset()
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    layout = base.previous.genuine._layout(provider.surfaces)
    groups, _ = gates.frozen.prior.feature_map(layout)
    need(
        layout["names"] == read(p["data_result"])["columns"]
        and provider.profile["contract_sha256"]
        == p["gc_projection"]["ta_profile_sha256"],
        "SAME_TECHNICAL",
    )
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = source._dynamic_train_prefix(base.raw_owner.load_tape(p), base.FIT_END)
    guard["active_inputs"] = []
    packs = {}
    labels = {}
    opened = {}
    reports = {}
    outputs = {}
    counts = torch.zeros(4, dtype=torch.int64)
    for year, name in zip(TRAIN, TARGETS, strict=True):
        pack = packs[year] = bind_pack(p, guard, year)
        aligned = inspect_inputs(provider, layout, pack)
        parity = verify_original(tape, pack, base.FIT_END)
        del pack["target_bps"]
        z = labels[year] = first.competing_passage(tape, pack, base.FIT_END, delay=1)
        valid = opened[year] = clock(pack["issue_ns"])
        counts += risk.exposure_counts(*tensors(z), valid)
        reports[str(year)] = dict(
            **ledger_report(z), original_parity_rows=parity, source=aligned
        )
        outputs[name] = save(
            p,
            name,
            {**z, "issue_ns": pack["issue_ns"], "source_rows": pack["source_rows"]},
        )
        print("AXIS", year, len(pack["issue_ns"]), parity, flush=True)
    del provider, tape
    norm, support = norm_inputs(p, packs)
    torch.manual_seed(base.SEED)
    model, state, checks = verified_initial(packs, labels, opened, norm, counts)
    outputs[STATE] = save(p, STATE, state)
    saved = base.previous.prior.load(outputs[STATE]["arrays"], tuple(state))
    restore_exact(model, saved)
    return dict(
        outputs=outputs,
        specification=design(),
        train=reports,
        initial=checks,
        gc_projection=p["gc_projection"],
        feature_groups={k: len(v) for k, v in groups.items()},
        corrected_support=support,
        initial_readback=True,
        optimizer_updates=0,
        model_weights_unchanged=True,
        training_authorized=False,
        scaling_authorized=False,
        test_data_used=False,
        dev_scored=False,
        economic_edge_proven=False,
    )


def read_targets(p, guard, packs):
    labels = {}
    for y, name in zip(TRAIN, TARGETS, strict=True):
        pack = packs[y] = bind_pack(p, guard, y)
        del pack["target_bps"]
        z = load_named(
            p["inputs"][name],
            guard,
            (
                "issue_ns",
                "source_rows",
                "outcome",
                "event_lead",
                "risk_end_lead",
                "anchor_known",
                "atr_asof",
                "risk_mark_atr",
            ),
        )
        need(
            all(np.array_equal(pack[k], z[k]) for k in ("issue_ns", "source_rows")),
            "COLD_AXIS",
        )
        labels[y] = z
    return labels


def restore_train(p, guard):
    parent = read(p["parent_result"])
    packs = {}
    labels = read_targets(p, guard, packs)
    opened = {y: clock(packs[y]["issue_ns"]) for y in TRAIN}
    counts = sum(risk.exposure_counts(*tensors(labels[y]), opened[y]) for y in TRAIN)
    norm, support = norm_inputs(p, packs)
    need(
        support == parent["corrected_support"]
        and counts.tolist() == parent["initial"]["counts"],
        "COLD_SUPPORT",
    )
    torch.manual_seed(base.SEED)
    model = CompactPassage(norm, counts).eval()
    saved = load_named(p["inputs"][STATE], guard, tuple(state_arrays(model)))
    restore_exact(model, saved)
    for y in TRAIN:
        result = population_score(
            model, packs[y]["values"], labels[y], opened[y], gradients=True
        )
        need(
            result == parent["initial"]["years"][str(y)],
            "EXACT_RESTORED_GRADIENT_AND_FORWARD",
        )
    bookend(model, saved)
    print("COLD_EXACT", counts.tolist(), flush=True)
    return model, saved


def score_first(pack, labels, signals):
    # At +5 the reference is only being established. Never use the previous target to filter.
    end = labels["risk_end_lead"]
    hit = labels["event_lead"]
    outcome = labels["outcome"]
    last = pack["current_sign"] - 1
    rows = []
    for j in range(1, base.H):
        observed = (hit > 0) & (hit <= j + 1)
        up = observed & (outcome == 1)
        down = observed & (outcome == 2)
        same = observed & (outcome == 3)
        no = (~observed) & (end >= j + 1)
        unknown = (~observed) & ~no
        truth = up.astype(np.int8) - down
        axis = (up | down) & (abs(last) == 1)
        sign = signals[:, j]
        need(
            (sum(v.astype(int) for v in (up, down, same, no, unknown)) == 1).all(),
            "FIRST_PARTITION",
        )
        counts = dict(
            up=up,
            down=down,
            same_bar=same,
            remaining=no,
            unknown=unknown,
            known_side=up | down,
            common=axis,
            A=(sign == truth) & axis,
            last=(last == truth) & axis,
            LONG=up & axis,
            A_zero=(sign == 0) & axis,
        )
        rows.append(
            dict(
                minutes=base.HORIZONS[j], **{k: int(v.sum()) for k, v in counts.items()}
            )
        )
    total = {
        k: sum(r[k] for r in rows) for k in ("common", "A", "last", "LONG", "A_zero")
    }
    return dict(
        by_lead=rows,
        totals=total,
        wins_both=sum(r["A"] > max(r["LONG"], r["last"]) for r in rows),
    )


@torch.no_grad()
def restore_measure(p, guard):
    reset()
    model, saved = restore_train(p, guard)
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = base.raw_owner.load_tape(p)
    guard["active_inputs"] = []
    old = read(p["frozen_result"])["years"]
    packs = {y: bind_pack(p, guard, y) for y in DEV}
    results = {}
    for year, pack, prices, signals, votes in gates.verified_forecasts(
        p, guard, old, packs
    ):
        cutoff = base.year_bounds(year)[2]
        parity = verify_original(tape, pack, cutoff)
        z = first.competing_passage(tape, pack, cutoff, delay=1)
        initial = population_score(
            model, pack["values"], z, clock(pack["issue_ns"]), gradients=False
        )
        compare = score_first(pack, z, signals["A"])
        results[str(year)] = dict(
            coverage=ledger_report(z),
            original_parity_rows=parity,
            initial=initial,
            old_A=compare,
        )
        print("REANCHORED", year, compare["totals"], flush=True)
        del prices, votes, signals
    bookend(model, saved)
    return dict(
        years=results,
        specification=design(),
        independent_restore_exact=True,
        model_weights_unchanged=True,
        optimizer_updates=0,
        test_data_used=False,
        scaling_authorized=False,
        training_authorized=False,
        economic_edge_proven=False,
    )


def shared_plan(parent, cold):
    """Inherit the exact TRAIN ledger only. No DEV or legacy weight inputs."""
    name, prev = (SHARED_COLD, SHARED) if cold else (SHARED, RESTORE)
    p = gates.session.admission(name, parent, prev)
    prev_plan = read(p["parent_plan"])
    previous = read(p["parent_result"])
    restored = read(prev_plan["parent_plan"]) if cold else prev_plan
    restored_result = read(prev_plan["parent_result"]) if cold else previous
    warm_ref = restored["parent_result"]
    warm = read(warm_ref)
    warm_plan = read(restored["parent_plan"])
    need(
        restored["name"] == RESTORE
        and restored_result["independent_restore_exact"]
        and restored_result["plan"]
        == (prev_plan["parent_plan"] if cold else p["parent_plan"])
        and warm_plan["name"] == INITIAL
        and warm_plan["parent_terminal"] == PARENT
        and warm["plan"] == restored["parent_plan"]
        and warm["specification"] == design()
        and p["statistics"] == warm_plan["statistics"]
        and p["data_result"] == warm_plan["data_result"]
        and not warm["dev_scored"]
        and warm["initial"]["leads_with_exposure"] < base.H - 1,
        "SPARSE_TRAIN_EVIDENCE",
    )
    inputs = {str(y): warm_plan["inputs"][str(y)] for y in TRAIN}
    for key in TARGETS:
        inputs[key] = warm["outputs"][key]["arrays"]
        host.typed(inputs[key], host.EVIDENCE / INITIAL / key)
    need(all(restored["inputs"][k] == b for k, b in inputs.items()), "REUSED_LABELS")
    spec = {
        **design(),
        "function": risk.SHARED_FUNCTION,
        "time_basis": "[1/j, 1-1/j] at j=1..287 exact five-minute slots since reference",
        "use": "Unobserved late hazards are extrapolation only. No per-lead parameters or tuning.",
    }
    spec.pop("contract_sha256")
    spec = base.path_targets._seal(spec)
    if cold:
        need(
            prev_plan["name"] == SHARED
            and prev_plan["specification"] == spec
            and previous["specification"] == spec
            and previous["initial_readback"]
            and previous["plan"] == p["parent_plan"]
            and prev_plan["inputs"] == inputs,
            "SHARED_BASELINE",
        )
        inputs[SHARED_STATE] = previous["outputs"][SHARED_STATE]["arrays"]
        host.typed(inputs[SHARED_STATE], host.EVIDENCE / SHARED / SHARED_STATE)
    p.update(
        inputs=inputs,
        years=list(TRAIN),
        specification=spec,
        output_names=[] if cold else [SHARED_STATE],
        original_result=warm_ref,
        evidence=[
            restored["parent_plan"],
            warm_ref,
            restored["parent_terminal"],
            restored["parent_final"],
        ],
        question="Can two shared residuals receive TRAIN gradient for every coefficient while exactly preserving initial probabilities and losses?",
        resources="CPU 12G/512M. Reuse protected annual ledgers. Estimate 60-240 seconds.",
        stop="Stop on any data, contact, closed step, score, RNG or restored state mismatch. No DEV, TEST, optimizer or threshold selection.",
    )
    return p


def _closed_passage(policy, name, parent):
    lane = policy[name.lower()]
    terminal = read(lane["terminal"], host.EVIDENCE / name / "TERMINAL.json")
    need(
        terminal["status"] == "COMPLETE"
        and terminal["exit_code"] == 0
        and terminal["test_data_used"] is False
        and terminal["source_unchanged"] is True
        and terminal["result"] == lane["result"]
        and terminal["plan"] == lane["plan"]
        and terminal["remaining_invocations"] == lane["remaining_invocations"] == 0
        and lane["execution_authorized"] is lane["relaunch_allowed"] is False,
        "CLOSED_RESTORE",
    )
    plan = read(lane["plan"], host.EVIDENCE / (name + "_PLAN.json"))
    result = read(lane["result"], host.EVIDENCE / name / "RESULT.json")
    need(
        plan["name"] == name
        and all(
            plan["parent_" + k] == parent[k] for k in ("plan", "terminal", "result")
        )
        and result["plan"] == lane["plan"]
        and result["specification"] == plan["specification"]
        and result["optimizer_updates"] == 0
        and result["model_weights_unchanged"] is True
        and result["training_authorized"] is result["test_data_used"] is False,
        "PASSAGE_LINEAGE",
    )
    return plan, result


def _reference_year(score, logits, side):
    """Reconcile open risk events with cumulative observations, including closed slots."""
    steps = np.asarray(score["by_lead"])
    cumulative = np.asarray(score["cumulative_n_nll_brier_sums"])
    rows = score["rows"]
    need(
        steps.shape == (base.H - 1, risk.K)
        and steps.dtype.kind in "iu"
        and (steps >= 0).all()
        and steps.sum(0).tolist() == score["counts"]
        and cumulative.shape == (base.H - 1, 3)
        and np.isfinite(cumulative).all()
        and (cumulative >= 0).all()
        and np.all(cumulative[:, 0] == np.floor(cumulative[:, 0]))
        and np.all(cumulative[:, 0] <= rows)
        and np.all(np.diff(cumulative[:, 0]) <= 0),
        "REFERENCE_SUPPORT",
    )
    expected = prior_loss_sum(torch.from_numpy(steps), logits)
    need(
        np.isclose(score["prefix_nll_sum"], float(expected), rtol=1e-11, atol=1e-7)
        and score["prefix_nll_per_issue"] == score["prefix_nll_sum"] / rows,
        "REFERENCE_PRIOR",
    )
    hits = steps[:, 1:].cumsum(0)
    remaining = cumulative[:, 0] - hits.sum(1)
    need(np.all(remaining >= steps[:, 0]), "REFERENCE_REMAINING")
    if side is None:
        return
    need(len(side) == base.H - 1, "REFERENCE_LEADS")
    for j, r in enumerate(side):
        up, down, same = hits[j]
        need(
            r["minutes"] == base.HORIZONS[j + 1]
            and [r["up"], r["down"], r["same_bar"]] == [up, down, same]
            and r["known_side"] == up + down
            and r["remaining"] == remaining[j]
            and r["unknown"] == rows - cumulative[j, 0]
            and 0 <= r["common"] <= r["known_side"]
            and 0 <= r["LONG"] <= min(up, r["common"])
            and r["common"] - r["LONG"] <= down
            and 0 <= r["last"] <= r["common"],
            "REFERENCE_SIDE",
        )


def _reference_basis(policy, p, data, origin, warm, cold, ledger):
    # DEV was scored by the original zero-residual head. Only its fixed law
    # transfers, never its weights or an assertion of a new shared DEV run.
    plan, restored = _closed_passage(policy, RESTORE, policy[INITIAL.lower()])
    prior = risk.pooled_prior(ledger.sum(0))
    logits = prior.log().float()
    state = warm["outputs"][SHARED_STATE]
    need(
        plan["years"] == list(DEV)
        and set(restored["years"]) == {str(y) for y in DEV}
        and plan["parent_result"] == p["original_result"]
        and plan["data_result"] == p["data_result"]
        and plan["specification"] == origin["specification"] == design()
        and all(
            p["specification"][k] == v
            for k, v in plan["specification"].items()
            if k not in ("contract_sha256", "function")
        )
        and restored["independent_restore_exact"] is True
        and warm["identical_initial_predictions"] is True
        and warm["initial_readback"] is True
        and state["arrays"] == p["inputs"][SHARED_STATE]
        and prior.tolist() == origin["initial"]["prior_f64"]
        and logits.tolist() == origin["initial"]["logits_f32"]
        and hashlib.sha256(logits.numpy().tobytes()).hexdigest()
        == state["array_headers"]["model_readout__base_logits"]["sha256"],
        "REFERENCE_INITIAL",
    )
    evaluation = {}
    for year in TRAIN + DEV:
        key = str(year)
        cohort = data["years"][key]
        axis = cohort["axis"]
        side = None
        if year in TRAIN:
            score = cold["years"][key]
            original = origin["initial"]["years"][key]
            need(
                all(
                    score[k] == v for k, v in original.items() if k != "gradient_sha256"
                ),
                "REFERENCE_TRAIN",
            )
        else:
            report = restored["years"][key]
            score, side = report["initial"], report["old_A"]["by_lead"]
            lo, hi, cutoff = base.year_bounds(year)
            need(
                isinstance(side, list)
                and cohort["archive"]["arrays"] == plan["inputs"][key]
                and all(
                    cohort["archive"]["array_headers"][k]["sha256"]
                    == axis[k + "_sha256"]
                    for k in ("issue_ns", "source_rows")
                )
                and cohort["bounds"] == [lo, hi, cutoff]
                and base.FIT_END <= lo <= axis["first_issue_ns"]
                and axis["last_target_maturity_ns"] < cutoff <= first.hit.TEST_START_NS
                and score["rows"] == axis["rows"] == report["coverage"]["rows"],
                "REFERENCE_DEV_AXIS",
            )
        _reference_year(score, logits, side)
        evaluation[key] = dict(
            axis=axis,
            risk=score["by_lead"],
            observed=[r[0] for r in score["cumulative_n_nll_brier_sums"]],
            common=[r["common"] for r in side] if side is not None else None,
        )
    sha = event.hit.source._sha
    common = sha(
        dict(
            years=evaluation, specification=plan["specification"], data=p["data_result"]
        )
    )
    return dict(
        common_evaluation_sha256=common,
        # The sealed reports bind every score sum and side count. No averaging across leads.
        reference_scores_sha256=sha(
            dict(
                evaluation=common,
                shared_initial=p["parent_result"],
                fixed_prior_and_sides=policy[RESTORE.lower()]["result"],
            )
        ),
    )


def matched_train_basis():
    """Metadata only. Bind the TRAIN cohort and separate frozen evaluation references."""
    policy = read(gates.ref(host.POLICY))
    lane = policy[SHARED_COLD.lower()]
    current = policy["current_work"]["direction_low_adverse_work"][
        "latest_first_passage_shared_restore"
    ]
    need(
        current["result"] == lane["result"] and current["terminal"] == lane["terminal"],
        "CLOSED_RESTORE",
    )
    p, cold = _closed_passage(policy, SHARED_COLD, policy[SHARED.lower()])
    shared, warm = _closed_passage(policy, SHARED, policy[RESTORE.lower()])
    need(
        p["original_result"]
        == shared["original_result"]
        == policy[INITIAL.lower()]["result"]
        and p["years"] == list(TRAIN)
        and set(cold["years"]) == {str(y) for y in TRAIN}
        and p["timeframes"] == list(base.TIMEFRAMES)
        and p["horizons"] == list(base.HORIZONS)
        and p["specification"]["weekly"] == design()["weekly"]
        and cold["independent_restore_exact"] is True
        and cold["years"] == warm["years"]
        and cold["coverage"] == warm["coverage"]
        and cold["specification"] == warm["specification"] == p["specification"]
        and p["specification"]["function"] == risk.SHARED_FUNCTION
        and p["specification"]["batch_rows"] == B,
        "MATCHED_RESTORE",
    )
    initial_plan_record, origin = _closed_passage(
        policy, INITIAL, policy[paired.NAME.lower()]
    )
    need(
        initial_plan_record["parent_terminal"] == PARENT
        and initial_plan_record["data_result"]
        == shared["data_result"]
        == p["data_result"]
        and origin["dev_scored"] is False,
        "PASSAGE_ORIGIN",
    )
    data = read(p["data_result"])
    axes, counts, targets = [], [], []
    for year, name in zip(TRAIN, TARGETS, strict=True):
        key = str(year)
        cohort = data["years"][key]
        axis, archive = cohort["axis"], cohort["archive"]
        label = origin["outputs"][name]
        source = origin["train"][key]["source"]
        score = cold["years"][key]
        rows = axis["rows"]
        need(
            cohort["bounds"] == list(base.year_bounds(year))
            and axis["last_target_maturity_ns"] < base.FIT_END
            and source["compact_bit_exact"] is True
            and axis == source["shared_axis"]
            and archive["arrays"] == p["inputs"][key]
            and label["arrays"] == p["inputs"][name]
            and rows == source["rows"] == score["rows"]
            and score["tail"] == rows % B
            and score["batches"]
            == score["head_contact_batches"]
            == sum(1 for _ in batches(rows)),
            "MATCHED_PARTITION",
        )
        for field in ("issue_ns", "source_rows"):
            header = label["array_headers"][field]
            need(
                header == archive["array_headers"][field]
                and header["sha256"] == axis[field + "_sha256"]
                and header["shape"] == [rows],
                "MATCHED_AXIS",
            )
        axes.append(axis)
        counts.append(score["by_lead"])
        targets.append(label["arrays"]["sha256"])
    ledger = torch.tensor(counts, dtype=torch.int64).sum(0)
    need(
        ledger.tolist() == origin["initial"]["by_lead"]
        and risk.shared_time_support(ledger) == cold["coverage"],
        "MATCHED_RISK",
    )
    sha = event.hit.source._sha
    return dict(
        fit_lower_ns=base.year_bounds(TRAIN[0])[0],
        fit_cutoff_ns=base.FIT_END,
        fit_rows=sum(x["rows"] for x in axes),
        rows_per_partition=[x["rows"] for x in axes],
        batch_rows=B,
        # Every batch had a nonzero head gradient, so none had empty support.
        skipped_unsupported_batches=[],
        issue_ns_sha256=sha([x["issue_ns_sha256"] for x in axes]),
        source_rows_sha256=sha([x["source_rows_sha256"] for x in axes]),
        visit_axis_sha256=sha(dict(axes=axes, batch_rows=B)),
        target_sha256=sha(targets),
        target_support_sha256=sha(counts),
        calendar_sha256=p["specification"]["weekly"],
        seed=p["specification"]["seed"],
        compact_initial_receipt_sha256=p["parent_result"]["sha256"],
        **_reference_basis(policy, p, data, origin, warm, cold, ledger),
    )


def matched_train_masks(basis):
    """Bind the ordered control masks, even if both arms quote the same wrong digest."""
    policy = read(gates.ref(host.POLICY))
    lane = policy[SCALE.lower()]
    terminal = read(lane["terminal"], host.EVIDENCE / SCALE / "TERMINAL.json")
    plan = read(lane["plan"], host.EVIDENCE / (SCALE + "_PLAN.json"))
    result = read(lane["result"], host.EVIDENCE / SCALE / "RESULT.json")
    need(
        terminal["status"] == "COMPLETE"
        and terminal["exit_code"] == 0
        and terminal["remaining_invocations"] == lane["remaining_invocations"] == 0
        and lane["execution_authorized"] is lane["relaunch_allowed"] is False
        and terminal["source_unchanged"] is result["source_unchanged"] is True
        and terminal["test_data_used"]
        is result["test_data_used"]
        is result["dev_scored"]
        is False
        and result["optimizer_updates"] == 0
        and terminal["result"] == lane["result"]
        and terminal["plan"] == lane["plan"] == result["plan"]
        and plan["parent_terminal"] == policy[SHARED_COLD.lower()]["terminal"]
        and plan["name"] == SCALE
        and plan["years"] == list(TRAIN)
        and plan["basis"] == basis
        and plan["specification"] == result["specification"]
        and plan["specification"]["control"] == design(),
        "ORDERED_MASK_SCOPE",
    )
    controls = [result["years"][str(y)]["control"] for y in TRAIN]
    hashes = [v["row_masks_sha256"] for v in controls]
    sha = event.hit.source._sha
    need(
        all(event._sha256(v) for v in hashes)
        and [v["rows"] for v in controls] == basis["rows_per_partition"]
        and sha([v["by_lead"] for v in controls]) == basis["target_support_sha256"],
        "ORDERED_MASK_SUPPORT",
    )
    return sha(dict(visit_axis=basis["visit_axis_sha256"], yearly_masks=hashes))


def sequence_initial_receipt(basis, masks):
    """The twelve-row probe cannot stand in for the full frozen comparison."""
    name = "M5_FIRST_PASSAGE_SEQUENCE_FORWARD_20261219_001"
    policy = read(host.file_ref(host.POLICY))
    lane = policy[name.lower()]
    root = host.EVIDENCE / name
    need(
        lane["terminal"]["sha256"]
        == "c3d045ba4389fec67435d662be4361c31056800e6e382c41a6bfc1a2665492b8"
        and lane["state"] == "COMPLETE_CONSUMED"
        and lane["remaining_invocations"] == 0
        and lane["execution_authorized"] is lane["relaunch_allowed"] is False,
        "FULL_SEQUENCE_CLOSED",
    )
    terminal = read(lane["terminal"], root / "TERMINAL.json")
    plan = read(lane["plan"], host.EVIDENCE / (name + "_PLAN.json"))
    report = read(lane["result"], root / "RESULT.json")
    compact = read(plan["compact_result"])
    need(
        terminal["status"] == "COMPLETE"
        and terminal["exit_code"] == 0
        and terminal["plan"] == report["plan"] == lane["plan"]
        and terminal["result"] == lane["result"]
        and terminal["claim"] == report["claim"] == lane["claim"]
        and terminal["test_data_used"]
        is report["test_data_used"]
        is report["dev_scored"]
        is False
        and report["optimizer_updates"] == 0
        and report["model_weights_unchanged"] is True
        and report["full_train_forward"]
        is report["identical_initial_predictions"]
        is True
        and plan["basis"] == basis
        and plan["train_masks"] == report["train_row_masks_sha256"] == masks
        and plan["compact_result"] == policy[SHARED_COLD.lower()]["result"]
        and set(report["years"]) == set(map(str, TRAIN))
        and all(
            all(
                score[k] == compact["years"][y][k]
                for k in (
                    "sha256",
                    "rows",
                    "tail",
                    "batches",
                    "prefix_nll_sum",
                    "prefix_nll_per_issue",
                )
            )
            for y, score in report["years"].items()
        ),
        "FULL_SEQUENCE_REFERENCE",
    )
    return lane["result"]["sha256"]


def matched_passage_evidence(compact, sequence):
    """Check authenticated arm metadata against the restored cohort, then each other."""
    basis = matched_train_basis()
    masks = matched_train_masks(basis)
    need(
        sequence.get("initial_receipt_sha256")
        == sequence_initial_receipt(basis, masks),
        "UNBOUND_SEQUENCE_INITIAL",
    )
    basis["train_row_masks_sha256"] = masks
    need(
        compact.get("initial_receipt_sha256")
        == basis.pop("compact_initial_receipt_sha256"),
        "UNBOUND_COMPACT_INITIAL",
    )
    for arm in (compact, sequence):
        need(
            all(arm.get(k) == v for k, v in basis.items()),
            "UNBOUND_PASSAGE_COHORT",
        )
    return event.matched_evidence(compact, sequence)


def shared_measure(p, guard):
    reset()
    cold = p["name"] == SHARED_COLD
    reference = read(p["original_result"])
    packs = {}
    labels = read_targets(p, guard, packs)
    opened = {y: clock(packs[y]["issue_ns"]) for y in TRAIN}
    counts = sum(risk.exposure_counts(*tensors(labels[y]), opened[y]) for y in TRAIN)
    norm, support = norm_inputs(p, packs)
    old = reference["initial"]
    need(
        counts.tolist() == old["counts"] and support == reference["corrected_support"],
        "SAME_TRAIN",
    )
    ledger = torch.tensor(old["by_lead"], dtype=torch.int64)
    coverage = risk.shared_time_support(ledger)
    torch.manual_seed(base.SEED)
    model = CompactPassage(norm, counts, shared_time=True).eval()
    before = state_arrays(model)
    rng = torch.get_rng_state().numpy().copy()
    arrays = {**before, "rng": rng}
    outputs = {}
    if cold:
        stored = load_named(p["inputs"][SHARED_STATE], guard, tuple(arrays))
        need(np.array_equal(stored.pop("rng"), rng), "FACTORY_RNG")
        restore_exact(model, stored)
    reports = {}
    for y in TRAIN:
        report = population_score(
            model, packs[y]["values"], labels[y], opened[y], gradients=True
        )
        original = old["years"][str(y)]
        need(
            {k: report[k] for k in original if k != "gradient_sha256"}
            == {k: v for k, v in original.items() if k != "gradient_sha256"},
            "SAME_INITIAL_FORECAST",
        )
        need(
            report["active_readout_parameters"]
            == report["readout_parameters"]
            == 2 * risk.K * (1 + base.HIDDEN),
            "ALL_SHARED_GRADIENTS",
        )
        reports[str(y)] = report
        print(
            "SHARED_RESTORE" if cold else "SHARED_INITIAL",
            y,
            report["rows"],
            report["active_readout_parameters"],
            flush=True,
        )
    bookend(model, before)
    need(np.array_equal(torch.get_rng_state().numpy(), rng), "RNG_UNCHANGED")
    if cold:
        old_run = read(p["parent_result"])
        need(
            reports == old_run["years"] and coverage == old_run["coverage"],
            "COLD_GRADIENTS",
        )
    else:
        outputs[SHARED_STATE] = save(p, SHARED_STATE, arrays)
        saved = base.previous.prior.load(outputs[SHARED_STATE]["arrays"], tuple(arrays))
        need(np.array_equal(saved.pop("rng"), rng), "SAVED_RNG")
        restore_exact(model, saved)
    return dict(
        outputs=outputs,
        specification=p["specification"],
        years=reports,
        coverage=coverage,
        initial_readback=True,
        identical_initial_predictions=True,
        independent_restore_exact=cold,
        optimizer_updates=0,
        model_weights_unchanged=True,
        training_authorized=False,
        scaling_authorized=False,
        test_data_used=False,
        dev_scored=False,
        economic_edge_proven=False,
    )


SCALE = "M5_FIRST_PASSAGE_SCALE_20261219_001"
BANDS = (5, 15, 30, 60, 240, 720, 1440)


def scale_plan(parent):
    p = gates.session.admission(SCALE, parent, SHARED_COLD)
    policy = read(gates.ref(host.POLICY))
    initial = policy[INITIAL.lower()]["plan"]
    original, restored = read(initial), read(p["parent_plan"])
    basis = matched_train_basis()
    need(
        original["data_result"] == restored["data_result"] == p["data_result"]
        and original["specification"] == design()
        and list(base.TIMEFRAMES) == p["timeframes"]
        and list(base.HORIZONS) == p["horizons"],
        "SCALE_LINEAGE",
    )
    inputs = {
        k: restored["inputs"][k]
        for y, name in zip(TRAIN, TARGETS, strict=True)
        for k in (str(y), name)
    }
    raw = {k: original["inputs"][k] for k in ("raw_tape", "raw_plan", "raw_result")}
    p.update(
        inputs={**inputs, **raw},
        years=list(TRAIN),
        basis=basis,
        evidence=[
            initial,
            restored["original_result"],
            raw["raw_plan"],
            raw["raw_result"],
        ],
        specification=dict(
            control=design(),
            alternative="One Wilder ATR14 per closed native TF at issue, common +5 anchor",
            bands_right_inclusive=list(BANDS),
            cutoff=base.FIT_END,
            training_authorized=False,
            TEST_authorized=False,
        ),
        question="Can first passage retain late direct support on longer native scales? Count new hits, at-risk rows, censoring and pre-hit adverse bounds. No fitted selection.",
        stop="Fail closed on baseline mismatch, cutoff, weekly clock or row errors. No DEV payload, model, tuning, threshold selection or trading.",
        resources="12 GiB CPU producer, 512 MiB swap, one numerical thread. Four annual archives and five TF passes, estimated 60-360 seconds from prior 107 s replay.",
    )
    return p


def passage_masks(pack, z, opened):
    """Hash ordered membership, not only counts. Input already bound to both source axes."""
    end, outcome = tensors(z)
    side = np.isin(z["outcome"], (1, 2))
    last = pack["current_sign"] - 1
    common = side & (np.abs(last) == 1)
    counts = np.zeros((base.H - 1, risk.K), dtype=np.int64)
    sha = hashlib.sha256()
    leads = np.arange(2, base.H + 1)
    for sl in batches(len(end)):
        use, truth = risk._observed(end[sl], outcome[sl], opened[sl])
        mask = use.numpy()
        for k in range(risk.K):
            counts[:, k] += np.sum(mask & (truth.numpy() == k), axis=0)
        occurred = (z["outcome"][sl, None] > 0) & (
            leads >= z["risk_end_lead"][sl, None]
        )
        observed = occurred | (leads <= z["risk_end_lead"][sl, None])
        for part in (
            mask,
            observed,
            occurred & side[sl, None],
            occurred & common[sl, None],
        ):
            sha.update(np.packbits(part, axis=1, bitorder="little").tobytes())
    need(counts[:, 1:].sum() == (z["outcome"] > 0).sum(), "EXACT_HITS")
    return sha.hexdigest(), counts


def scale_summary(pack, z, opened):
    digest, counts = passage_masks(pack, z, opened)
    report = ledger_report(z)
    hit = z["event_lead"]
    code = z["outcome"]
    unique = (code == 1) | (code == 2)
    adverse = z["risk_mark_atr"][unique, code[unique] - 1]
    need(
        np.isfinite(adverse).all()
        and np.all(adverse[:, 0] >= 0)
        and np.all(adverse[:, 1] >= adverse[:, 0]),
        "ADVERSE_ORDER",
    )
    bands = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True):
        a = counts[lo // 5 - 1 : hi // 5 - 1]
        take = (hit > lo // 5) & (hit <= hi // 5)
        lower, upper = adverse[take[unique]].sum(0)
        bands.append(
            dict(
                through_minutes=hi,
                risk_cells=int(a.sum()),
                direct_steps=int((a.sum(1) > 0).sum()),
                up=int(a[:, 1].sum()),
                down=int(a[:, 2].sum()),
                same_bar=int(a[:, 3].sum()),
                pre_adverse_atr_lower_sum=float(lower),
                pre_adverse_atr_upper_sum=float(upper),
                cumulative_unknown=int(
                    ((code < 0) & (z["risk_end_lead"] < hi // 5)).sum()
                ),
            )
        )
    need(
        all(sum(b[k] for b in bands) == report[k] for k in ("up", "down", "same_bar"))
        and bands[-1]["cumulative_unknown"] == report["censored"],
        "FULL_DOMAIN",
    )
    return dict(
        **report,
        bands=bands,
        by_lead=counts.tolist(),
        row_masks_sha256=digest,
        unsupported_atr=int((~np.isfinite(z["atr_asof"]) | (z["atr_asof"] <= 0)).sum()),
    )


def scale_measure(p, guard):
    reset()
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = source._dynamic_train_prefix(base.raw_owner.load_tape(p), base.FIT_END)
    guard["active_inputs"] = []
    reference = read(p["parent_result"])["years"]
    reports = {}
    for year, name in zip(TRAIN, TARGETS, strict=True):
        key = str(year)
        pack = bind_pack(p, guard, year)
        del pack["values"], pack["target_bps"]
        opened = clock(pack["issue_ns"])
        old = first.competing_passage(tape, pack, base.FIT_END, delay=1)
        saved = load_named(p["inputs"][name], guard, ("issue_ns", "source_rows", *old))
        need(
            all(
                np.array_equal(saved[k], v, equal_nan=True)
                for k, v in {
                    **old,
                    "issue_ns": pack["issue_ns"],
                    "source_rows": pack["source_rows"],
                }.items()
            ),
            "CONTROL_LEDGER",
        )
        control = scale_summary(pack, old, opened)
        need(control["by_lead"] == reference[key]["by_lead"], "CONTROL_SUPPORT")
        row = {"control": control}
        for tf in base.TIMEFRAMES:
            z = first.competing_passage(
                tape, pack, base.FIT_END, delay=1, unit_atr_tf=tf
            )
            need(np.array_equal(z["anchor_known"], old["anchor_known"]), "SAME_ANCHOR")
            if tf == "M5":
                need(
                    np.array_equal(z["atr_asof"], old["atr_asof"], equal_nan=True)
                    and np.all(
                        (z["event_lead"] == 0)
                        | (
                            (old["event_lead"] > 0)
                            & (old["event_lead"] <= z["event_lead"])
                        )
                    ),
                    "NESTED_UNIT",
                )
            row[tf] = scale_summary(pack, z, opened)
        reports[key] = row
        print("SCALE", year, {k: v["censored"] for k, v in row.items()}, flush=True)
    return dict(
        years=reports,
        specification=p["specification"],
        optimizer_updates=0,
        training_authorized=False,
        test_data_used=False,
        dev_scored=False,
        economic_edge_proven=False,
        scaling_authorized=False,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "scale":
        del sys.argv[1]
        parent = read(host.file_ref(host.POLICY))[SHARED_COLD.lower()]["terminal"]
        host.typed(parent, host.EVIDENCE / SHARED_COLD / "TERMINAL.json")
        diag.execute(SCALE, parent, lambda: scale_plan(parent), scale_measure, FIREWALL)
    elif len(sys.argv) == 3 and sys.argv[1] in ("shared", "shared_restore"):
        cold = sys.argv.pop(1) == "shared_restore"
        prev = SHARED if cold else RESTORE
        parent = read(host.file_ref(host.POLICY))[prev.lower()]["terminal"]
        host.typed(parent, host.EVIDENCE / prev / "TERMINAL.json")
        diag.execute(
            SHARED_COLD if cold else SHARED,
            parent,
            lambda: shared_plan(parent, cold),
            shared_measure,
            FIREWALL,
        )
    elif len(sys.argv) == 3 and sys.argv[1] == "restore":
        del sys.argv[1]
        parent = read(host.file_ref(host.POLICY))[INITIAL.lower()]["terminal"]
        host.typed(parent, host.EVIDENCE / INITIAL / "TERMINAL.json")
        diag.execute(
            RESTORE, parent, lambda: restore_plan(parent), restore_measure, FIREWALL
        )
    else:
        diag.execute(INITIAL, PARENT, initial_plan, initial_measure, FIREWALL)
