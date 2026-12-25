"""Chronological frozen TRAIN prefixes for the six-outcome readout.

The existing CLOCK_HEAD files are the only score representations. Each prefix
uses its own later boundary's already frozen model, including its normalization.
"""

from pathlib import Path

import numpy as np
import torch

from gx1.audit import native_m5_hybrid_data_v1 as data
from gx1.audit import native_m5_passage_donors_v1 as donors
from gx1.audit import native_m5_post_hit_clock_grad_v1 as clock
from gx1.audit import native_m5_post_hit_h1_t75_equal_probe_v1 as probe
from gx1.audit import native_m5_post_hit_h1_t75_equal_paths_v1 as paths
from gx1.audit import native_m5_post_hit_indicator_inputs_v1 as indicator
from gx1.features.micro_structure_v1 import mask_normalized_range_numpy

a, w, h, read, need = clock.a, clock.w, clock.h, clock.read, clock.need
pair, cuda, check = clock.pair, clock.cuda, clock.scored.check
warm, decade = pair.init.warm, pair.init.decade
NAME = "M5_FIRST_PASSAGE_POST_HIT_HYBRID_T_20261225_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    pair.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
REFERENCE = dict(path=str(clock.ROOT / "TERMINAL.json"),
                 sha256="ea3afab10abda69975903dcb16656559f6a2dd798b154ccc78a41d02664fa1b2")
YEARS, KEYS = clock.YEARS, clock.KEYS
FILES = tuple(f"HYBRID_T_{y}.npz" for y in YEARS)
# Number of earlier mature rows and training steps. The last model trained
# in annual batches, not an uninterrupted sweep of the concatenated prefix.
PREFIX = {"2022": (70590, 276), "2023": (141736, 554), "2024": (212420, 831)}
CALLS = sum((n + a.B - 1) // a.B + 6 for n, _ in PREFIX.values())


def protocol():
    return dict(
        scope="HYBRID_T 001. Frozen F22R, F23R and F24R on their own complete mature TRAIN prefixes. No refit or validation labels.",
        source="CLOCK_GRAD 002 recent final states. Keep all five clocks, eight specialist families and four closed native D1 inputs. Only entry_q_timeframe_hidden[:,0,:] goes to the new readout.",
        output="Prefix rows, UTC ns, 128 FP32 coordinates and the original +5 to +60 close probabilities in equal/higher/lower order. CLOCK_HEAD is reused for later scores. These old probabilities are not first-touch probabilities.",
        audit="Match raw geometry and ATR, as-of clocks, annual normalization and mask ownership. Replay first, middle and final score batches at original geometry. Compare a single issue padded to 256. Exchange 14 real earlier donor routes on three rows. Check input and family contact by one +60 logit gradient per model at microbatch 32.",
        stop="Any mismatch blocks use. No optimizer, tuning, DEV, TEST or trading. Only sensitivity and exact historical replay are tested, never incremental predictive value.",
        estimate="1678 forwards. CLOCK_GRAD 002 took 521.65 s for 832 calls. About 1052 s before additional readback. Keep the existing 2370 s guard.",
        years=list(YEARS), columns=list(KEYS), prefix_rows={y: n for y, (n, _) in PREFIX.items()},
        batch=a.B, micro=w.MICRO, native_forwards=CALLS, gradient_calls=len(YEARS),
    )


def check_prefix(y, axis, score, population):
    cut = warm.cut_ns(int(y))
    need(
        axis["rows"] == population["issue_rows"] == population["context_rows"] == PREFIX[y][0]
        and axis["first_source_row"] == decade.PRIOR
        and axis["first_issue_ns"] == population["first_issue_ns"]
        and axis["last_issue_ns"] == population["last_issue_ns"]
        and axis["last_issue_ns"] + decade.DAY == axis["last_target_maturity_ns"]
        < cut == population["cutoff_ns"] <= score["first_issue_ns"]
        and axis["last_source_row"] + axis["excluded_tail"] + 1 == score["first_source_row"]
        and axis["issue_ns_sha256"] == population["selected_issue_ns_sha256"]
        and axis["source_rows_sha256"] == population["selected_source_rows_sha256"]
        and score["last_target_maturity_ns"] < warm.cut_ns(int(y) + 1),
        "HYBRID_T_PREFIX:" + y,
    )


def bindings(policy):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    ev = goal["evidence"]
    cache = check.closed(policy, clock.NAME, REFERENCE)
    terminal = ev["post_hit_hybrid_data"]["terminal"]
    parent = Path(terminal["path"]).parent.name
    src = check.closed(policy, parent, terminal)
    p, out = read(cache["plan"]), read(cache["result"])
    ledger = read(src["result"])
    need(
        cache["result"] == ev["post_hit_clock_grad"]["result"]
        == goal["direction_program"]["decade"]["clock_grad_evidence"]
        and src["result"] == ev["post_hit_hybrid_data"]["result"]
        and ledger["plan"] == src["plan"] and ledger["claim"] == src["claim"] and ledger["source_unchanged"]
        and ledger["decision"] == {"status": "TARGET_ONLY"}
        and ledger["audit"]["rows"] == decade.STOP - decade.PRIOR
        and not any(ledger[k] for k in ("test_data_used", "training_authorized", "optimizer_updates",
                                       "model_forwards", "dev_scored", "selection", "scaling_authorized"))
        and out["plan"] == cache["plan"] and out["source_unchanged"] and clock.check_result(out, p)
        and p["execution"]["guard_limits"] == cuda.GUARD_LIMITS
        and p["inputs"]["archive"] == read(p["snapshot"])["archive"]
        and (a.B, w.MICRO, clock.AT, CALLS) == (256, 32, 11, 1678),
        "HYBRID_T_SOURCE",
    )
    evidence = [p["snapshot"]]
    for lane, name in ((cache, clock.NAME), (src, parent)):
        clock.diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=name)
        evidence.extend(lane[k] for k in ("terminal", "plan", "result", "final_archive"))
    inputs = {"archive": p["inputs"]["archive"], data.FILE: ledger["outputs"][data.FILE]["arrays"]}
    train_axes, lineage = {}, {}
    profile = donors._layout()[0]
    for y, file in zip(PREFIX, clock.FILES, strict=True):
        row = p["folds"][y]
        fold = read(row["plan"])
        arm = fold["arms"]["recent"]
        fit, final = read(arm["plan"]), read(arm["result"])
        key = arm["key"]
        axis = train_axes[y] = fit["chronology"][y]["recent"]
        record = read(fit["starts"])["starts"][key]
        binding = record["input_binding"]
        check_prefix(y, axis, row["axis"], record["population"])
        prefix = ledger["audit"]["prefixes"][y]
        need(prefix["rows"] == axis["rows"] and prefix["excluded_tail"] == axis["excluded_tail"]
             and prefix["last_day_mature_ns"] == axis["last_target_maturity_ns"]
             and ledger["audit"]["annual"][y]["rows"] == row["axis"]["rows"], "HYBRID_T_LEDGER:" + y)
        item = out["outputs"][file]
        hdr = item["array_headers"]
        need(
            key == y + "_recent" and arm["result"] == ev["post_hit_f" + y[-2:] + "r"]["result"]
            and fit["snapshot"] == fold["snapshot"] == p["snapshot"]
            and arm["plan"] == final["plan"] and final["source_unchanged"]
            and not final["test_data_used"] and not fit["TEST_authorized"] and not fit["dev_scored"]
            and final["cursor"] == arm["steps"] == PREFIX[y][1]
            and final["final_sha256"] == fold["weights"]["recent"]
            and p["inputs"][key] == fit["inputs"][key] == record["output"]["arrays"]
            and p["inputs"][key + "_final"] == fold["inputs"]["recent"]
            == final["outputs"][f"PAIRED_STATE_{int(y)-1}.npz"]["arrays"]
            and binding["execution_profile"] == fit["factory"]["profile"]
            == {k: profile[k] for k in ("name", "contract_sha256")}
            and not binding["warmstart_used"] and row["axis"] == p["axes"][y] == fold["axes"][y]
            and hdr["hidden"]["shape"] == [row["axis"]["rows"], 128]
            and hdr["rows"]["sha256"] == row["axis"]["source_rows_sha256"]
            and hdr["issue"]["sha256"] == row["axis"]["issue_ns_sha256"],
            "HYBRID_T_LINEAGE:" + y,
        )
        inputs.update({k: p["inputs"][k] for k in (key, key + "_final")})
        inputs[file] = item["arrays"]
        evidence.extend((row["plan"], row["result"], arm["plan"], arm["result"], fit["starts"]))
        lineage[y] = dict(binding=binding, state_sha256=final["final_sha256"], steps=arm["steps"])
    need(len(inputs) == len({v["path"] for v in inputs.values()}) == 11, "HYBRID_T_INPUTS")
    return dict(
        inputs=inputs, folds=p["folds"], axes=p["axes"], train_axes=train_axes, years=list(YEARS),
        evidence=list({v["path"]: v for v in evidence}.values()), snapshot=p["snapshot"],
        execution=p["execution"], maximum_native_forwards=CALLS, maximum_gradient_calls=len(YEARS),
        output_names=list(FILES), clock_result=cache["result"], lineage=lineage,
    )

def geometry(ohlc):
    opening, high, low, close = ohlc.T
    span = high - low
    top, bottom = np.maximum(opening, close), np.minimum(opening, close)
    need(np.isfinite(ohlc).all() and (high >= top).all() and (bottom >= low).all()
         and (low > 0).all(), "HYBRID_T_OHLC")
    body = np.stack((close - opening, high - top, bottom - low), axis=1)
    return np.divide(body, span[:, None], out=np.zeros_like(body), where=span[:, None] > 0).astype(np.float32)


def audit_source(provider, raw):
    rows, issue = raw["rows"], raw["issue"]
    need(
        np.array_equal(rows, np.arange(decade.PRIOR, decade.STOP))
        and np.array_equal(issue, provider.issue_ns[rows])
        and np.array_equal(issue, provider.bar_start_ns[rows] + indicator.native.BAR_NS)
        and np.array_equal(raw["ohlc"][:, 3], raw["close"])
        and provider.input_ready[rows].all() and provider.surfaces["parameter_available_ns"] <= issue[0],
        "HYBRID_T_RAW_AXIS",
    )
    tails = check.check_tails(provider, rows, issue)
    names = provider.profile["physical_field_names"]["mtf"]
    for i, tf in enumerate(indicator.native.TIMEFRAMES):
        at = provider.tf_tails[tf][rows]
        end = provider.tf_times[tf][at] + int(indicator.native.htf.MULTI_TF_SHIFT[tf].value)
        need(np.array_equal(end, raw["tf_closed_ns"][:, i]), "HYBRID_T_RAW_CLOSE:" + tf)
        if tf in ("M5", "H1"):
            price = raw["close" if tf == "M5" else "h1_close"]
            bps = (raw[tf.lower() + "_atr"] / price * 1e4).astype(np.float32)
            observed = provider.tf_values[tf][at, names.index("atr_bps_14")]
            need(np.isfinite(bps).all() and (bps > 0).all() and np.array_equal(observed, bps),
                 "HYBRID_T_RAW_ATR:" + tf)
    columns = [names.index("mtf_candle_raw_" + k) for k in
               ("body_signed_range", "upper_wick_share", "lower_wick_share")]
    observed = provider.tf_values["M5"][provider.tf_tails["M5"][rows, None], columns]
    need(np.array_equal(observed, geometry(raw["ohlc"])), "HYBRID_T_RAW_CANDLES")
    return dict(rows=len(rows), times=tails, candle_sha256=decade.digest(observed),
                raw_sha256=decade.digest(raw["ohlc"]), issue_sha256=decade.digest(issue))


def normalization(net, raw):
    """Compare the owner's transformation with independent FP64 affine/asinh arithmetic."""
    net.require_input_normalization_state()
    result = {}
    for key, x in raw.items():
        if key == "ctx_cat":
            continue  # categorical embedding checked by logit_contact
        name = "signal" if key in ("seq_x", "snap_x") else key.replace("seq_", "mtf_")
        def get(k):
            return getattr(net, f"input_norm_{name}_{k}").detach().cpu().numpy()

        center, scale = get("center"), get("scale")
        identity = get("binary_mask") | get("categorical_mask")
        need(np.isfinite(center).all() and np.isfinite(scale).all() and (scale > 0).all(),
             "HYBRID_T_NORMALIZATION_SCALE")
        z = np.arcsinh((x.astype(np.float64) - center) / scale).astype(np.float32)
        z[..., identity] = x[..., identity]
        mask_normalized_range_numpy(x, z, net._input_normalization_field_names[name])
        live = net._normalize_input_surface(torch.from_numpy(x).to(net.entry_q_joint_in.weight.device),
                                            surface=name).cpu().numpy()
        need(np.isfinite(live).all(), "HYBRID_T_NORMALIZATION")
        np.testing.assert_array_max_ulp(live, z, maxulp=1)
        result[key] = dict(columns=x.shape[-1], raw_sha256=decade.digest(x), normalized_sha256=decade.digest(live))
    return result


def _features(model, raw, *, derivatives=False):
    device = next(model.parameters()).device
    return {k: torch.from_numpy(v).to(device).requires_grad_(derivatives and v.dtype == np.float32)
            for k, v in raw.items()}


@torch.no_grad()
def emit(model, raw):
    # No outcome masks or labels. This is the same close softmax as issue_values.
    need(not model.training and raw.keys() == model.keys, "HYBRID_T_MODEL_INPUTS")
    out, hidden = model(**_features(model, raw))
    x = hidden[:, 0].contiguous().cpu().numpy()
    prob = out.close[:, clock.AT].cpu().double().softmax(-1).numpy()
    need(x.shape == (len(prob), 128) and np.isfinite(x).all() and x.dtype == np.float32
         and prob.shape == (len(x), 3) and (prob >= 0).all() and (prob <= 1).all()
         and np.allclose(prob.sum(1), 1, rtol=0, atol=1e-12), "HYBRID_T_OUTPUT")
    return x, prob


def replay_slices(n):
    ids = pair.init.cold.seq.select(n)
    result = [slice((int(i) // a.B) * a.B, min(n, (int(i) // a.B + 1) * a.B)) for i in ids]
    need(len({sl.start for sl in result}) == 3, "HYBRID_T_SCORE_SUPPORT")
    return result


@torch.no_grad()
def probe_model(model, provider, score_rows, saved):
    # Same batch shapes as the archived score, including the actual residual batch.
    replayed = 0
    for sl in replay_slices(len(score_rows)):
        x, p = emit(model, provider.gather(score_rows[sl], max_rows=a.B))
        need(np.array_equal(x, saved["hidden"][sl]) and np.array_equal(p, saved["probs"][sl]),
             "HYBRID_T_SCORE_PARITY")
        replayed += len(x)
    ids = pair.init.cold.seq.select(len(score_rows))
    picked = score_rows[ids]
    earlier = paths.donors(provider, picked)
    raw = provider.gather(picked, max_rows=3)
    donor = provider.gather(earlier, max_rows=3)
    profile, routes, exact = donors._layout()
    donors._check(raw, profile, exact)
    donors._check(donor, profile, exact)
    norm = normalization(model.backbone, raw)
    single = {k: np.repeat(v[:1], a.B, axis=0) for k, v in raw.items()}
    x, p = emit(model, single)
    need(np.array_equal(x[0], saved["hidden"][0]) and np.array_equal(p[0], saved["probs"][0]),
         "HYBRID_T_SINGLE")
    # Keep the same 256-row geometry for original and all 14 interventions.
    groups = [raw, *(donors.replace(raw, donor, route) for route in routes.values())]
    merged = {k: np.concatenate([*(g[k] for g in groups), single[k][3 * len(groups):]]) for k in raw}
    x, p = emit(model, merged)
    need(np.array_equal(x[0], saved["hidden"][0]) and np.array_equal(p[0], saved["probs"][0]),
         "HYBRID_T_DONOR_CONTROL")
    changes = {}
    for j, key in enumerate(routes, 1):
        at = slice(3 * j, 3 * (j + 1))
        changes[key] = dict(hidden=int(np.any(x[at] != x[:3], axis=1).sum()),
                            probabilities=int(np.any(p[at] != p[:3], axis=1).sum()))
    # Reuse the established padded, differentiable 32-row path for contact only.
    with torch.enable_grad():
        inputs = _features(model, raw, derivatives=True)
        out = []
        with model.readout.register_forward_hook(lambda _, args, pred: out.append(pred.close)):
            _, encoders = probe.traced_forward(model, inputs)
        (logits,) = out
        close = logits[:3, clock.AT]
        contact = pair.init.cold.logit_contact(
            model, provider, inputs, close[:, 1] - close[:, 2], encoders=encoders
        )
    return dict(replayed=replayed, single_exact=True, normalization=norm, contact=contact,
                rows=picked.tolist(), donor_rows=earlier.tolist(), changes=changes)

def decision(pages):
    stops = []
    for y, page in pages.items():
        contacts = page["contact"]
        for kind in ("numeric", "embedded"):
            for name, v in contacts[kind].items():
                if v["missing"] or v["contact"] != v["expected"]:
                    stops.append(y + ":" + name)
        for name, v in contacts["families"].items():
            if not np.isfinite(v) or v <= 0:
                stops.append(y + ":" + name)
        for name, v in page["changes"].items():
            if min(v.values()) == 0:
                stops.append(y + ":" + name)
    return dict(status="UNRESOLVED" if stops else "FROZEN_PREFIX_ONLY", stops=sorted(stops))


def check_result(out, p):
    need(
        p["years"] == list(YEARS) and p["protocol"] == protocol() and p["output_names"] == list(FILES)
        and out["native_forwards"] == p["maximum_native_forwards"] == CALLS
        and out["gradient_calls"] == p["maximum_gradient_calls"] == len(YEARS)
        and out["model_weights_unchanged"] and out["rng_unchanged"] and out["predictions_identical"]
        and set(out["outputs"]) == set(FILES) and set(out["pages"]) == set(PREFIX)
        and out["decision"] == decision(out["pages"])
        and out["source"]["rows"] == decade.STOP - decade.PRIOR
        and set(out["source"]["times"]) == set(indicator.native.TIMEFRAMES)
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(out[k] for k in ("optimizer_updates", "training_authorized", "dev_scored",
                                    "test_data_used", "selection", "scaling_authorized",
                                    "independent_confirmation", "economic_edge_proven")),
        "HYBRID_T_RESULT",
    )
    for y, file in zip(PREFIX, FILES, strict=True):
        page, axis = out["pages"][y], p["train_axes"][y]
        item = out["outputs"][file]
        hdr, n = item["array_headers"], axis["rows"]
        replay = replay_slices(p["axes"][y]["rows"])
        contact = page["contact"]
        need(
            item["arrays"]["path"] == str(ROOT / file) and set(hdr) == set(KEYS)
            and hdr["rows"]["sha256"] == axis["source_rows_sha256"]
            and hdr["issue"]["sha256"] == axis["issue_ns_sha256"]
            and hdr["hidden"]["shape"] == [n, 128] and hdr["hidden"]["dtype"] == "<f4"
            and hdr["probs"]["shape"] == [n, 3] and hdr["probs"]["dtype"] == "<f8"
            and page["replayed"] == sum(s.stop - s.start for s in replay) and page["single_exact"]
            and len(page["rows"]) == len(page["donor_rows"]) == 3
            and all(u < v for u, v in zip(page["donor_rows"], page["rows"], strict=True))
            and set(page["changes"]) == set(donors._layout()[1]) and len(page["changes"]) == 14
            and len(page["normalization"]) == len(contact["numeric"]) == 8
            and len(contact["embedded"]) == 7 and set(contact["families"]) == probe.FAMILIES
            and sum(x["expected"] for x in contact["numeric"].values()) == 1795,
            "HYBRID_T_REPLAY:" + y,
        )
    return True


@torch.no_grad()
def measure(p, guard):
    need(
        p["protocol"] == protocol() and p["expected_boot"] == h.current_live_boot()
        and p["name"] == NAME and p["output_root"] == str(ROOT) and p["output_names"] == list(FILES)
        and not any(p[k] for k in ("TEST_authorized", "dev_scored", "training_authorized",
                                   "optimizer_updates", "selection")), "HYBRID_T_SCOPE",
    )
    a.reset()
    provider = check.load_provider(p, "archive", guard)
    source = audit_source(provider, data.load_inputs(p["inputs"][data.FILE], guard))
    models, axes = {}, {}
    for y, entry in p["folds"].items():
        fold = read(entry["plan"])
        rows = warm.fit_axis(p["train_axes"][y], int(y), "recent", provider.issue_ns)
        score, issue = check.axis_rows(entry["axis"], int(y), provider, False)
        need(decade.year_axis(y, score, issue) == p["axes"][y]
             and provider.input_ready[rows].all(), "HYBRID_T_CLOCK")
        axes[y] = rows, score
        model, before, _ = pair.restore(fold, guard, provider, "recent")
        need(provider.input_binding(model.backbone._input_normalization_contract) == p["lineage"][y]["binding"],
             "HYBRID_T_BINDING")
        models[y] = model, before
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    outputs, pages, calls = {}, {}, 0
    for y, cache_file, file in zip(PREFIX, clock.FILES, FILES, strict=True):
        rows, score = axes[y]
        model, before = models.pop(y)
        model.to(device)
        saved = a.load_named(p["inputs"][cache_file], guard, KEYS)
        need(np.array_equal(saved["rows"], score) and np.array_equal(saved["issue"], provider.issue_ns[score]),
             "HYBRID_T_CACHED_AXIS")
        count = []
        with model.register_forward_hook(lambda *_: count.append(1)):
            pages[y] = probe_model(model, provider, score, saved)
            hidden = np.empty((len(rows), 128), np.float32)
            probs = np.empty((len(rows), 3), np.float64)
            for sl in a.batches(len(rows)):
                hidden[sl], probs[sl] = emit(model, provider.gather(rows[sl], max_rows=a.B))
        need(len(count) == (len(rows) + a.B - 1) // a.B + 6, "HYBRID_T_CALLS")
        calls += len(count)
        a.bookend(model, before)
        del model, before, saved
        arrays = dict(rows=rows, issue=provider.issue_ns[rows], hidden=hidden, probs=probs)
        item = outputs[file] = a.save(p, file, arrays)
        back = a.load_named(item["arrays"], guard, KEYS)
        need(w.digest(back) == w.digest(arrays), "HYBRID_T_READBACK")
        del hidden, probs, arrays, back
        print("HYBRID_T", y, len(rows), len(count), flush=True)
    need(
        not models and torch.equal(rng[0], torch.get_rng_state()) and torch.equal(rng[1], torch.cuda.get_rng_state())
        and not guard["denied_attempts"] and h.current_live_boot() == p["expected_boot"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        | {str(ROOT / file) for file in FILES}, "HYBRID_T_BOOKEND",
    )
    out = dict(
        source=source, pages=pages, decision=decision(pages), outputs=outputs,
        model_weights_unchanged=True, predictions_identical=True, rng_unchanged=True,
        native_forwards=calls, gradient_calls=len(pages), cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0, training_authorized=False, dev_scored=False, test_data_used=False,
        selection=False, scaling_authorized=False, independent_confirmation=False, economic_edge_proven=False,
    )
    check_result(out, p)
    return out
