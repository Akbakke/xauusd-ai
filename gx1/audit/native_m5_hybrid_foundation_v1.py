"""Independent raw-price witnesses and frozen T1 sensitivity. TRAIN only, no fitting."""

from contextlib import ExitStack
import resource

import numpy as np
import torch

from gx1.audit import native_m5_h1_linear_host_v1 as boot
from gx1.audit import native_m5_hybrid_experiment_v1 as ex
from gx1.audit import native_m5_hybrid_transformer_v1 as t

need, read, data, native = t.need, t.read, t.data, t.indicator.native
FILE = "FOUNDATION.npz"
CALLS, GRADIENT_CALLS = 9, 3
DAY, BAR = data.DAY, data.BAR
# UTC start grid in minutes. Every lookup below is by availability, never by bar label.
GRID = {
    "M5": (5, 0),
    "M15": (15, 0),
    "H1": (60, 0),
    "H4": (240, 120),
    "D1": (1440, 1320),
}
DAILY = (
    "XAU_USD_logret_1D",
    "XAU_USD_logret_5D",
    "XAU_USD_logret_20D",
    "XAU_USD_rv_20D",
)


def protocol():
    return dict(
        source="Authenticated M5 OHLC through 2024 only, independent nonempty UTC resampling. Audit every distinct input bar in the five consumed TF windows across the 2021-24 ledger.",
        fields="Strict confirmed swing ages and distances, nearest round levels, EMA20/50/100/200 SMA starts, slopes, distances and crosses, Wilder ATR/RSI14, momentum, session transitions, range20 position, candle body, shadows and observed mask. Four own-XAU log-close daily fields.",
        clocks={k: list(v) for k, v in GRID.items()},
        minimum_d1=471,
        tolerance="Exact FP32 stored witnesses. All original T1 probabilities and 256-row probe controls within absolute 1e-12 after FP64 readout. Exact FP32 hidden controls.",
        scope="All frozen T1 rows replayed from CLOCK_HEAD. Test first, middle and last full-batch row per year at original size 256, 14 alias-closed input routes and 48 one-encoder swaps. Donors at least one week earlier. Three padded 32-row derivatives of P(UP first | unique) on the differentiable path, report path drift separately.",
        limit="Nonzero contact tests connectivity only. No target reads, refit, selection, independent confirmation, DEV, TEST or scaling.",
        native_forwards=CALLS,
        gradient_calls=GRADIENT_CALLS,
        updates=0,
    )


def bindings(policy):
    frozen = t.bindings(policy)
    raw = data.bindings(policy)
    lane = ex.parent_lane(policy, boot.HYBRID["hyt1"])
    plan, result = read(lane["plan"]), read(lane["result"])
    need(
        plan["protocol"] == ex.protocol("hyt1")
        and plan["role"] == result["role"] == "hyt1"
        and result["plan"] == lane["plan"]
        and result["claim"] == lane["claim"]
        and result["source_unchanged"]
        and result["decision"]["status"] == "FROZEN_ONLY"
        and not any(
            result[k]
            for k in (
                "test_data_used",
                "dev_fit",
                "dev_scored",
                "selection",
                "scaling_authorized",
            )
        )
        and raw["minimum_d1"] == 471
        and raw["source_spec"]["cutoff_ns"] == data.END
        and all(frozen["axes"][y] == raw["axes"][y] for y in t.PREFIX)
        and all(
            plan["inputs"][k] == frozen["inputs"][k]
            for k in (data.FILE, *t.clock.FILES)
        ),
        "FOUNDATION_PARENTS",
    )
    headers, readouts = {}, {}
    inputs = dict(frozen["inputs"], **raw["inputs"])
    for year, key in ex.declared("hyt1").items():
        item = result["outputs"][key]
        inputs[key] = item["arrays"]
        headers[key] = list(item["array_headers"])
        readouts[str(year)] = result["years"][str(year)]["readout_sha256"]
    need(
        len(inputs) == len({v["path"] for v in inputs.values()}) == 30,
        "FOUNDATION_INPUTS",
    )
    refs = [
        *frozen["evidence"],
        *raw["evidence"],
        *(lane[k] for k in ("terminal", "plan", "result", "final_archive")),
    ]
    return dict(
        {
            k: frozen[k]
            for k in (
                "snapshot",
                "folds",
                "axes",
                "train_axes",
                "lineage",
                "clock_result",
                "years",
            )
        },
        inputs=inputs,
        headers=headers,
        readouts=readouts,
        evidence=list({r["path"]: r for r in refs}.values()),
        source_spec=raw["source_spec"],
        source_metadata=raw["source_metadata"],
        output_names=[FILE],
        maximum_native_forwards=CALLS,
        maximum_gradient_calls=GRADIENT_CALLS,
    )


def bars(ticks, px, tf):
    """Discard partial edges. Preserve holes and use only observations in nonempty bins."""
    period, phase = (x * 60 * 10**9 for x in GRID[tf])
    need(
        ticks.dtype == np.int64
        and ticks.ndim == 1
        and len(ticks) > 0
        and not (ticks % BAR).any()
        and (np.diff(ticks) >= BAR).all()
        and px.shape == (len(ticks), 4)
        and np.isfinite(px).all()
        and (px > 0).all()
        and (px[:, 1] >= np.maximum(px[:, 0], px[:, 3])).all()
        and (px[:, 2] <= np.minimum(px[:, 0], px[:, 3])).all(),
        "FOUNDATION_SOURCE",
    )
    start = ticks - BAR
    labels = (start - phase) // period * period + phase
    left = np.r_[0, np.flatnonzero(np.diff(labels)) + 1]
    stop = np.r_[left[1:], len(labels)]
    closed = labels[left] + period
    use = (labels[left] >= start[0]) & (closed <= ticks[-1])
    prices = np.column_stack(
        (
            px[left, 0],
            np.maximum.reduceat(px[:, 1], left),
            np.minimum.reduceat(px[:, 2], left),
            px[stop - 1, 3],
        )
    )
    return closed[use], prices[use]


def _smooth(x, n, ema=False):
    # SMA start, independently of pandas and the model's indicator implementation.
    result = np.full(len(x), np.nan)
    if len(x) < n:
        return result
    result[n - 1] = v = float(x[:n].mean())
    alpha = 2.0 / (n + 1)
    for i in range(n, len(x)):
        z = float(x[i])
        v = v + alpha * (z - v) if ema else ((n - 1) * v + z) / n
        result[i] = v
    return result


def _oscillators(px):
    _, hi, lo, cl = px.T
    previous = np.r_[cl[0], cl[:-1]]
    tr = np.maximum.reduce((hi - lo, abs(hi - previous), abs(lo - previous)))
    changes = np.diff(cl)
    gain = _smooth(changes.clip(min=0), 14)
    loss = _smooth((-changes).clip(min=0), 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        rsi = np.where(
            loss == 0,
            np.where(gain == 0, 50.0, 100.0),
            100.0 - 100.0 / (1.0 + gain / loss),
        )
    return _smooth(tr, 14), np.r_[np.nan, rsi]


def _pivot(x):
    # A strict peak at i becomes available at i+2. Apply to -low for troughs.
    recent = np.full(len(x), -1, np.int64)
    windows = np.lib.stride_tricks.sliding_window_view(x, 5)
    strict = np.all(windows[:, 2, None] > windows[:, [0, 1, 3, 4]], axis=1)
    confirmed = np.flatnonzero(strict) + 4
    recent[confirmed] = confirmed - 2
    return np.maximum.accumulate(recent)


def _daily(close, idx):
    need((idx >= 20).all(), "FOUNDATION_DAILY_PREFIX")
    logs = np.log(close)
    out = {f"XAU_USD_logret_{n}D": logs[idx] - logs[idx - n] for n in (1, 5, 20)}
    diff = np.lib.stride_tricks.sliding_window_view(np.diff(logs), 20)
    out[DAILY[-1]] = diff[idx - 20].std(axis=1, ddof=1)
    return out


def witnesses(ends, px, idx):
    """Use whole history for seeds, select only after constructing causal state."""
    need(
        len(ends) == len(px) and len(idx) and idx.min() >= 219 and idx.max() < len(px),
        "FOUNDATION_HISTORY",
    )
    op, hi, lo, cl = px.T
    atr, rsi = _oscillators(px)
    scale = atr[idx]
    need((scale > 0).all() and np.isfinite(rsi[idx]).all(), "FOUNDATION_WILDER")
    a, h, low, c = px[idx].T
    span = h - low

    def share(x):
        return np.divide(x, span, where=span > 0, out=np.zeros_like(x))

    hours = ends // (DAY // 24) % 24
    session = np.searchsorted([7, 12, 16, 22], hours, side="right") % 4
    h20 = np.lib.stride_tricks.sliding_window_view(hi, 20)[idx - 19].max(1)
    l20 = np.lib.stride_tricks.sliding_window_view(lo, 20)[idx - 19].min(1)
    need((h20 > l20).all(), "FOUNDATION_RANGE20")
    out = dict(
        atr_bps_14=scale / c * 1e4,
        rsi14_centered=(rsi[idx] - 50.0) / 50.0,
        mom_5_atr=(c - cl[idx - 5]) / scale,
        mom_20_atr=(c - cl[idx - 20]) / scale,
        close_open_atr=(c - a) / scale,
        mtf_candle_raw_body_signed_range=share(c - a),
        mtf_candle_raw_upper_wick_share=share(h - np.maximum(a, c)),
        mtf_candle_raw_lower_wick_share=share(np.minimum(a, c) - low),
        close_range_observed=span > 0,
        close_distance_below_high_range_fraction=share(h - c),
        close_position_range20=(c - l20) / (h20 - l20),
        session_change_flag=session[idx] != session[idx - 1],
    )
    for side, levels, sign in (("high", hi, 1), ("low", lo, -1)):
        prev = _pivot(sign * levels)[idx]
        need((prev >= 0).all(), "FOUNDATION_PIVOT")
        out["swing_bars_since_swing_" + side] = idx - prev
        out["swing_dist_last_swing_" + side + "_atr"] = (c - levels[prev]) / scale
    for step in (50, 100):
        out[f"mtf_level_round_number_dist_{step}_atr"] = (
            c - step * np.floor(c / step + 0.5)
        ) / scale
    ema = {}
    for n, lag in ((20, 5), (50, 5), (100, 20), (200, 20)):
        e = ema[n] = _smooth(cl, n, True)
        out[f"ema{n}_dist_atr"] = (c - e[idx]) / scale
        out[f"ema{n}_slope_atr"] = (e[idx] - e[idx - lag]) / scale
    spread = ema[50] - ema[200]
    out["ema50_200_spread_delta_5_atr"] = (spread[idx] - spread[idx - 5]) / scale
    stack = np.stack([e[idx] for e in ema.values()])
    d = np.diff(stack, axis=0)
    out["ema_stack_aligned_v2"] = np.where(
        (d < 0).all(0), 1, np.where((d > 0).all(0), -1, 0)
    )
    for n, m in ((20, 50), (50, 200), (0, 20), (0, 50), (0, 200)):
        name = f"ema{n}_{m}" if n else f"price_x_ema{m}"
        delta = (ema[n] if n else cl) - ema[m]
        now, old = delta[idx], delta[idx - 1]
        if n:
            out[name + "_bull_state"] = now > 0
        out[name + "_cross_up"] = (now > 0) & (old <= 0)
        out[name + "_cross_down"] = (now < 0) & (old >= 0)
    return out, rsi[idx], scale


def _compare(expected, actual, closed):
    expected = np.asarray(expected, dtype=np.float32)
    need(
        actual.shape == expected.shape == closed.shape
        and actual.dtype == np.float32
        and np.isfinite(actual).all()
        and np.isfinite(expected).all(),
        "FOUNDATION_VALUES",
    )
    bad = actual != expected
    if not bad.any():
        return None
    y, n = np.unique(
        closed[bad].astype("datetime64[ns]").astype("datetime64[Y]"), return_counts=True
    )
    return dict(
        mismatches=int(bad.sum()),
        by_year={str(k): int(v) for k, v in zip(y, n, strict=True)},
        first_ns=int(closed[bad][0]),
        last_ns=int(closed[bad][-1]),
        max_abs=float(np.max(abs(expected[bad].astype(float) - actual[bad]))),
    )


def audit(provider, ticks, px, book):
    rows, issue = book["rows"], book["issue"]
    profile, _, exact = t.donors._layout()
    fields = profile["physical_field_names"]
    names = fields["mtf"]
    need(
        provider.profile == profile
        and tuple(GRID) == native.TIMEFRAMES
        and tuple(profile["native_xau_d1_context_fields"]) == DAILY
        and np.array_equal(rows, np.arange(t.decade.PRIOR, t.decade.STOP))
        and np.array_equal(ticks[rows], issue)
        and np.array_equal(book["ohlc"], px[rows])
        and np.array_equal(provider.issue_ns[rows], issue)
        and np.array_equal(book["last_input_ns"], issue)
        and provider.input_ready[rows].all()
        and np.all(book["tf_known"])
        and provider.surfaces["d1_technical_binding"]["external_macro_sources_read"]
        is False,
        "FOUNDATION_AXIS",
    )
    positions = provider._feature_positions(rows)
    result = {}
    for j, tf in enumerate(GRID):
        ends, prices = bars(ticks, px, tf)
        at = np.searchsorted(ends, issue, side="right") - 1
        tail = provider.tf_tails[tf][rows]
        width = native.WINDOWS[tf]
        duration = int(native.htf.MULTI_TF_SHIFT[tf].value)
        first, last = int(tail[0] - width + 1), int(tail[-1])
        index = np.arange(at[0] - width + 1, at[-1] + 1, dtype=np.int64)
        ts = ends[index]
        need(
            first >= 0
            and at[0] >= width - 1
            and (np.diff(at) <= width).all()
            and duration == GRID[tf][0] * 60 * 10**9
            and np.array_equal(ends[at], book["tf_closed_ns"][:, j])
            and np.array_equal(tail - first, at - index[0])
            and np.array_equal(provider.tf_times[tf][first : last + 1] + duration, ts)
            and (np.diff(provider.tf_source_rows[tf][first : last + 1]) == 1).all()
            and (ends[at] <= issue).all()
            and (tf != "D1" or at[0] + 1 >= 471),
            "FOUNDATION_CLOSED_" + tf,
        )
        view = provider.tf_values[tf][first : last + 1]
        computed, rsi, atr = witnesses(ends, prices, index)
        local = at - index[0]
        if tf in ("M5", "H1"):
            need(
                np.array_equal(atr[local], book[tf.lower() + "_atr"]),
                "FOUNDATION_ATR_" + tf,
            )
        errors = {}

        def check(name, expected, actual, axis):
            delta = _compare(expected, actual, axis)
            if delta:
                errors[name] = delta

        for field, values in computed.items():
            check(field, values, view[:, names.index(field)], ts)
        aliases = 0
        for i, col in exact[tf]:
            field = names[col]
            if field in computed:
                check(
                    "alias." + fields["signal"][i],
                    computed[field][local],
                    provider.surfaces["signal"][positions, i],
                    issue,
                )
                aliases += 1
        context = {tf.lower() + "_rsi14_canon_v2": rsi[local]}
        if tf == "D1":
            context.update(
                {k: v[local] for k, v in _daily(prices[:, 3], index).items()}
            )
        for name, v in context.items():
            for key, field in (("ctx_cont", name), ("signal", "ctx_cont." + name)):
                check(
                    key + "." + name,
                    v,
                    provider.surfaces[key][positions, fields[key].index(field)],
                    issue,
                )
        families = {
            k: [names[i] for i in ids if names[i] in computed]
            for k, ids in profile["mtf_indices_by_specialist"].items()
        }
        need(len(families) == 8 and all(families.values()), "FOUNDATION_FAMILIES")
        result[tf] = dict(
            issues=len(rows),
            unique_window_bars=len(ts),
            width=width,
            history_at_first_issue=int(at[0] + 1),
            first_close_ns=int(ts[0]),
            last_close_ns=int(ts[-1]),
            max_age_ns=int(np.max(issue - ends[at])),
            range_missing=int((~computed["close_range_observed"]).sum()),
            families=families,
            fields=len(computed),
            aliases=aliases,
            context=list(context),
            mismatches=errors,
        )
        del computed, prices
    return result


def _ck(arrays, sha):
    ck = {k: arrays["readout_" + k] for k in ("mu", "sd", "beta", "offset", "prior")}
    need(
        ex.enc.digest(ck) == sha
        and ck["mu"].shape == ck["sd"].shape == (128,)
        and ck["beta"].shape == (128, 5)
        and ck["prior"].shape == ck["offset"].shape == (5,)
        and (ck["sd"] > 0).all()
        and np.any(ck["beta"][:, 2] != 0)
        and all(np.isfinite(v).all() for v in ck.values()),
        "FOUNDATION_READOUT",
    )
    return ck


def _u(x, ck):
    # The cast is after the sigmoid, for the existing FP32 contact audit only.
    def value(k):
        return torch.as_tensor(ck[k], dtype=torch.float64, device=x.device)

    z = (x.double() - value("mu")) / value("sd")
    return torch.sigmoid(z @ value("beta")[:, 2] + value("offset")[2])


def _effect(q, before, start):
    base = q[:3, 2]
    diff = before[start : start + 3, 2] - base
    return dict(
        changed=int(np.count_nonzero(diff)),
        delta_u=diff.tolist(),
        max_abs=float(np.abs(diff).max()),
        flips=int(
            np.count_nonzero(
                np.sign(before[start : start + 3, 2] - 0.5) != np.sign(base - 0.5)
            )
        ),
    )


def _swaps(model, raw, donor, ck):
    """One untouched and one hooked forward with identical 256-row inputs."""
    profile, routes, exact = t.donors._layout()
    t.donors._check(raw, profile, exact)
    t.donors._check(donor, profile, exact)
    # 0:3 control, 3:147 encoder swaps, 147:150 donors, 150:192 raw swaps.
    groups = [
        *([raw] * 49),
        donor,
        *(t.donors.replace(raw, donor, s) for s in routes.values()),
    ]
    need(len(groups) == 64 and t.a.B == 256, "FOUNDATION_GEOMETRY")
    batch = {
        k: np.concatenate([*(x[k] for x in groups), np.repeat(v[:1], 64, axis=0)])
        for k, v in raw.items()
    }
    hidden, _ = t.emit(model, batch)
    need(
        np.array_equal(hidden[:147], np.tile(hidden[:3], (49, 1))), "FOUNDATION_COPIES"
    )
    q, _ = ex.model.predict(hidden, ck)
    raw_changes = {name: _effect(q, q, 150 + 3 * i) for i, name in enumerate(routes)}
    labels = []
    changed = {}
    with ExitStack() as hooks:
        for branch, clocks in (
            (model.backbone.specialist_encoder, ("local",)),
            (model.backbone.mtf_family_encoder, t.probe.ENTRY_MTF_CONTEXT_TIMEFRAMES),
        ):
            for family, module in branch.items():

                def hook(_module, _args, out, family=family, order=iter(clocks)):
                    name = next(order) + "." + family
                    slot = len(labels)
                    labels.append(name)
                    left = 3 + slot * 3
                    changed[name] = int(
                        (out[left : left + 3] != out[147:150]).flatten(1).any(1).sum()
                    )
                    return t.paths.exchange(out, slot)

                hooks.enter_context(module.register_forward_hook(hook))
        swapped, _ = t.emit(model, batch)
    unchanged = np.r_[0:3, 147:256]
    need(
        len(labels) == 48
        and set(labels) == t.probe.FAMILIES
        and np.array_equal(hidden[unchanged], swapped[unchanged]),
        "FOUNDATION_UNTOUCHED",
    )
    alt, _ = ex.model.predict(swapped, ck)
    effects = {
        name: dict(encoder_changed=changed[name], **_effect(q, alt, 3 + 3 * i))
        for i, name in enumerate(labels)
    }
    return hidden[:3], q[:3], raw_changes, effects


def _masks(model, provider, score):
    # Seek an actual H=L case on each lane without inspecting the following hour.
    names = provider.profile["physical_field_names"]["mtf"]
    col = names.index("close_range_observed")
    extra = [score[0]]
    for tf in GRID:
        zero = provider.tf_values[tf][provider.tf_tails[tf][score], col] == 0
        if zero.any():
            extra.append(score[np.flatnonzero(zero)[0]])
    rows = np.unique(extra)
    raw = provider.gather(rows, max_rows=len(rows))
    net = model.backbone
    result = {}
    for k in ("seq_x", *("seq_" + tf.lower() for tf in GRID)):
        surface = "signal" if k == "seq_x" else k.replace("seq_", "mtf_")
        names = net._input_normalization_field_names[surface]
        value, mask = t.donors.range_observation_masking_pairs(names)[0]
        x = raw[k]
        y = (
            net._normalize_input_surface(
                torch.from_numpy(x).to(net.entry_q_joint_in.weight.device),
                surface=surface,
            )
            .cpu()
            .numpy()
        )
        known = x[..., mask] == 1
        need(
            np.array_equal(x[..., mask], y[..., mask])
            and (x[..., mask][~known] == 0).all()
            and (x[..., value][~known] == 0).all()
            and (y[..., value][~known] == 0).all()
            and np.isfinite(y).all(),
            "FOUNDATION_RANGE_" + k,
        )
        result[k] = dict(known=int(known.sum()), masked=int((~known).sum()))
    return dict(rows=rows.tolist(), surfaces=result)


def _probe(model, provider, score, cached, q, ck):
    # Match the archived inference geometry. The residual batch is independently
    # included in full frozen readout replay, never compared across kernel sizes.
    ids = np.array([0, len(score) // 2, len(score) // t.a.B * t.a.B - 1])
    rows = score[ids]
    earlier = t.paths.donors(provider, rows)
    need(
        np.all(provider.issue_ns[earlier] <= provider.issue_ns[rows] - 7 * DAY),
        "FOUNDATION_DONORS",
    )
    raw = provider.gather(rows, max_rows=3)
    donor = provider.gather(earlier, max_rows=3)
    hidden, control, inputs, effects = _swaps(model, raw, donor, ck)
    need(
        np.array_equal(hidden, cached[ids]) and np.max(abs(control - q[ids])) <= 1e-12,
        "FOUNDATION_CONTROL",
    )
    with torch.enable_grad():
        features = t._features(model, raw, derivatives=True)
        h, enc = t.probe.traced_forward(model, features)
        u = _u(h[:3], ck)
        trace = t.pair.init.cold.logit_contact(
            model, provider, features, u.float(), encoders=enc
        )
    grad = u.detach().cpu().numpy()
    return dict(
        rows=rows.tolist(),
        donor_rows=earlier.tolist(),
        issue_ns=provider.issue_ns[rows].tolist(),
        donor_ns=provider.issue_ns[earlier].tolist(),
        control_u=control[:, 2].tolist(),
        derivative_u=grad.tolist(),
        derivative_path_max_abs=float(abs(grad - control[:, 2]).max()),
        derivative_path_side_changes=int(
            np.count_nonzero(np.sign(grad - 0.5) != np.sign(control[:, 2] - 0.5))
        ),
        contact=trace,
        inputs=inputs,
        encoders=effects,
        masks=_masks(model, provider, score),
    )


def decision(audit, pages):
    stops = [tf + ":" + key for tf, x in audit.items() for key in x["mismatches"]]
    for year, page in pages.items():
        for kind in ("numeric", "embedded"):
            for name, item in page["contact"][kind].items():
                if item["missing"] or item["contact"] != item["expected"]:
                    stops.append(year + ":" + kind + ":" + name)
        for name, grad in page["contact"]["families"].items():
            if not np.isfinite(grad) or grad <= 0:
                stops.append(year + ":gradient:" + name)
        for k in ("inputs", "encoders"):
            for name, item in page[k].items():
                if not item["changed"] or not item.get("encoder_changed", 1):
                    stops.append(year + ":" + k + ":" + name)
    return dict(
        status="UNRESOLVED" if stops else "FOUNDATION_ONLY", stops=sorted(stops)
    )


def check_result(out, p):
    need(
        p["protocol"]["foundation"] == protocol()
        and out["role"] == p["role"] == "fxaudit"
        and out["native_forwards"] == p["maximum_native_forwards"] == CALLS
        and out["gradient_calls"] == p["maximum_gradient_calls"] == GRADIENT_CALLS
        and out["model_weights_unchanged"]
        and out["rng_unchanged"]
        and out["original_replay"]
        and out["decision"] == decision(out["audit"], out["pages"])
        and set(out["pages"]) == set(t.PREFIX)
        and set(out["audit"]) == set(GRID)
        and p["output_names"] == [FILE]
        and set(out["outputs"]) == {FILE}
        and out["outputs"][FILE]["arrays"]["path"]
        == str(t.h.EVIDENCE / p["name"] / FILE)
        and out["outputs"][FILE]["array_headers"]
        and 0 < out["cuda_peak_reserved_bytes"] <= t.cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "updates_per_arm",
                "dev_scored",
                "dev_fit",
                "test_data_used",
                "selection",
                "scaling_authorized",
                "independent_confirmation",
                "economic_edge_proven",
            )
        ),
        "FOUNDATION_RESULT",
    )
    for y, page in out["pages"].items():
        need(
            page["issued"] == p["axes"][y]["rows"]
            and page["readout_sha256"] == p["readouts"][y]
            and page["max_replay_error"] <= 1e-12
            and len(page["rows"]) == len(page["donor_rows"]) == 3
            and all(
                x + 7 * DAY <= y0
                for x, y0 in zip(page["donor_ns"], page["issue_ns"], strict=True)
            )
            and set(page["encoders"])
            == set(page["contact"]["families"])
            == t.probe.FAMILIES
            and set(page["inputs"]) == set(t.donors._layout()[1])
            and len(page["inputs"]) == 14
            and len(page["masks"]["surfaces"]) == 6
            and sum(x["expected"] for x in page["contact"]["numeric"].values()) == 1795
            and len(page["contact"]["embedded"]) == 7,
            "FOUNDATION_PAGE_" + y,
        )
    need(
        all(
            a["issues"] == t.decade.STOP - t.decade.PRIOR
            and len(a["families"]) == 8
            and a["width"] == native.WINDOWS[tf]
            for tf, a in out["audit"].items()
        )
        and out["audit"]["D1"]["history_at_first_issue"] >= 471
        and set(out["audit"]["D1"]["context"]) == set(DAILY) | {"d1_rsi14_canon_v2"},
        "FOUNDATION_FIELDS",
    )
    return True


def _input_origin(book, year):
    # The input-only reader deliberately omits all target columns, including the
    # deterministic 24 h clock. Rebuild that clock from issuance alone.
    return ex.origin(dict(book, day_mature_ns=book["issue"] + DAY), year)


@torch.no_grad()
def _frozen(p, guard, book, provider):
    # All three CPU restores must precede CUDA initialization.
    models = {}
    for y, entry in p["folds"].items():
        fold = read(entry["plan"])
        model, before, _ = t.pair.restore(fold, guard, provider, "recent")
        need(
            provider.input_binding(model.backbone._input_normalization_contract)
            == p["lineage"][y]["binding"],
            "FOUNDATION_BINDING",
        )
        models[y] = model, before
    device = t.cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=t.pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    pages, calls = {}, 0
    for year, cache in zip(t.YEARS, t.clock.FILES, strict=True):
        y = str(year)
        model, before = models.pop(y)
        model.to(device)
        fit, later = _input_origin(book, int(y))
        score = book["rows"][later]
        saved = t.a.load_named(p["inputs"][cache], guard, t.KEYS)
        ex.compare_keys(book, later, saved)
        need(
            t.decade.year_axis(y, score, book["issue"][later]) == p["axes"][y]
            and book["issue"][fit[-1]] == p["train_axes"][y]["last_issue_ns"]
            and np.array_equal(book["rows"][fit], t.warm.fit_axis(p["train_axes"][y], int(y), "recent", provider.issue_ns)),
            "FOUNDATION_FOLD",
        )
        prior = ex.read_previous(p, guard, "hyt1", int(y), book, fit, later)
        digest = p["readouts"][y]
        ck = _ck(prior, digest)
        q, mass = ex.model.predict(saved["hidden"], ck)
        error = max(
            float(np.max(abs(q - prior["q"]))), float(np.max(abs(mass - prior["p"])))
        )
        need(
            error <= 1e-12
            and np.array_equal(np.sign(q[:, 2] - 0.5), np.sign(prior["q"][:, 2] - 0.5))
            and np.all(ck["prior"] == prior["base"]),
            "FOUNDATION_REPLAY",
        )
        count = []
        with model.register_forward_hook(lambda *_: count.append(1)):
            page = _probe(model, provider, score, saved["hidden"], q, ck)
        need(len(count) == 3 and ex.enc.digest(ck) == digest, "FOUNDATION_FORWARDS")
        t.a.bookend(model, before)
        pages[y] = dict(
            page, issued=len(score), max_replay_error=error, readout_sha256=digest
        )
        calls += len(count)
        del model, before, saved, prior
        print("FOUNDATION", y, len(score), len(count), flush=True)
    need(
        not models
        and torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state()),
        "FOUNDATION_RNG",
    )
    return pages, calls


def measure(p, guard, *, publish=None):
    """Controller owns output serialization and physical readback of the shared tape."""
    need(
        callable(publish)
        and p["role"] == "fxaudit"
        and p["protocol"]["foundation"] == protocol()
        and p["output_names"] == [FILE]
        and p["maximum_native_forwards"] == CALLS
        and p["maximum_gradient_calls"] == GRADIENT_CALLS
        and p["source_spec"]["cutoff_ns"] == data.END
        and p["expected_boot"] == t.h.current_live_boot()
        and not any(
            p[k]
            for k in (
                "updates_per_arm",
                "TEST_authorized",
                "dev_scored",
                "selection",
                "scaling_authorized",
                "full_epoch",
            )
        ),
        "FOUNDATION_SCOPE",
    )
    t.a.reset()
    with ex.threadpool_limits(1, "blas"):
        ticks, px, _ = data.moves.size_source(p, guard)
        book = data.load_inputs(p["inputs"][data.FILE], guard)
        provider = t.check.load_provider(p, "archive", guard)
        checks = audit(provider, ticks, px, book)
        pages, calls = _frozen(p, guard, book, provider)
        del provider
        ticks.setflags(write=False)
        px.setflags(write=False)
        outputs = publish(ticks, px, book)
    need(
        not guard["denied_attempts"]
        and not guard["active_inputs"]
        and p["expected_boot"] == t.h.current_live_boot(),
        "FOUNDATION_GUARD",
    )
    out = dict(
        role=p["role"],
        outputs=outputs,
        pages=pages,
        audit=checks,
        decision=decision(checks, pages),
        model_weights_unchanged=True,
        rng_unchanged=True,
        original_replay=True,
        native_forwards=calls,
        gradient_calls=len(pages),
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        optimizer_updates=0,
        updates_per_arm=0,
        selection=False,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )
    check_result(out, p)
    return out
