"""Frozen path attribution. Only aggregates leave the bounded CPU producer."""

from itertools import combinations

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch

from gx1.audit import native_m5_historical_path_gradient_v1 as diag
from gx1.features import htf_features as htf

learning, host, need, read, ref = diag.learning, diag.host, diag.need, diag.read, diag.ref
NAME = "M5_HISTORICAL_PATH_DECOMPOSITION_20261218_001"
ROOT = host.EVIDENCE / NAME
CHRONO = "M5_HISTORICAL_PATH_CHRONO_CALIBRATION_20261218_002"
PARENT = {
    "path": str(host.EVIDENCE / CHRONO / "TERMINAL.json"),
    "sha256": "32305d8a2955aada8b31c002daeeed45a82c006e77cc1dd7db0f078da35ac8e2",
}
DEV = ("2025", "2026")
H = learning.H
COORDS = (
    "terminal",
    "mfe.UP",
    "pre_mfe_mae_lower.UP",
    "pre_mfe_mae_upper.UP",
    "mfe.DOWN",
    "pre_mfe_mae_lower.DOWN",
    "pre_mfe_mae_upper.DOWN",
)
METRICS = ("U_bp2", "D_bp2", "W_bp2", "A_bp2", "W_norm", "A_norm", "cross_norm", "total_norm")


def feature_map(layout):
    profile = layout["profile"]
    active = profile["active_field_names"]
    owners = {
        lane: {active[lane][i]: f for f, indices in profile[key].items() for i in indices}
        for lane, key in (
            ("signal", "local_signal_indices_by_specialist"),
            ("mtf", "mtf_indices_by_specialist"),
        )
    }
    d1 = profile["native_xau_d1_context_fields"]
    aliases = [
        (tf, x, y)
        for tf, fields in htf.MODEL_NATIVE_MTF_SCALAR_PER_BAR_EXACT_ALIASES_V4.items()
        if tf != "M5"
        for x, y in [
            *fields,
            (tf.lower() + "_trend_state_age_bars_v2", "trend_state_age_bars"),
            (tf.lower() + "_ema_stack_aligned_v2", "ema_stack_aligned_v2"),
        ]
    ]
    clocks = {
        n: tf for tf, fields in htf.MODEL_NATIVE_MTF_SCALAR_FIELDS_BY_TIMEFRAME_V4.items() for n in fields
    }
    clocks.update({x: tf for tf, x, y in aliases})
    clocks.update(dict.fromkeys(d1, "D1"))
    names = layout["names"]
    pairs = [
        (names.index("snapshot:signal:ctx_cont." + x), names.index("snapshot:" + tf + ":" + y))
        for tf, x, y in aliases
    ]
    groups = {}
    for i, name in enumerate(names):
        kind, lane, encoded = name.split(":", 2)
        field = encoded.split("=")[0]
        local = field.removeprefix("ctx_cont.")
        if lane == "ctx_cat":
            family = learning.previous.genuine.native.owners.classify_entry_specialist_feature(
                "ctx_cat." + field
            )
        else:
            family = owners["signal" if lane == "signal" else "mtf"][field]
        tf = clocks.get(local, "M5") if lane in ("signal", "ctx_cat") else lane
        for key in ("family:" + family, "tf:" + tf, kind):
            groups.setdefault(key, []).append(i)
        if local in d1:
            groups.setdefault("native_D1", []).append(i)
        if field.endswith("close_range_observed"):
            groups.setdefault("range_mask", []).append(i)
    need(
        len(pairs) == 28
        and len(groups["range_mask"]) == 11
        and len(groups["native_D1"]) == 8
        and set(groups)
        == {
            "history",
            "snapshot",
            "native_D1",
            "range_mask",
            *("tf:" + t for t in learning.TIMEFRAMES),
            *("family:" + f for f in profile["local_specialists"]),
        },
        "LAYOUT_OWNERS",
    )
    return groups, pairs


def metadata(p):
    result = read(p["parent_result"])
    baseline = {
        "2025": read(result["initial"])["persistence"],
        "2026": read(result["later_DEV"])["persistence"],
    }
    frozen = {
        "2025": read(result["history"][0]["validation"])["validation"],
        "2026": read(result["later_DEV"])["candidate"],
    }
    stats = {k: np.asarray(v) if isinstance(v, list) else v for k, v in read(p["statistics"]).items()}
    dr = read(p["data_result"])
    layout = learning.previous.genuine._layout(read(p["snapshot"])["surfaces_metadata"])
    need(
        layout["names"] == dr["columns"]
        and stats["fit_rows"] == result["fit_rows"]
        and stats["rms"].shape == (H, 7)
        and np.all(stats["rms"] > 0)
        and np.all(stats["input_scale"] > 0),
        "BOUND_LAYOUT_AND_RMS",
    )
    for year in DEV:
        score = read(p["scores"][year])
        need(
            score["original"] == frozen[year]
            and score["matched_all_six_path_coordinates"]
            and not score["test_data_used"],
            "SCORE_LINEAGE",
        )
        for item in (baseline[year], frozen[year], score["calibrated"]):
            need(
                item["known_counts"] == dr["years"][year]["known_counts"]
                and item["rows"] == dr["years"][year]["rows"]
                and np.shape(item["normalized_MSE_by_lead"]) == (H, 7),
                "SCORE_SHAPE",
            )
        for key in ("normalized_MSE_by_lead", "MAE_bps_by_lead"):
            need(
                np.array_equal(np.array(score["calibrated"][key])[:, 1:], np.array(frozen[year][key])[:, 1:]),
                "UNCHANGED_PATH_SCORE",
            )
    return baseline, frozen, stats, layout, *feature_map(layout)


def plan():
    qref = ref(ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json"))
    q = read(qref)
    host.head_clear(q["source_commit"])
    need(
        q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(ref(host.typed(v)) == v for v in q["sources"]),
        "SOURCE_QUALIFICATION",
    )
    t, fp, result, final, initial, i, f = diag.parent()
    dt, dr, df, data = learning.data_parent()
    dp = read(dt)["plan"]
    dataset = read(dp)
    chronology = read(PARENT)
    cr = read(chronology["result"])
    cp = read(chronology["plan"])
    policy = read(ref(host.POLICY))
    cf = policy[CHRONO.lower()]["final_archive"]
    diag.context.archive_verified(cf, chronology["plan"], "FINAL", name=CHRONO)
    for name, terminal in (
        (CHRONO, PARENT),
        (learning.NAMES["data"], dt),
        (learning.NAMES["fit"], diag.PARENT),
        (diag.NAME, cp["diagnosis_terminal"]),
    ):
        lane = policy[name.lower()]
        need(
            lane["terminal"] == terminal
            and lane["remaining_invocations"] == 0
            and lane["result"] == read(terminal)["result"]
            and not lane["execution_authorized"],
            "CONSUMED_LINEAGE",
        )
    need(
        chronology["status"] == "COMPLETE"
        and chronology["exit_code"] == 0
        and not chronology["test_data_used"]
        and all(read(cr["calibration"])["calibration"][k]["alpha"] == 0 for k in ("direction", "terminal"))
        and fp["data_terminal"] == dt
        and fp["data_result"] == dr
        and fp["data_final"] == df
        and dataset["target_contract"] == learning.path_targets.contract(learning.HORIZONS)
        and tuple(dataset["target_contract"]["coordinate_names"]) == COORDS,
        "FROZEN_PATH_SEMANTICS",
    )
    inputs = {y: data["years"][y]["archive"]["arrays"] for y in map(str, learning.YEARS)}
    need(
        inputs == fp["inputs"]
        and all(inputs[y] == cp["inputs"][y] for y in inputs)
        and cp["inputs"]["checkpoint"] == f["checkpoint"]["arrays"],
        "EXACT_ARCHIVES",
    )
    inputs.update(initial=i["checkpoint"]["arrays"], epoch1=f["checkpoint"]["arrays"])
    inputs.update({k: dataset["inputs"][k] for k in ("raw_plan", "raw_result", "raw_tape")})
    for v in inputs.values():
        host.typed(v)
    raw = read(inputs["raw_plan"])
    need(
        raw["source_spec"]["cutoff_ns"] <= learning.TEST_START
        and read(inputs["raw_result"])["report"]["array_shapes"],
        "PRE_TEST_ONLY",
    )
    snapshot = dataset["inputs"]["snapshot"]
    evidence = [
        PARENT,
        chronology["result"],
        chronology["plan"],
        cf,
        dp,
        cr["calibration"],
        *cr["scores"].values(),
        result["initial"],
        result["freeze"],
        result["history"][0]["validation"],
        result["later_DEV"],
        inputs["raw_plan"],
        inputs["raw_result"],
        snapshot,
        cp["diagnosis_terminal"],
    ]
    p = dict(
        name=NAME,
        source_commit=q["source_commit"],
        qualification=qref,
        parent_terminal=diag.PARENT,
        parent_plan=t["plan"],
        parent_result=t["result"],
        parent_final=final,
        data_terminal=dt,
        data_result=dr,
        data_final=df,
        statistics=initial["stats"],
        snapshot=snapshot,
        initial_record=initial["checkpoint"],
        epoch1_record=read(result["freeze"])["selected"],
        scores=cr["scores"],
        evidence=evidence,
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        years=list(learning.YEARS),
        horizons=list(learning.HORIZONS),
        timeframes=list(learning.TIMEFRAMES),
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        design="All 288 equal-weight leads separately on each reused DEV. Is paired MFE gain mostly W or A? "
        "Raw bp2 and FIT-RMS W/A/cross. No selection. Weekly delete-block sensitivity. "
        "Frozen FIT-mean replacements by owner, clock, paired clocks, D1 and history. "
        "Conditional session, UTC hour, observed bars and causal ATR z sign. No refit.",
        stop="Fail on hash, contract, score, mask, canonical order, frozen state or numerical parity error",
        resources="Existing producer CPU 12G/512M, 1 thread. DATA 512s/388678 and gradient 26s/4 years; "
        "105315 canonical rows plus full diagnostics estimated 200-600s.",
    )
    metadata(p)
    return p


def feature_checks(pack, layout, groups, pairs, stats):
    x = pack["values"]
    names = layout["names"]
    masks = groups["range_mask"]
    support = x[:, masks]
    native = groups["native_D1"]
    lo, hi = x.min(0), x.max(0)
    need(np.isfinite(lo).all() and np.isfinite(hi).all(), "FEATURE_FINITE")
    z = np.maximum(abs(lo - stats["input_mean"]), abs(hi - stats["input_mean"])) / stats["input_scale"]
    residual = {}
    involved = set()

    def check(key, terms, constant=0.0):
        involved.update(terms)
        values = sum(x[:, i].astype(float) * v for i, v in terms.items()) - constant
        residual[key] = float(np.max(abs(values)))

    for a, b in pairs:
        check(names[b], {a: 1, b: -1})
    for kind in ("snapshot", "history"):
        for lane in ("signal", "ctx_cat", *learning.TIMEFRAMES):
            if lane == "M5" and kind == "snapshot":
                continue
            prefix = kind + ":" + lane + ":"
            ids = [i for i, name in enumerate(names) if name.startswith(prefix) and "=" in name]
            if ids:
                check(prefix + "one_hot", dict.fromkeys(ids, 1), 1.0)
            if lane == "ctx_cat":
                continue

            def ix(field):
                return names.index(prefix + field)

            local = lane == "signal"
            m = "" if local else "mtf_"
            c = "candle.raw_" if local else "mtf_candle_raw_"
            ctx = "ctx_cont." if local else ""
            check(
                prefix + "choch", {ix("smc_choch"): 1, ix(m + "smc_choch_up"): -1, ix(m + "smc_choch_down"): -1}
            )
            check(
                prefix + "range",
                {
                    ix(ctx + "close_distance_below_high_range_fraction"): 2,
                    ix(ctx + "close_range_observed"): -1,
                    ix(c + "upper_wick_share"): -1,
                    ix(c + "lower_wick_share"): 1,
                    ix(c + "body_signed_range"): 1,
                },
            )
            if lane == "D1":
                check(prefix + "constant", {ix("session_change_flag"): 1})
            if local or kind == "snapshot":
                other = "m5" if local else lane.lower()
                raw = names.index(kind + ":signal:ctx_cont." + other + "_rsi14_canon_v2")
                check(prefix + "rsi", {raw: 1, ix("rsi14_centered"): -50}, 50)
    idx = np.array(masks) - 1
    corrected = np.divide(x[:, idx], support, where=support > 0, out=np.zeros_like(support))
    return dict(
        rows=len(x),
        minimum=lo.tolist(),
        maximum=hi.tolist(),
        max_abs_z=z.tolist(),
        constant_columns=np.flatnonzero(lo == hi).tolist(),
        alias_unequal=[int((x[:, i] != x[:, j]).sum()) for i, j in pairs],
        identities_max_abs=residual,
        identity_columns=len(involved),
        missing_or_partial=(support < 1).sum(0).tolist(),
        unsupported=(support == 0).sum(0).tolist(),
        any_missing_or_partial=int((support < 1).any(1).sum()),
        changed_if_observed_denominator=(corrected != x[:, idx]).sum(0).tolist(),
        d1_identical_now_history=int(np.all(x[:, native[:4]] == x[:, native[4:]], axis=1).sum()),
        d1_all_four_unchanged_adjacent=int(np.all(np.diff(x[:, native[:4]], axis=0) == 0, axis=1).sum()),
    )


def clocks(pack, tape, year):
    issue = pack["issue_ns"]
    cutoff = learning.year_bounds(year)[2]
    at = np.searchsorted(tape.issue_ns, issue)
    need(
        np.array_equal(tape.issue_ns[at], issue) and np.array_equal(tape.source_row[at], pack["source_rows"]),
        "RAW_JOIN",
    )
    observed = (at > 0) & (tape.issue_ns[at - 1] + learning.BAR == issue)
    sign = np.where(observed, np.sign(tape.ohlc[at, 3] - tape.ohlc[at - 1, 3]) + 1, 3)
    need(np.array_equal(sign, pack["current_sign"]), "REFERENCE_REPLAY")
    end = np.searchsorted(tape.issue_ns, cutoff)
    use = at + H < end
    minutes = (tape.issue_ns[at[use] + H] - issue[use]) // 60_000_000_000
    out = {
        "observed_288": dict(
            known=len(minutes),
            within_day=int((minutes <= 1440).sum()),
            minutes_quantiles=np.quantile(minutes, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        )
    }
    starts = []
    for b in tape.bars_by_timeframe.values():
        index = np.searchsorted(b.available_ns, issue[0], "right") - 1
        need(index >= 0, "PRIOR_CLOSED_BAR")
        starts.append(b.bar_start_ns[index])
    grid = np.arange(min(starts), cutoff, learning.BAR)
    owner = learning.path_targets
    opened = grid[~owner.scheduled_weekly_closure_mask(owner.pd.to_datetime(grid, utc=True))]
    for tf, bars in tape.bars_by_timeframe.items():
        left, right = bars.bar_start_ns, bars.available_ns
        last = np.searchsorted(right, issue, "right") - 1
        need(
            (last >= 0).all() and (right[last] <= issue).all() and left[last[0]] >= grid[0], "CLOSED_RAW_" + tf
        )
        unique = np.unique(last)
        start, stop = (
            np.searchsorted(tape.issue_ns, left[unique], "right"),
            np.searchsorted(tape.issue_ns, right[unique], "right"),
        )
        need(np.array_equal(stop - start, bars.m5_count[unique]), "BAR_COUNT_" + tf)
        # Independent OHLC from the underlying M5 closes and extremes, including gaps.
        hi, lo = tape.ohlc[:, 1], tape.ohlc[:, 2]
        indices = np.column_stack((start, stop)).ravel()
        rebuilt = np.stack(
            (
                tape.ohlc[start, 0],
                np.maximum.reduceat(np.r_[hi, -np.inf], indices)[::2],
                np.minimum.reduceat(np.r_[lo, np.inf], indices)[::2],
                tape.ohlc[stop - 1, 3],
            ),
            1,
        )
        nominal = (right - left) // learning.BAR
        expected = np.searchsorted(opened, right) - np.searchsorted(opened, left)
        out[tf] = dict(
            distinct=len(unique),
            nominal_short=int((bars.m5_count[unique] < nominal[unique]).sum()),
            open_short=int((bars.m5_count[unique] < expected[unique]).sum()),
            issues_open_short=int((bars.m5_count[last] < expected[last]).sum()),
            newest_ohlc_mismatch=int((rebuilt != bars.ohlc[unique]).any(1).sum()),
            zero_range_issues=int((bars.ohlc[last, 1] == bars.ohlc[last, 2]).sum()),
        )
        if tf == "D1":
            eligible = (left >= issue[0]) & (right < cutoff) & (right <= grid[-1] + learning.BAR)
            # One wholly future observed day, and the first wholly future complete day.
            for label, ok in (
                ("next", eligible),
                ("next_open_complete", eligible & (bars.m5_count == expected)),
                ("next_nominal_complete", eligible & (bars.m5_count == nominal)),
            ):
                ids = np.flatnonzero(ok)
                pos = np.searchsorted(left[ids], issue)
                have = pos < len(ids)
                lag = (right[ids[pos[have]]] - issue[have]) // 60_000_000_000
                out[tf][label] = dict(
                    known=len(lag),
                    same_24h=int((lag == 1440).sum()),
                    median_minutes=float(np.median(lag)) if len(lag) else None,
                )
    return out


def parts(up, down, rms):
    """Per observed side-pair. Unknown contributions have already been zeroed."""
    w, a = up + down, up - down
    u, d = 1 / rms[:, 1] ** 2, 1 / rms[:, 4] ** 2
    ww, aa = w * w, a * a
    width, asym, cross = (u + d) * ww / 8, (u + d) * aa / 8, (u - d) * w * a / 4
    total = (u * up**2 + d * down**2) / 2
    need(
        np.allclose(ww + aa, 2 * (up**2 + down**2), rtol=1e-12, atol=1e-12)
        and np.allclose(width + asym + cross, total, rtol=1e-12, atol=1e-12),
        "RAW_AND_NORMALIZED_IDENTITY",
    )
    return np.stack((up**2, down**2, ww, aa, width, asym, cross, total), axis=-1)


def ordering(y, known, peak):
    up = known & (y[..., 3] < y[..., 4])
    down = known & (y[..., 6] < y[..., 1])
    first = peak[..., 0] < peak[..., 1]
    last = peak[..., 0] > peak[..., 1]
    need(not ((up & ~first) | (down & ~last) | (up & down)).any(), "EXTREMA_ORDER_FALSE_PROOF")
    return {
        "up_proven": up,
        "down_proven": down,
        "unknown_order": known & ~(up | down),
        "canonical_up_first": known & first,
        "canonical_down_first": known & last,
        "same_bar": known & ~(first | last),
    }


def weeks_summary(sums, counts):
    # Ratio of paired sums within each horizon, then equal weight across horizons.
    n = counts.sum(0)
    total = sums.sum(0)
    keep = n - counts
    need((keep > 0).all(), "DELETE_WEEK_SUPPORT")
    loo = (total - sums) / keep[..., None]

    def report(x):
        return {
            key: fun(x, axis=0).tolist()
            for key, fun in (
                ("min", np.min),
                ("max", np.max),
                ("jackknife_se", lambda a, axis: np.sqrt((len(a) - 1) * np.var(a, axis=axis))),
            )
        }

    return dict(weeks=len(counts), by_lead=report(loo), aggregate=report(loo.mean(1)))


def verify_path(pack, year, tape):
    """Rejoin the signed targets with their de-duplicated native clocks. No future feature."""
    y = pack["target_bps"]
    time = pack["issue_ns"]
    bars = np.empty(y.shape[:2], np.int16)
    counts = {}
    for start in range(0, len(y), 2048):
        sl = slice(start, start + 2048)
        facts = learning.path_targets.gather_horizon_path(
            tape,
            time[sl],
            source_rows=pack["source_rows"][sl],
            horizon_minutes=learning.HORIZONS,
            fold_upper_ns=learning.year_bounds(year)[2],
        )
        need(
            np.array_equal(facts["native_source_rows"], pack["source_rows"][sl])
            and np.array_equal(facts["target_bps"].astype(np.float32), y[sl], equal_nan=True)
            and np.array_equal(facts["raw_mask"], np.isfinite(y[sl])),
            "FROZEN_TARGET_PARITY",
        )
        bars[sl] = facts["observed_bars"]
        known = facts["path_observed"]
        peaks = facts["first_peak_available_ns"]
        masks = ordering(y[sl], known, peaks)
        masks["terminal_only"] = facts["terminal_observed"] & ~known
        masks["path_only"] = known & ~facts["terminal_observed"]
        masks["one_bar"] = known & (bars[sl] == 1)
        masks["full_nominal"] = known & (bars[sl] == np.arange(1, H + 1))
        masks["observed_known_sum"] = bars[sl] * known
        for side, c in enumerate((1, 4)):
            pos = known & (y[sl, :, c] > 0)
            earlier = np.maximum.accumulate(pos, axis=1)
            masks["first_positive_" + str(c)] = pos & ~np.column_stack(
                (np.zeros(len(pos), bool), earlier[:, :-1])
            )
            masks["peak_minutes_sum_" + str(c)] = np.where(
                known, (peaks[..., side] - time[sl, None]) // 60_000_000_000, 0
            )
            masks["first_peak_24h_hist_" + str(c)] = np.bincount(
                ((peaks[known[:, -1], -1, side] - time[sl][known[:, -1]]) // learning.BAR) - 1, minlength=H
            )[None, :]
        for k, v in masks.items():
            counts.setdefault(k, np.zeros(H, np.int64))[:] += v.sum(0, dtype=np.int64)
        del facts
    return bars, {k: v.tolist() for k, v in counts.items()}


def substitutions(model, x, state, price, y, known, groups, fit_rms):
    """Translate paired feature interventions through the retained SiLU and exact affine MFE heads."""
    z = (x - model.input_mean) / model.input_scale
    first = model.shared[0]
    pre = first(z)
    nonlinear = model.shared[1]
    weight = model.head.weight.view(H, 10, -1)[:, [1, 4]].reshape(H * 2, -1)
    bias = model.head.bias.view(H, 10)[:, [1, 4]].reshape(-1)
    base = model.base[state][:, :, [1, 4]]
    rms = model.target_rms[:, [1, 4]]
    target = y[:, :, [1, 4]]

    def predict(a):
        return base + torch.nn.functional.linear(nonlinear(a), weight, bias).view(-1, H, 2) * rms

    original = price[:, :, [1, 4]]
    need(torch.allclose(predict(pre), original, rtol=1e-5, atol=1e-4), "PAIR_HEAD_PARITY")
    removed = {
        k: torch.nn.functional.linear(z[:, idx], first.weight[:, idx])
        for k, idx in groups.items()
        if k != "range_mask"
    }
    for a, b in combinations([k for k in removed if k.startswith("tf:")], 2):
        removed[a + "+" + b] = removed[a] + removed[b]
    masks = groups["range_mask"]
    idx = [i - 1 for i in masks]
    support = x[:, masks]
    corrected = torch.where(
        support > 0, x[:, idx] / torch.where(support > 0, support, 1.0), model.input_mean[idx]
    )
    removed["range_support_only"] = torch.nn.functional.linear(
        (x[:, idx] - corrected) / model.input_scale[idx], first.weight[:, idx]
    )
    removed["no_change"] = torch.zeros_like(pre)
    for key, sub in removed.items():
        value = predict(pre - sub)
        err = value.double() - target.double()
        delta = value.double() - original.double()
        sq = (err / torch.from_numpy(fit_rms[:, [1, 4]])).square().mean(2)
        out = torch.stack(
            (
                sq,
                (err[..., 0] + err[..., 1]).square(),
                (err[..., 0] - err[..., 1]).square(),
                delta.square().mean(2),
            ),
            2,
        )
        yield key, (out * known[..., None]).sum(0).numpy()


def field_probe(model, pack):
    # Predeclared midpoint of each of 64 equal row blocks. No ranking or outcome selection.
    ids = (2 * np.arange(64) + 1) * len(pack["issue_ns"]) // 128
    x, state, *_ = learning.batch(pack, ids)
    original = model(x, state)[0][:, :, [1, 4]]
    rms = model.target_rms[:, [1, 4]]

    # Same batch dimensions and physical model, replace one field by its FIT mean.
    def pair(q):
        return model(q, state)[0][:, :, [1, 4]]

    movement = []
    for j in range(x.shape[1]):
        altered = x.clone()
        altered[:, j] = model.input_mean[j]
        delta = (pair(altered) - original).double()
        movement.append(
            [
                float(delta.square().mean().sqrt()),
                float((delta / rms).square().mean().sqrt()),
                int((delta != 0).any(2).any(1).sum()),
            ]
        )
    return {"rows": len(x), "per_column_rms_bp_norm_changed_rows": movement}


def evaluate(pack, model, initial, reference, candidate, groups, names, bars, stats):
    time = pack["issue_ns"]
    weeks, week = np.unique((time // 86_400_000_000_000 + 3) // 7, return_inverse=True)
    by_week = np.zeros((len(weeks), H, len(METRICS)))
    by_n = np.zeros((len(weeks), H), np.int64)
    n = np.array(reference["known_counts"])[:, 1]
    buckets = {}
    interventions = {}
    scores = np.zeros((2, H, 7))
    nll = np.zeros((2, H))
    totals = np.zeros((2, H, len(METRICS)))
    monotone = np.zeros((2, H - 1, 2), np.int64)
    negative = np.zeros((2, H), np.int64)
    sessions = [j for j, k in enumerate(names) if k.startswith("snapshot:ctx_cat:session_id=")]
    atr = names.index("snapshot:signal:atr_z")
    h24 = {}
    signs = np.zeros((H, 3), np.int64)
    classes = np.zeros((H, 3), np.int64)
    side = np.zeros((H, 2), np.int64)
    decided = np.zeros((H, 2), np.int64)
    all_known = np.zeros((H, 7), np.int64)
    activation = np.zeros((learning.HIDDEN, 3))
    for start in range(0, len(time), learning.BATCH):
        sl = slice(start, start + learning.BATCH)
        x, state, y, mask, labels = learning.batch(pack, sl)
        known = mask[..., 1]
        m = known.numpy()
        all_known += mask.sum(0).numpy()
        classes += np.stack([((labels == k) & mask[..., 0]).sum(0).numpy() for k in range(3)], 1)
        need(torch.equal(mask[..., 1:], known[..., None].expand_as(mask[..., 1:])), "COMMON_MASK")
        hidden = model.shared((x - model.input_mean) / model.input_scale)
        activation += np.column_stack(
            (hidden.sum(0).numpy(), hidden.square().sum(0).numpy(), (hidden == 0).sum(0).numpy())
        )
        pieces = []
        for j, net in enumerate((initial, model)):
            price, logits = net(x, state)
            sq, nl = learning.errors(price, logits, y, mask, labels, model.target_rms)
            scores[j] += sq.double().sum(0).numpy()
            nll[j] += nl.double().sum(0).numpy()
            up, dn = (price[..., k].double().numpy() for k in (1, 4))
            errors = parts((up - y[..., 1].numpy()) * m, (dn - y[..., 4].numpy()) * m, stats["rms"])
            totals[j] += errors.sum(0)
            pieces.append(errors)
            monotone[j] += (np.diff(np.stack((up, dn), 2), axis=1) < 0).sum(0)
            negative[j] += (up + dn < 0).sum(0)
            actual = np.sign(y[..., 1].numpy() - y[..., 4].numpy())
            pred = np.sign(up - dn)
            side[:, j] += ((pred == actual) & m).sum(0)
            decided[:, j] += ((pred != 0) & m).sum(0)
        signs += np.stack([((actual == k) & m).sum(0) for k in (-1, 0, 1)], 1)
        diff = pieces[0] - pieces[1]
        for w in np.unique(week[sl]):
            ids = week[sl] == w
            by_week[w] += diff[ids].sum(0)
            by_n[w] += m[ids].sum(0)
        for key, value in substitutions(model, x, state, price, y, known, groups, stats["rms"]):
            interventions.setdefault(key, np.zeros((H, 4)))[:] += value
        # Additive shares of the published gain. No conditioning enters the model.
        weighted = diff[:, :, 4:] / (n[None, :, None] * H)
        rowwise = weighted.sum(1)
        for label, ids in (
            ("session", x[:, sessions].argmax(1).numpy()),
            ("hour", time[sl] // 3_600_000_000_000 % 24),
            ("weekday", (time[sl] // 86_400_000_000_000 + 3) % 7),
            ("atr_z_sign", np.sign(x[:, atr].numpy()).astype(int)),
        ):
            for val in np.unique(ids):
                select = ids == val
                buckets.setdefault(label + ":" + str(val), np.zeros(6))[:] += np.r_[
                    m[select].sum(), (m[select] / n).sum() / H, rowwise[select].sum(0)
                ]
        for key, select in (
            ("full", bars[sl] == np.arange(1, H + 1)),
            ("short", bars[sl] < np.arange(1, H + 1)),
            ("single", bars[sl] == 1),
        ):
            used = m & select
            h24.setdefault(key, np.zeros(5))[:] += np.r_[used[:, -1].sum(), diff[used[:, -1], -1, 4:].sum(0)]
            buckets.setdefault(key, np.zeros(6))[:] += np.r_[
                used.sum(), (used / n).sum() / H, weighted[used].sum(0)
            ]
    need(np.array_equal(by_n.sum(0), n) and np.array_equal(all_known, reference["known_counts"]), "SUPPORT")
    for j, record in enumerate((reference, candidate)):
        need(
            np.array_equal(scores[j] / all_known, record["normalized_MSE_by_lead"])
            and np.array_equal(nll[j] / all_known[:, 0], record["direction_NLL_by_lead"]),
            "ALL_PUBLISHED_SCORES",
        )
        need(abs((totals[j, :, -1] / n).mean() - record["MFE_MSE"]) < 1e-6, "NORMALIZED_MFE")
    per = totals / n[None, :, None]
    drop = {}
    for k, v in interventions.items():
        paired = v / n[:, None]
        paired[:, :3] -= per[1][:, [7, 2, 3]]
        drop[k] = paired.mean(0).tolist()
    interaction = {
        k: (np.array(v)[:3] - np.sum([np.array(drop[a])[:3] for a in k.split("+")], 0)).tolist()
        for k, v in drop.items()
        if "+" in k
    }
    return dict(
        rows=len(time),
        known=n.tolist(),
        terminal_known=all_known[:, 0].tolist(),
        components=list(METRICS),
        reference=per[0].tolist(),
        model=per[1].tolist(),
        gain=(per[0] - per[1]).mean(0).tolist(),
        weekly_gain=weeks_summary(by_week, by_n),
        strata_columns=["known", "weight", "W", "A", "cross", "total"],
        strata={k: v.tolist() for k, v in buckets.items()},
        h24_gain_sums={k: v.tolist() for k, v in h24.items()},
        changed_minus_full=["MFE_normalized", "W_bp2", "A_bp2", "mean_squared_forecast_shift_bp2"],
        group_mean_replacement=drop,
        tf_nonadditivity=interaction,
        decreases_all_issues=monotone.tolist(),
        negative_width_all_issues=negative.tolist(),
        terminal_classes=classes.tolist(),
        A_sign_counts=signs.tolist(),
        A_sign_correct_reference_model=side.tolist(),
        A_nonzero=decided.tolist(),
        activation_sum_squares_zeros=activation.tolist(),
        probe=field_probe(model, pack),
        published_scores_exact=True,
    )


@torch.no_grad()
def measure(p, guard):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(learning.SEED)
    baseline, frozen, stats, layout, groups, pairs = metadata(p)
    models = {}
    for key in ("initial", "epoch1"):
        guard["active_inputs"] = [p["inputs"][key]["path"]]
        model = learning.PathModel(stats)
        buffers = {k: v.clone() for k, v in model.named_buffers()}
        learning.restore(model, read(p[key + "_record"]))
        need(all(torch.equal(v, buffers[k]) for k, v in model.named_buffers()), "FIT_STATS_EXACT")
        models[key] = model.eval()
    before = {name: {k: v.clone() for k, v in net.state_dict().items()} for name, net in models.items()}
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = learning.raw_owner.load_tape(p)
    results = {}
    for year in p["years"]:
        pack = learning.load_pack(p, year, guard)
        key = str(year)
        item = results[key] = dict(
            features=feature_checks(pack, layout, groups, pairs, stats), clocks=clocks(pack, tape, year)
        )
        print("CLOCK_FEATURES", year, len(pack["values"]), flush=True)
        if key in DEV:
            bars, item["timing"] = verify_path(pack, year, tape)
            print("CANONICAL_PATH", year, flush=True)
            item["evaluation"] = evaluate(
                pack,
                models["epoch1"],
                models["initial"],
                baseline[key],
                frozen[key],
                groups,
                layout["names"],
                bars,
                stats,
            )
            print("PAIRED_SCORE", year, item["evaluation"]["gain"], flush=True)
            del bars
        del pack
    need(
        all(
            torch.equal(v, before[name][k]) for name, net in models.items() for k, v in net.state_dict().items()
        )
        and all(v.grad is None for net in models.values() for v in net.parameters()),
        "FROZEN_BOOKEND",
    )
    guard["active_inputs"] = []
    return dict(
        years=results,
        columns=layout["names"],
        groups=groups,
        alias_pairs=pairs,
        optimizer_updates=0,
        model_weights_unchanged=True,
        test_data_used=False,
        economic_edge_proven=False,
    )


SUPPORT = "M5_HISTORICAL_PATH_INPUT_SUPPORT_20261218_001"
VERIFIED = {
    "path": str(ROOT / "TERMINAL.json"),
    "sha256": "2bf3a53b687f52f9cb55aad43fd229110968ce6b856fc4720ae0b3365f160dfd",
}


def support_plan():
    dest = host.EVIDENCE / SUPPORT
    qref = ref(dest.with_name(SUPPORT + "_SOURCE_QUALIFICATION.json"))
    q = read(qref)
    host.head_clear(q["source_commit"])
    need(
        q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(ref(host.typed(v)) == v for v in q["sources"]),
        "SOURCE_QUALIFICATION",
    )
    prior = read(VERIFIED)
    p = read(prior["plan"])
    old = read(prior["result"])
    lane = read(ref(host.POLICY))[NAME.lower()]
    diag.context.archive_verified(lane["final_archive"], prior["plan"], "FINAL", name=NAME)
    need(
        prior["status"] == "COMPLETE"
        and prior["exit_code"] == 0
        and not prior["test_data_used"]
        and prior["remaining_invocations"] == lane["remaining_invocations"] == 0
        and lane["terminal"] == VERIFIED
        and prior["result"] == lane["result"]
        and old["optimizer_updates"] == 0,
        "FROZEN_PARENT",
    )
    metadata(p)
    inputs = {k: v for k, v in p["inputs"].items() if k not in ("initial", "epoch1")}
    dataset = read(read(p["data_terminal"])["plan"])
    inputs["feature_archive"] = dataset["inputs"]["feature_archive"]
    need(
        inputs["feature_archive"] == read(p["snapshot"])["archive"]
        and set(inputs) == {"raw_tape", "raw_result", "raw_plan", "feature_archive", *map(str, learning.YEARS)},
        "NO_WEIGHTS",
    )
    for b in inputs.values():
        host.typed(b)
    pairs = learning.range_pairs(old["columns"])
    need([j for i, j in pairs] == old["groups"]["range_mask"], "BOUND_SUPPORT")
    return {
        **{
            k: p[k]
            for k in (
                "data_terminal",
                "data_result",
                "data_final",
                "statistics",
                "initial_record",
                "epoch1_record",
                "snapshot",
                "years",
                "timeframes",
            )
        },
        "parent_terminal": VERIFIED,
        "parent_result": prior["result"],
        "parent_plan": prior["plan"],
        "parent_final": lane["final_archive"],
        "name": SUPPORT,
        "source_commit": q["source_commit"],
        "qualification": qref,
        "evidence": [p["snapshot"], read(p["data_terminal"])["plan"], inputs["raw_plan"], inputs["raw_result"]],
        "inputs": inputs,
        "output_root": str(dest),
        "output_names": [],
        "range_pairs": pairs,
        "normalization": "observed_close_range_v1",
        "training_authorized": False,
        "TEST_authorized": False,
        "maximum_invocations": 1,
        "model_forwards": 0,
        "optimizer_updates": 0,
        "question": "Do support-only moments suppress storage zeros without altering observed zeros? "
        "Verify all D1 fields independently and reconcile compact support to closed source windows.",
        "resources": "12G/512M CPU 1 thread. Prior six YEAR reads plus controls 264s. Estimate 40-180s.",
        "stop": "Reject any source, causal, normalization or support mismatch. No fit or forecast.",
    }


def d1_oracle(tape, issues):
    # Label each close by the end of its 22 UTC day. No provider resampler or rolling implementation.
    day = 288 * learning.BAR
    origin = 22 * 12 * learning.BAR
    end = ((tape.issue_ns - origin - 1) // day + 1) * day + origin
    last = np.r_[end[:-1] != end[1:], True]
    clock = end[last]
    close = tape.ohlc[last, 3]
    idx = np.searchsorted(clock, issues, "right") - 1
    need((idx >= 20).all() and np.all(clock[idx] <= issues), "D1_WARMUP")
    changes = np.log(close[1:] / close[:-1])
    rv = np.lib.stride_tricks.sliding_window_view(changes, 20).std(1, ddof=1)
    return np.column_stack([*(np.log(close[idx] / close[idx - k]) for k in (1, 5, 20)), rv[idx - 20]])


def source_means(values, masks, tails, window):
    need(
        np.all(np.isin(masks, (0, 1))) and np.all(values[masks == 0] == 0) and np.all(tails >= window - 1),
        "SOURCE_RANGE_STORAGE",
    )

    def previous(v):
        prefix = np.r_[0.0, np.cumsum(v, dtype=np.float64)]
        return prefix[tails] - prefix[tails - window + 1]

    count = previous(masks)
    return (
        np.divide(previous(values), count, where=count > 0, out=np.full(len(count), np.nan)),
        count / (window - 1),
    )


def support_check(p, guard):
    torch.set_num_threads(1)
    guard["active_inputs"] = [p["inputs"]["raw_tape"]["path"]]
    tape = learning.raw_owner.load_tape(p)
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = learning.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    layout = learning.previous.genuine._layout(provider.surfaces)
    cols = layout["names"]
    names = list(layout["profile"]["native_xau_d1_context_fields"])
    need(
        names == ["XAU_USD_logret_1D", "XAU_USD_logret_5D", "XAU_USD_logret_20D", "XAU_USD_rv_20D"], "D1_ORDER"
    )
    signal = provider.surfaces["signal"]
    context = provider.surfaces["ctx_cont"]
    rows = provider.retained_source_rows
    issues = provider.issue_ns[rows]
    oracle = d1_oracle(tape, issues)
    raw = signal[:, [layout["fields"]["signal"].index("ctx_cont." + n) for n in names]]
    twin = context[:, [layout["fields"]["ctx_cont"].index(n) for n in names]]
    need(np.array_equal(raw, twin) and np.allclose(oracle, raw, rtol=2e-6, atol=1e-10), "D1_INDEPENDENT_PARITY")
    positions = [cols.index("snapshot:signal:ctx_cont." + n) for n in names]
    result = dict(
        d1_rows=len(rows),
        d1_max_abs_delta=np.max(abs(oracle - raw), axis=0).tolist(),
        d1_float32_differences=(oracle.astype(np.float32) != raw).sum(0).tolist(),
        d1_aliases_exact=True,
        years={},
        model_forwards=0,
        optimizer_updates=0,
        test_data_used=False,
    )
    del tape
    pairs = np.asarray(p["range_pairs"])
    blocks = []
    for year in p["years"]:
        pack = learning.load_pack(p, year, guard)
        x = pack["values"]
        where = pack["source_rows"]
        loc = provider._feature_positions(where)
        need(
            np.array_equal(issues[loc], pack["issue_ns"]) and np.array_equal(raw[loc], x[:, positions]),
            "D1_ROUTING",
        )
        corrected = learning.range_fit_values(x, pairs)
        errors = []
        for col, (i, j) in enumerate(pairs):
            kind, lane, field = cols[i].split(":")
            local = lane == "signal"
            matrix = signal if local else provider.tf_values[lane]
            tails = loc if local else provider.tf_tails[lane][where]
            fields = layout["fields"]["signal" if local else "mtf"]
            v = matrix[:, fields.index(field)]
            m = matrix[:, fields.index(cols[j].split(":")[2])]
            if kind == "history":
                # Only the union of actual windows is required to be valid.
                win = layout["windows"][lane]
                first = int(tails.min()) - win + 1
                stop = int(tails.max()) + 1
                need(first >= 0, "HISTORY")
                value, weight = source_means(v[first:stop], m[first:stop], tails - first, win)
            else:
                value, weight = np.where(m[tails] > 0, v[tails], np.nan), m[tails]
            need(
                np.array_equal(x[:, j], weight.astype(np.float32))
                and np.allclose(value, corrected[:, col], rtol=2e-6, atol=2e-7, equal_nan=True),
                "RANGE_PARITY_" + str(i),
            )
            errors.append(float(np.nanmax(abs(value - corrected[:, col]))))
        blocks.append(x[:, pairs.ravel()].copy())
        result["years"][str(year)] = dict(
            rows=len(x),
            unobserved=np.isnan(corrected).sum(0).tolist(),
            valid_zeros=(corrected == 0).sum(0).tolist(),
            maximum_error=errors,
        )
        print("SUPPORT", year, len(x), flush=True)
        del x, pack
    compact = np.arange(pairs.size).reshape(-1, 2)
    mean, scale, n = learning.range_moments(blocks[:4], compact)
    result["fit_known"] = n.tolist()
    result["fit_mean"] = mean.tolist()
    result["fit_scale"] = scale.tolist()
    tensor_mean, tensor_scale = torch.zeros(pairs.size), torch.ones(pairs.size)
    tensor_mean[::2], tensor_scale[::2] = (
        torch.tensor(mean, dtype=torch.float32),
        torch.tensor(scale, dtype=torch.float32),
    )
    for year, x in zip(p["years"], blocks, strict=True):
        observed = learning.range_fit_values(x, compact)
        normalized = learning.normalize_compact(
            torch.from_numpy(x), tensor_mean, tensor_scale, torch.from_numpy(compact)
        ).numpy()[:, ::2]
        want = np.where(np.isfinite(observed), (observed - mean) / scale, 0.0)
        need(
            np.allclose(want, normalized, rtol=2e-6, atol=2e-6) and np.all(normalized[np.isnan(observed)] == 0),
            "SUPPORTED_NORMALIZATION",
        )
        result["years"][str(year)]["normalization_max_abs_error"] = float(np.max(abs(normalized - want)))
    return result


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["--input-support"]:
        del sys.argv[1]
        diag.execute(SUPPORT, VERIFIED, support_plan, support_check, FIREWALL)
    else:
        diag.execute(NAME, PARENT, plan, measure, FIREWALL)
