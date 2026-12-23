"""One paired TRAIN comparison of fresh M5 hour probabilities."""

import numpy as np
from gx1.audit import native_m5_post_hit_rolling_hour_v1 as hour

m, task, pool, a = hour.old, hour.task, hour.pool, hour.a
r, read, need, moves = m.r, m.read, m.need, m.moves
HEADS = ("any", "first_up", "down_after_up", "up_after_down")
MAIN = ("up", "down", "first", "back_up", "back_down")


def recipe(role=r.ROLL, *, initial=False, second=False):
    if role == r.H1CAL:
        from gx1.audit import native_m5_post_hit_hour_calibration_v1 as cal

        return cal.recipe()
    need(role in (r.ROLL, r.H1READ), "RREAD_ROLE")
    if role == r.H1READ:
        if not initial and not second:
            base = recipe(role, second=True)
            return dict(
                base,
                scope=base["scope"].replace("002.", "003."),
                control=base["control"] + " Reject nonfinite steps. Only if the finite Newton proposal raises the loss beyond 1e-12, use GX1 Armijo halving. Record the full and accepted losses. Keep 12 steps and final gradient below 1e-9.",
            )
        if not initial:
            base = recipe(role, initial=True)
            return dict(
                base,
                scope="H1READ 002. Same M5 range over M5 ATR14 control and frozen sequence trial, six H1-scale outcomes and original gates. Verify all six fit counts independently in all years before any update. Stop unless only same-bar firsts are absent in one or more years. No hit and local quiet remain distinct. No selection, sequence updates, DEV, TEST or scaling.",
                control=base["control"].replace(
                    "Empirical same-bar mass from fit only.",
                    "For both arms every year use (same-bar count + 1) / (complete fit hours + 2) for same-bar mass only. Retain raw fit frequencies for all reference scores.",
                ),
            )
        target = task.specification()
        del target["contract_sha256"]
        target["anchor"] = "Current M5 close and last closed H1 Wilder ATR14 at issue. High minus close and close minus low >= one ATR. Include bar ending +5."
        return dict(
            recipe(),
            role=role,
            scope="H1READ 001. Only the outcome scale changes. Keep the control at last M5 range divided by M5 ATR14. Add the frozen 128 sequence coordinates only in the trial. Estimate all six fresh-hour outcomes at every M5 close. No hit and local quiet are distinct. No selection, sequence updates, DEV, TEST or scaling.",
            target=task.hit.source._seal(target),
            primary="UP and DOWN within the next hour including both, UP given unique first, UP after DOWN and DOWN after UP. Use one last closed H1 ATR14 at the start of the previous 15 minutes for the prior move, and a fresh one at issue for the next 60 minutes. Match FRESH_SCALE and report monthly first-side calls. No trading threshold.",
        )
    return dict(
        role=r.ROLL,
        scope="RREAD 001. Learn joint first and opposite touches in a fresh 60-minute window after every M5 close at one issue ATR14. Compare the last closed M5 range over ATR with and without the frozen chronological sequence coordinates. Matched earlier halves in TRAIN 2022-24, later halves for scoring only. No tuning, sequence updates, DEV, TEST or scaling.",
        target=task.specification(),
        backbones=m.recipe()["backbones"],
        split=m.recipe()["split"],
        sample="Predict before masking. Paired primary score and fit require 12 observed M5 bars. Record partial coverage. No imputation. Full-window estimates conditional on coverage.",
        control="Same MREAD fit on 4 binary conditionals. Non-simultaneous any, first UP given unique first, then opposite given each first side. Empirical same-bar mass from fit only. Fit-only standardization and log odds offset per conditional. Unit weights, initial mean curvature ridge, 12 zero-start Newton steps. Identical support and reload for both arms.",
        trial="Add only the 128 frozen coordinates. Compose all six probabilities at issue. No realized side, maxima or future times as predictors.",
        primary="Each later half separately. UP and DOWN by +60 including both, UP given unique first, plus UP after -1 ATR over the preceding 15 minutes and DOWN after +1 ATR. A new full hour from now with a fresh ATR, prior move measured with its own earlier ATR. Recheck counts against ROLLING_HOUR. No trading threshold.",
        stop="Single conjunction on all primary panels each year. Require trial AUC above 0.5 and control, both lower 95% paired bounds positive. Require Brier and log loss below fit frequency and control with upper paired bounds below zero vs control, ten fixed bin calibration error no worse. Joint six-state losses below control. Stop on joint deterioration of AUC and both losses in a covered market group for either side. Monthly panels and first calls descriptive. No selection or scaling.",
        support="At least 100 outcomes over eight UTC weeks for both classes. Missing primary uncertainty or support unresolved.",
        uncertainty=pool.protocol()["blocks"],
        draws=r.blocks.DRAWS,
        seed=r.blocks.SEED,
    )


def h1_sources(policy, ctx):
    from gx1.audit import native_m5_post_hit_fresh_scale_v1 as scale

    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    ev, decade = goal["evidence"], goal["direction_program"]["decade"]
    failed = policy[r.boot.H1READ_INITIAL.lower()]
    first = read(failed["plan"])
    need(
        failed == work["direction_low_adverse_work"][r.boot.H1READ_INITIAL.lower()]
        and failed["state"] == "ABORTED_CONSUMED" and failed["remaining_invocations"] == 0
        and failed["terminal"] == ev["post_hit_h1read_abort"]["terminal"] == decade["h1read_abort"]
        and failed["terminal"]["sha256"] == "f411a699ea153ce189146e8f620fb0f01f6a7ca006de6371fec5e133ce5a58bb"
        and failed["failure"] == "EARLY_DEVELOPMENT_DATA_RREAD_SUPPORT"
        and not any(failed[k] for k in ("relaunch_allowed", "training_authorized", "execution_authorized", "research_fit_authorized", "TEST_authorized")),
        "H1READ_ABORT",
    )
    lane = pool.scored.check.closed(policy, scale.NAME, ev["post_hit_fresh_scale"]["terminal"])
    pl, result = read(lane["plan"]), read(lane["result"])
    # Reuse the original chain through MREAD, including the three frozen hidden arrays.
    origin, base, inputs, evidence = sources(policy, r.boot.rolling_readout_boot())
    old = pool.scored.check.closed(policy, r.boot.RREAD, ev["post_hit_rread"]["terminal"])
    frozen = read(old["plan"])
    need(
        first["previous_terminal"] == lane["terminal"]
        and lane["terminal"]["sha256"] == "7b28b869a5e3b322c291846c13561b54c84fa6dbf5c0e7f77f8decc1d1e523a5"
        and lane["result"] == ev["post_hit_fresh_scale"]["result"] == decade["fresh_scale_evidence"]
        and result["plan"] == lane["plan"] and result["claim"] == lane["claim"]
        and result["source_unchanged"] and scale.check_result(result, pl)
        and result["decision"]["geometry"] == "GEOMETRY_ONLY"
        and result["decision"]["ranking"] == "FAIL"
        and old["result"] == ev["post_hit_rread"]["result"] == decade["rread_evidence"]
        and frozen["previous_result"] == origin["result"]
        and frozen["trajectory"]["recipe"] == recipe()
        and frozen["inputs"] == inputs and len(inputs) == 22
        and pl["inputs"] == base["inputs"] and len(pl["inputs"]) == 19
        and all(pl[k] == base[k] == frozen[k] for k in ("folds", "source_spec", "source_metadata"))
        and pl["axes"] == {k: v["axis"] for k, v in base["folds"].items()},
        "H1READ_PARENT",
    )
    for source, name in ((old, r.boot.RREAD), (lane, scale.NAME)):
        hour.diag.context.archive_verified(source["final_archive"], source["plan"], "FINAL", name=name)
        evidence.extend(source[k] for k in ("terminal", "plan", "result", "final_archive"))
    need(
        first["previous_result"] == lane["result"] and first["rread_result"] == old["result"]
        and first["trajectory"]["recipe"] == recipe(r.H1READ, initial=True)
        and first["trajectory"]["evaluation"] == pool.first.pcfit.ten.evaluation()
        and first["inputs"] == inputs and first["evidence"] == evidence
        and all(first[k] == pl[k] for k in ("folds", "source_spec", "source_metadata"))
        and first["updates_per_arm"] == r.STEPS and first["output_names"] == [r.ROLL_CK],
        "H1READ_IDENTICAL",
    )
    hour.diag.context.archive_verified(
        failed["final_archive"], failed["plan"], "FINAL", name=r.boot.H1READ_INITIAL
    )
    evidence.extend(failed[k] for k in ("terminal", "plan", "claim", "final_archive"))
    stopped = policy[r.boot.H1READ_SECOND.lower()]
    record = ev["post_hit_h1read_002_abort"]
    second = read(stopped["plan"])
    need(
        stopped == work["direction_low_adverse_work"][r.boot.H1READ_SECOND.lower()]
        and stopped["state"] == "ABORTED_CONSUMED" and stopped["remaining_invocations"] == 0
        and stopped["terminal"] == ctx.previous_terminal == work["latest_terminal"]
        == record["terminal"] == decade["h1read_002_abort"]
        and stopped["failure"] == "EARLY_DEVELOPMENT_DATA_RESIDUAL_DESCENT"
        and not any(stopped[k] for k in ("relaunch_allowed", "training_authorized",
                                       "execution_authorized", "research_fit_authorized", "TEST_authorized"))
        and second["previous_terminal"] == failed["terminal"] and second["evidence"] == evidence
        and second["trajectory"] == dict(first["trajectory"], recipe=recipe(r.H1READ, second=True))
        and all(second[k] == first[k] for k in ("inputs", "folds", "source_spec", "source_metadata",
                "updates_per_arm", "output_names", "previous_result", "rread_result")),
        "H1READ_DESCENT",
    )
    hour.diag.context.archive_verified(
        stopped["final_archive"], stopped["plan"], "FINAL", name=r.boot.H1READ_SECOND
    )
    evidence.extend(stopped[k] for k in ("terminal", "plan", "claim", "final_archive"))
    return lane, dict(pl, rread_result=old["result"], fit_states=record["fit_states"]), inputs, evidence


def sources(policy, ctx):
    if ctx.name == r.boot.H1CAL:
        from gx1.audit import native_m5_post_hit_hour_calibration_v1 as cal

        return cal.sources(policy, ctx)
    if ctx.name == r.boot.H1READ:
        return h1_sources(policy, ctx)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = pool.scored.check.closed(policy, hour.NAME, ctx.previous_terminal)
    pl, result = read(lane["plan"]), read(lane["result"])
    _, base, inputs, evidence = m.sources(policy, r.boot.move_readout_boot())
    link = goal["evidence"]["post_hit_rolling_hour"]
    need(
        pl["protocol"] == hour.protocol()
        and pl["parent_terminal"] == hour.PARENT
        and pl["folds"] == base["folds"]
        and pl["source_spec"] == base["source_spec"]
        and all(inputs[k] == v for k, v in pl["inputs"].items())
        and result["plan"] == lane["plan"]
        and result["source_unchanged"]
        and lane["result"]
        == link["result"]
        == goal["direction_program"]["decade"]["rolling_hour_evidence"]
        and result["decision"]
        == hour.verdict(result["pages"])
        == dict(status="TARGET_ONLY")
        and not result["test_data_used"]
        and not result["optimizer_updates"],
        "RREAD_PARENT",
    )
    hour.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=hour.NAME
    )
    evidence.extend(lane[k] for k in ("terminal", "plan", "result", "final_archive"))
    return lane, pl, inputs, evidence


def h1_support(counts):
    """Admit only a reproduced absence of same-bar firsts, never a missing directional outcome."""
    need(
        set(counts) == set(pool.WINDOWS[:-1])
        and all(
            len(v) == 6 and all(type(n) is int and n >= 0 for n in v) and min(v[:5]) > 0
            for v in counts.values()
        )
        and any(v[5] == 0 for v in counts.values()),
        "H1READ_SUPPORT:" + str(counts),
    )


def fit(x, state, *, smooth_same=False):
    need(
        state.shape == (len(x),) and np.isin(state, np.arange(-1, 6)).all(),
        "RREAD_CLASSES",
    )
    counts = np.bincount(state[state >= 0], minlength=6)
    need((counts[:5] > 0).all() and (smooth_same or counts[5] > 0), "RREAD_SUPPORT")
    up = (state == 1) | (state == 3)
    down = (state == 2) | (state == 4)
    tasks = (
        ((state >= 0) & (state != 5), up | down),
        (up | down, up),
        (up, state == 3),
        (down, state == 4),
    )
    coeff = {"frequency": counts / counts.sum()}
    if smooth_same:
        coeff["same_probability"] = np.array([(counts[5] + 1) / (counts.sum() + 2)])
    trace = {}
    for key, (keep, label) in zip(HEADS, tasks, strict=True):
        ck, trace[key] = m.fit(x, np.where(keep, 2 * label, -1), backtrack=smooth_same)
        coeff.update({key + "_" + name: v for name, v in ck.items()})
    return coeff, trace


def predict(x, coeff):
    # Integrate both possible first sides for every issue, before looking at truth.
    values = []
    for key in HEADS:
        ck = {
            name.removeprefix(key + "_"): v
            for name, v in coeff.items()
            if name.startswith(key + "_")
        }
        gap = m.predict(x, ck)
        values.append((r.blocks.prob(gap), r.blocks.prob(-gap)))
    (yes, no), (up, down), (du, only_up), (ud, only_down) = values
    same = coeff["same_probability"][0] if "same_probability" in coeff else coeff["frequency"][5]
    first_up = (1 - same) * yes * up
    first_down = (1 - same) * yes * down
    q = np.stack(
        (
            (1 - same) * no,
            first_up * only_up,
            first_down * only_down,
            first_up * du,
            first_down * ud,
            np.full_like(no, same),
        ),
        axis=2,
    )
    need((q > 0).all() and np.allclose(q.sum(2), 1.0, rtol=0, atol=1e-13), "RREAD_MASS")
    return q


def calibration(p, y):
    ids = np.minimum(9, (10 * p).astype(int))
    return float(np.abs(np.bincount(ids, weights=p - y, minlength=10)).sum() / len(y))


def panel(state, q, slots, prior, yes, no, wt=None):
    # Sum each event and its complement separately, including rare outcomes.
    ok = np.isin(state, yes + no)
    y = np.isin(state[ok], yes)
    if not len(y) or y.all() or not y.any():
        return dict(n=len(y), positive=int(y.sum()), supported=False)
    pos, neg = (q[ok][:, :, ids].sum(2) for ids in (yes, no))
    mass = pos + neg
    p = pos / mass
    base = prior[yes].sum() / prior[yes + no].sum()
    ranking = moves.rank_panel(
        (p[:, 1], p[:, 0]), 2 * y, np.ones(len(y), bool), slots[ok], wt
    )
    scores = dict(
        brier=(p - y[:, None]) ** 2,
        log_loss=np.log(mass) - np.log(np.where(y[:, None], pos, neg)),
    )
    out = dict(
        n=len(y),
        positive=int(y.sum()),
        supported=ranking["supported"],
        auc=ranking["auc"],
        control_auc=ranking["reference"],
        bounds=ranking["bounds"],
        mean=p.mean(0).tolist(),
        ece=[calibration(v, y) for v in p.T],
        base=float(base),
        calls=(pos > neg).sum(0).tolist(),
        true_positive=(pos[y] > neg[y]).sum(0).tolist(),
        true_negative=(neg[~y] > pos[~y]).sum(0).tolist(),
    )
    for key, loss in scores.items():
        out[key] = (
            r.losses(loss, slots[ok], wt)
            if wt is not None and out["supported"]
            else dict(zip(("control", "trial"), loss.mean(0).tolist(), strict=True))
        )
    out["brier"]["prior"] = float(np.mean((y - base) ** 2))
    out["log_loss"]["prior"] = float(-np.log(np.where(y, base, 1 - base)).mean())
    return out


EVENTS = dict(
    up=([1, 3, 4, 5], [0, 2]), down=([2, 3, 4, 5], [0, 1]), first=([1, 3], [2, 4])
)


def assess(d, state, q, prior, back, fold, year, expected, *, first_monthly=False):
    _, week, wt = pool.stratified([d["issue"]])
    full = state >= 0
    need(
        np.bincount(state[full], minlength=6).tolist() == expected["full_states"],
        "RREAD_COUNTS",
    )
    primary = {k: panel(state, q, week, prior, *ev, wt) for k, ev in EVENTS.items()}
    for k, side, label in (("up", "down_up", -1), ("down", "up_down", 1)):
        i = back == label
        record = panel(state[i], q[i], week[i], prior, *EVENTS[k], wt)
        check = expected["refresh"]["15"][side]
        need(
            record["n"] == check["outbound"]
            and record["positive"] == check["fresh_hour"],
            "RREAD_RESET",
        )
        primary["back_" + k] = record
    # Evaluate the full predictive distribution without conditioning on first side.
    truth = np.eye(6)[state[full]][:, None, :]
    loss = (q[full] - truth) ** 2
    joint = dict(
        brier=r.losses(loss.sum(2), week[full], wt),
        log_loss=r.losses(-np.log((q[full] * truth).sum(2)), week[full], wt),
        mean=q[full].mean(0).tolist(),
        counts=expected["full_states"],
    )

    def both(i, first=False):
        return {
            k: panel(state[i], q[i], week[i], prior, *EVENTS[k])
            for k in (EVENTS if first else ("up", "down"))
        }

    months = {
        key: both(i, first_monthly)
        for key, i in moves.w._issue_months(d["issue"], year).items()
        if i.start < i.stop
    }
    need(
        len(months) == 6
        and all(
            sum(v[k]["n"] for v in months.values()) == full.sum()
            for k in ("up", "down")
        ),
        "RREAD_MONTHS",
    )
    groups = {
        k: both(i)
        for k, i in r.blocks.masks(d, fold["cuts"], fold["limits"])
        if k.startswith(("regime_", "mtf_", "volatility_", "session_"))
    }
    need(
        groups
        and sum(v["up"]["n"] for k, v in groups.items() if k.startswith("regime_"))
        == full.sum(),
        "RREAD_GROUPS",
    )
    return dict(primary=primary, joint=joint, groups=groups, months=months)


# Preserve the reporting order of blocks.masks when reading sorted JSON.
# MTF patterns already have lexical order (D before U, then zero).
_GROUP_ORDER = (
    *("session_" + zone for zone in (*r.blocks.s.ZONES, "outside")),
    "regime_range_proxy",
    "regime_transition",
    "regime_trend_up",
    "regime_trend_down",
    "regime_undirected",
    "volatility_low",
    "volatility_middle",
    "volatility_high",
)


def decision(pages):
    need(set(pages) == {"2022", "2023", "2024"}, "RREAD_YEARS")
    missing, stops = [], []
    for year, s in pages.items():
        for side in MAIN:
            key = year + "_" + side
            v = s["primary"][side]
            if not v["supported"] or not v["bounds"] or not all(v["bounds"]):
                missing.append(key)
                continue
            if (
                v["auc"] <= max(0.5, v["control_auc"])
                or min(b["lo"] for b in v["bounds"]) <= 0
            ):
                stops.append(key + "_auc")
            for k in ("brier", "log_loss"):
                e = v[k]
                if e["trial"] >= min(e["control"], e["prior"]) or e["ci"][1] >= 0:
                    stops.append(key + "_" + k)
            if v["ece"][1] > v["ece"][0]:
                stops.append(key + "_calibration")
        for k in ("brier", "log_loss"):
            if s["joint"][k]["delta"] >= 0:
                stops.append(year + "_joint_" + k)
        for group in (*_GROUP_ORDER, *sorted(s["groups"].keys() - set(_GROUP_ORDER))):
            if group not in s["groups"]:
                continue
            for side in ("up", "down"):
                v = s["groups"][group][side]
                if (
                    v["supported"]
                    and v["auc"] < v["control_auc"]
                    and all(
                        v[k]["trial"] > v[k]["control"] for k in ("brier", "log_loss")
                    )
                ):
                    stops.append(year + "_" + group + "_" + side)
    return dict(
        status="UNRESOLVED" if missing else "FAIL" if stops else "TRAIN_ONLY",
        missing=missing,
        stops=stops,
    )


def previous_move(issue, rows, prices, atr, *, with_group=False):
    # At t the outbound leg is already known. The opposite is forecast from t.
    out = np.zeros(len(issue), np.int8)
    before = issue - 3 * task.BAR
    at = np.searchsorted(issue, before)
    i = np.flatnonzero((issue[at] == before) & (rows - rows[at] == 3))
    old = rows[at[i]]
    delta = prices[rows[i], 3] - prices[old, 3]
    out[i] = np.where(delta >= atr[old], 1, np.where(delta <= -atr[old], -1, 0))
    if with_group:
        group = np.full(len(issue), -1, np.int8)
        group[i] = np.abs(out[i])
        return out, group
    return out


def h1_expected(z, rows, issue, prices, atr, later):
    """Reconstruct both crossing orders from raw highs and lows within the supplied split."""
    full = z["seen"][later].all(1)
    i = rows[later][full]
    start = prices[i, 3, None]
    bars = i[:, None] + np.arange(1, 13)

    def first(change):
        hits = change >= atr[i, None]
        return np.where(hits.any(1), hits.argmax(1), 12)

    u, d = first(prices[bars, 1] - start), first(start - prices[bars, 2])
    state = np.select(
        [(u == 12) & (d == 12), d == 12, u == 12, u < d, d < u],
        [0, 1, 2, 3, 4],
        default=5,
    )
    need(np.array_equal(state, z["state"][later][full]), "H1READ_STATES")
    return dict(
        full_states=np.bincount(state, minlength=6).tolist(),
        refresh={"15": hour.refresh(z, rows, issue, prices, atr, later, 3)},
    )


def input_matrix(rows, prices, m5, hidden):
    return np.column_stack(((prices[rows, 1] - prices[rows, 2]) / m5[rows], hidden))


def measure(p, guard):
    role = p["role"]
    calibrate = role == r.H1CAL
    h1 = role == r.H1READ or calibrate
    need(
        role in (r.ROLL, r.H1READ, r.H1CAL)
        and p["trajectory"]["recipe"] == recipe(role)
        and p["updates_per_arm"] == (2 if calibrate else r.STEPS) and r.STEPS == 12
        and p["output_names"] == [r.CAL_CK if calibrate else r.ROLL_CK]
        and not any(
            p[k]
            for k in (
                "TEST_authorized",
                "full_epoch",
                "selection",
                "dev_scored",
                "scaling_authorized",
            )
        ),
        "RREAD_PLAN",
    )
    t, prices, m5 = moves.size_source(p, guard)
    previous = read(p["scale_result"] if calibrate else p["previous_result"])
    atr = m5
    if h1:
        from gx1.audit import native_m5_post_hit_fresh_scale_v1 as scale

        bound = scale.h1_scale(t, prices)
        atr = bound[0]
        original = read(p["rread_result"])["axis"]
    data, coeff, trace, axis, expected, groups = {}, {}, {}, {}, {}, {}

    def train(key, x, state, prefix, tag):
        ck, trace[key] = fit(x[prefix], state[prefix], smooth_same=h1)
        if h1:
            axis[key]["same_probability"] = float(ck["same_probability"][0])
        coeff.update({tag + k: v for k, v in ck.items()})

    for year, file in zip(m.grad.YEARS, m.grad.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        cache = a.load_named(p["inputs"][file], guard, m.grad.KEYS)
        rows, issue = d["rows"], d["issue"]
        need(
            moves.decade.year_axis(key, rows, issue) == entry["axis"]
            and np.array_equal(t[rows], issue)
            and all(np.array_equal(cache[k], d[k]) for k in ("issue", "rows"))
            and pool.scored.tables(d, year) == read(entry["result"])["table"],
            "RREAD_AXIS",
        )
        _, cut, _ = a.base.year_bounds(year)
        z = task.targets(t, prices, rows, atr[rows], cutoff=int(cut))
        digest = r.w.digest(z)
        state = np.where(z["seen"].all(1), z["state"], -1)
        x = input_matrix(rows, prices, m5, cache["hidden"])
        prefix, later = r.prior.split(issue, year)
        tag = "hour_" + key + "_"
        if not h1:
            prior = previous["pages"][key]
            need(digest == prior["target_sha256"], "RREAD_TARGET")
            expected[key] = prior["later"]
            train(key, x, state, prefix, tag)
        axis[key] = dict(
            fit=prefix.stop,
            purged=later.start - prefix.stop,
            later=len(issue) - later.start,
            full_fit=int((state[prefix] >= 0).sum()),
            full_later=int((state[later] >= 0).sum()),
            last_fit_mature=int(issue[prefix.stop - 1] + m.grad.DAY),
            first_assessed=int(issue[later.start]),
            last_issue=int(issue[-1]),
            last_hour=int(issue[-1] + 12 * task.BAR),
        )
        if h1:
            context = scale.verify_context(t, prices, rows, m5, bound, d["context"])
            need(
                axis[key] == original[key] and context == previous["context"][key]
                and digest == previous["h1_target_sha256"][key],
                "H1READ_TARGET:" + key,
            )
            prefix_check = h1_expected(z, rows, issue, prices, atr, prefix)
            counts = prefix_check["full_states"]
            known = state[prefix]
            need(
                counts == np.bincount(known[known >= 0], minlength=6).tolist()
                and sum(counts) == axis[key]["full_fit"],
                "H1READ_FIT_COUNTS:" + key,
            )
            axis[key].update(target_sha256=digest, context=context, fit_states=counts)
            expected[key] = h1_expected(z, rows, issue, prices, atr, later)
        if calibrate:
            # Use only past closes in the same split. Keep the purge out of both fits.
            group = groups[key] = np.full(len(issue), -1, np.int8)
            _, group[prefix] = previous_move(
                issue[prefix], rows[prefix], prices, atr, with_group=True
            )
            back, group[later] = previous_move(
                issue[later], rows[later], prices, atr, with_group=True
            )
            # Independently count pairs forward. Never use this outcome mask as input.
            for sl, check in ((prefix, prefix_check), (later, expected[key])):
                paired = check["refresh"]["15"]
                complete = group[sl][state[sl] >= 0]
                need(
                    (complete >= 0).sum() == paired["pairs"]
                    and (complete == 1).sum()
                    == paired["up_down"]["outbound"] + paired["down_up"]["outbound"],
                    "H1CAL_HISTORY:" + key,
                )
        else:
            back = previous_move(issue[later], rows[later], prices, atr)
        data[key] = (d, x, state, prefix, later, back, tag, r.w.digest(d))
    if h1:
        counts = {k: v["fit_states"] for k, v in axis.items()}
        print("H1READ_FIT_STATES", counts, flush=True)
        h1_support(counts)
        need(counts == p["fit_states"], "H1READ_FIT_REPLAY")
        if calibrate:
            from gx1.audit import native_m5_post_hit_hour_calibration_v1 as cal

            return cal.measure(p, guard, data, axis, expected, groups)
        for key, (_, x, state, prefix, _, _, tag, _) in data.items():
            train(key, x, state, prefix, tag)
    item = a.save(p, r.ROLL_CK, coeff)
    saved = a.load_named(item["arrays"], guard, tuple(coeff))
    digest = r.w.digest(coeff)
    need(digest == r.w.digest(saved), "RREAD_READBACK")
    pages = {}
    for key, (d, x, state, prefix, later, back, tag, sig) in data.items():
        ck = {k.removeprefix(tag): v for k, v in saved.items() if k.startswith(tag)}
        prior = ck["frequency"]
        q = predict(x, ck)
        subset = {k: v[later] for k, v in d.items()}
        page = assess(
            subset,
            state[later],
            q[later],
            prior,
            back,
            read(p["folds"][key]["plan"]),
            int(key),
            expected[key],
            first_monthly=h1,
        )
        _, slots, _ = pool.stratified([d["issue"][prefix]], draws=1)
        page["fit"] = {
            k: panel(state[prefix], q[prefix], slots, prior, *ev)
            for k, ev in EVENTS.items()
        }
        need(r.w.digest(d) == sig, "RREAD_PRESERVE")
        pages[key] = page
    need(r.w.digest(saved) == digest and not guard["denied_attempts"], "RREAD_COMPLETE")
    return dict(
        role=role,
        trajectory=p["trajectory"],
        outputs={r.ROLL_CK: item},
        checkpoint_sha256=digest,
        axis=axis,
        trace=trace,
        pages=pages,
        decision=decision(pages),
        matched_inputs_unchanged=True,
        native_forwards=0,
        sequence_updates=0,
        updates_per_arm=r.STEPS,
        optimizer_updates=24 * r.STEPS,
        full_epoch=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )
