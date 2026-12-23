"""One paired TRAIN comparison of fresh M5 hour probabilities."""

import numpy as np
from gx1.audit import native_m5_post_hit_rolling_hour_v1 as hour

m, task, pool, a = hour.old, hour.task, hour.pool, hour.a
r, read, need, moves = m.r, m.read, m.need, m.moves
HEADS = ("any", "first_up", "down_after_up", "up_after_down")
MAIN = ("up", "down", "first", "back_up", "back_down")


def recipe():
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


def sources(policy, ctx):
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


def fit(x, state):
    need(
        state.shape == (len(x),) and np.isin(state, np.arange(-1, 6)).all(),
        "RREAD_CLASSES",
    )
    counts = np.bincount(state[state >= 0], minlength=6)
    need((counts > 0).all(), "RREAD_SUPPORT")
    up = (state == 1) | (state == 3)
    down = (state == 2) | (state == 4)
    tasks = (
        ((state >= 0) & (state != 5), up | down),
        (up | down, up),
        (up, state == 3),
        (down, state == 4),
    )
    coeff = {"frequency": counts / counts.sum()}
    trace = {}
    for key, (keep, label) in zip(HEADS, tasks, strict=True):
        ck, trace[key] = m.fit(x, np.where(keep, 2 * label, -1))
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
    same = coeff["frequency"][5]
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


def assess(d, state, q, prior, back, fold, year, expected):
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

    def both(i):
        return {
            k: panel(state[i], q[i], week[i], prior, *EVENTS[k]) for k in ("up", "down")
        }

    months = {
        key: both(i)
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


def previous_move(issue, rows, prices, atr):
    # At t the outbound leg is already known. The opposite is forecast from t.
    out = np.zeros(len(issue), np.int8)
    before = issue - 3 * task.BAR
    at = np.searchsorted(issue, before)
    i = np.flatnonzero((issue[at] == before) & (rows - rows[at] == 3))
    old = rows[at[i]]
    delta = prices[rows[i], 3] - prices[old, 3]
    out[i] = np.where(delta >= atr[old], 1, np.where(delta <= -atr[old], -1, 0))
    return out


def measure(p, guard):
    need(
        p["role"] == r.ROLL
        and p["trajectory"]["recipe"] == recipe()
        and p["updates_per_arm"] == r.STEPS == 12
        and p["output_names"] == [r.ROLL_CK]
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
    t, prices, atr = moves.size_source(p, guard)
    previous = read(p["previous_result"])["pages"]
    data, coeff, trace, axis = {}, {}, {}, {}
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
        need(r.w.digest(z) == previous[key]["target_sha256"], "RREAD_TARGET")
        state = np.where(z["seen"].all(1), z["state"], -1)
        x = np.column_stack(
            ((prices[rows, 1] - prices[rows, 2]) / atr[rows], cache["hidden"])
        )
        prefix, later = r.prior.split(issue, year)
        ck, trace[key] = fit(x[prefix], state[prefix])
        tag = "hour_" + key + "_"
        coeff.update({tag + k: v for k, v in ck.items()})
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
        back = previous_move(issue[later], rows[later], prices, atr)
        data[key] = (d, x, state, prefix, later, back, tag, r.w.digest(d))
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
            previous[key]["later"],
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
        role=r.ROLL,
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
