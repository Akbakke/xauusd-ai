"""Independent TRAIN qualification of the rolling hour with the native path owner."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.contracts import native_m5_rolling_hour_v1 as task
from gx1.audit import native_m5_post_hit_move_readout_v1 as old

h, ref, read, need, diag, boot = old.h, old.ref, old.read, old.need, old.diag, old.boot
pool, moves, a = old.pool, old.moves, old.a
source = task.hit.source
NAME = "M5_FIRST_PASSAGE_POST_HIT_ROLLING_HOUR_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(old.ROOT / "TERMINAL.json"),
    sha256="b131e565a14d553da34216ab3b260735a987842d0637d541258c8c37d64734ee",
)


def protocol():
    return dict(
        scope="ROLLING_HOUR 001. Qualify both moves in the first hour at every 2022-24 TRAIN M5 close. Check initial touches and legs from subsequent extremes even on a return to the start, timing, adverse bounds, gaps, ambiguous order and fresh 60-minute targets at +5 through +60. Fixed issue M5 ATR14. No model, updates, threshold search, DEV, TEST or scaling.",
        target=task.specification(),
        require="Exact clock, all 12 exposure prefixes, observed and first touches, simultaneous and ordered opposites and both adverse bounds. Require complete later hours to match MOVE_ABSTAIN tables by year. Retain unknowns and separate scheduled closures. Compare running drawups and drawdowns to both extreme OHLC orderings. At each +5 to +60 close on paired complete hours, check +/-1 original ATR close changes and a reversal by one fresh ATR by the original +60 and by the fresh +60. A small net is less than one original ATR at +60. Any mismatch stops.",
        support="Report all rows, mature first half, purged, later. Require at least 100 of each event and non-event and eight UTC weeks each on fully observed hours for both sides per fit and later half for initial and definite path events. Exclude uncertain legs from negatives.",
        limits="Mechanics only. Reused historical TRAIN. No scoring of delayed forecasts against the new objective.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    lane = pool.scored.check.closed(policy, old.NAME, PARENT)
    pl, out = read(lane["plan"]), read(lane["result"])
    folds, inputs, evidence = pool.folds(policy)
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == goal["direction_program"]["first_comparison"]
        and not goal["direction_program"]["launch_authority"]
        and not goal["direction_program"]["decade"]["scaling_authorized"]
        and not goal["direction_program"]["regime_robustness"]["scale_authority"]
        and PARENT == work["latest_terminal"]
        and lane["result"]
        == goal["evidence"]["post_hit_move_abstain"]["result"]
        == goal["direction_program"]["decade"]["move_abstain_evidence"]
        and pl["protocol"] == old.protocol()
        and pl["folds"] == folds
        and pl["source_spec"]["cutoff_ns"] == moves.decade.END
        and all(pl["inputs"][k] == v for k, v in inputs.items())
        and out["plan"] == lane["plan"]
        and out["source_unchanged"]
        and out["decision"] == old.verdict(out["pages"])
        and not any(
            pl[k]
            for k in (
                "training_authorized",
                "selection",
                "dev_scored",
                "TEST_authorized",
                "optimizer_updates",
                "model_forwards",
                "output_names",
            )
        )
        and pl["maximum_invocations"] == 1
        and not out["test_data_used"],
        "ROLLING_SOURCE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=old.NAME
    )
    inputs.update({k: v for k, v in pl["inputs"].items() if k.startswith("year=")})
    need(len(inputs) == 19 and len(pl["source_spec"]["parts"]) == 16, "ROLLING_FILES")
    return dict(
        pl,
        name=NAME,
        output_root=str(ROOT),
        source_commit=head,
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        inputs=inputs,
        expected_boot=read(q["host_observation"])["boot"],
        evidence=[q["host_observation"], pl["source_spec"]["manifest"], *evidence],
        protocol=protocol(),
    )


def compare(tape, rows, atr, z, cut):
    """The native owner constructs running maxima from time slices, not per-bar flags."""
    issue = tape.issue_ns[rows]
    g = source.gather_horizon_path(
        tape, issue, source_rows=rows, horizon_minutes=task.LEADS, fold_upper_ns=cut
    )
    need(
        np.array_equal(g["native_source_rows"], rows)
        and np.array_equal(g["atr_asof"], atr)
        and np.array_equal(g["reference_price"], tape.ohlc[rows, 3])
        and np.array_equal(g["atr_asof_available_ns"], issue)
        and np.array_equal(g["reference_available_ns"], issue)
        and np.array_equal(g["expected_open_bars"], z["opened"].cumsum(1))
        and np.array_equal(g["observed_bars"], z["seen"].cumsum(1))
        and np.array_equal(
            g["missing_open_bars"], (z["opened"] & ~z["seen"]).cumsum(1)
        ),
        "ROLLING_CLOCK_PARITY",
    )
    for side, c in enumerate((1, 4)):
        hits = g["target_atr"][:, :, c] >= 1.0
        yes = hits.any(1)
        first = np.where(
            yes, hits.argmax(1) + 1, np.where(g["path_observed"][:, -1], 0, -1)
        )
        i = np.flatnonzero(yes)
        need(
            np.array_equal(z["first"][:, side], first)
            and np.array_equal(
                z["adverse"][i, side], g["target_atr"][i, first[i] - 1, c + 1 : c + 3]
            )
            and np.isnan(z["adverse"][~yes, side]).all(),
            "ROLLING_HIT_PARITY",
        )
        # A later observation can prove occurrence without identifying the first time.
        raw = np.zeros(len(rows), int)
        for lead in range(12, 0, -1):
            pos = np.flatnonzero(z["seen"][:, lead - 1])
            at = rows[pos] + g["observed_bars"][pos, lead - 1]
            need(
                np.array_equal(tape.issue_ns[at], issue[pos] + lead * task.BAR),
                "ROLLING_BAR_TIME",
            )
            delta = tape.ohlc[at, side + 1] - g["reference_price"][pos]
            raw[pos[(delta if side == 0 else -delta) >= atr[pos]]] = lead
        need(np.array_equal(raw, z["observed"][:, side]), "ROLLING_OCCURRENCE")
    u, d = z["first"].T
    expected = np.full(len(rows), -1)
    known = (u >= 0) & (d >= 0)
    expected[known] = (u[known] > 0).astype(int) + 2 * (d[known] > 0)
    both = (u > 0) & (d > 0)
    expected[both & (d < u)] = 4
    expected[both & (d == u)] = 5
    need(np.array_equal(expected, z["state"]), "ROLLING_ORDER")

    # Two extreme OHLC paths bound both directions. Unseen bars are skipped,
    # with a possible first touch at every unknown open.
    seen = z["seen"]
    index = rows[:, None] + g["observed_bars"]
    o, high, low, close = np.moveaxis(tape.ohlc[index], 2, 0)
    early, late = z["legs"].transpose(2, 0, 1)
    for k, (x, y) in enumerate(((high, low), (low, high))):
        path = np.stack((o, x, y, close), axis=2).reshape(len(rows), -1)
        path = np.where(seen.repeat(4, axis=1), path, g["reference_price"][:, None])
        for side, sign in enumerate((1, -1)):
            ordered = sign * path
            earlier = np.minimum.accumulate(
                np.column_stack((sign * g["reference_price"], ordered)), 1
            )[:, :-1]
            touches = ((ordered - earlier) >= atr[:, None]).reshape(
                len(rows), 12, 4
            ).any(2) & seen
            bound = late if side == k else early
            if bound is early:
                touches |= z["opened"] & ~seen
            first = np.where(touches.any(1), touches.argmax(1) + 1, 0)
            need(np.array_equal(first, bound[:, side]), "ROLLING_LEG_TIME")
    known = (early == 0) & z["opened"].any(1)[:, None]
    want = np.where(late != 0, 1, np.where(known, 0, -1))
    both = (want == 1).all(1)
    check = want[:, 0] + 2 * want[:, 1]
    check[(want < 0).any(1)] = -1
    check[both] = 5
    check[both & (early[:, 1] > late[:, 0])] = 3
    check[both & (early[:, 0] > late[:, 1])] = 4
    need(
        np.array_equal(want, z["leg"])
        and np.array_equal(check, z["order"])
        and ((z["observed"] == 0) | (want == 1)).all(),
        "ROLLING_LEG_ORDER",
    )


def refresh(z, rows, issue, prices, atr, sl, k):
    """Pair complete hours exactly k M5 intervals apart within the same split."""
    full = z["seen"][sl].all(1)
    when = issue[sl]
    after = when + k * task.BAR
    match = np.searchsorted(when, after).clip(max=len(when) - 1)
    i = np.flatnonzero(full & full[match] & (when[match] == after))
    j = match[i]
    r = rows[sl][i]
    need(np.array_equal(rows[sl][j], r + k), "ROLLING_REFRESH_CLOCK")
    delta = prices[r + k, 3] - prices[r, 3]
    small = np.abs(prices[r + 12, 3] - prices[r, 3]) < atr[r]
    out = dict(pairs=len(i))
    for side, key in enumerate(("up_down", "down_up")):
        opp = 1 - side
        move = (delta if side == 0 else -delta) >= atr[r]
        first = z["first"][sl][j, opp]
        window = (
            prices[r[:, None] + k + np.arange(1, 13), opp + 1] - prices[r + k, 3, None]
        )
        hits = (window if opp == 0 else -window) >= atr[r + k, None]
        need(
            np.array_equal(first > 0, hits.any(1))
            and np.array_equal(
                (first > 0) & (first <= 12 - k), hits[:, : 12 - k].any(1)
            ),
            "ROLLING_REFRESH_PARITY",
        )
        back = move & (first > 0) & (first <= 12 - k)
        out[key] = dict(
            outbound=int(move.sum()),
            by_60=int(back.sum()),
            fresh_hour=int((move & (first > 0)).sum()),
            small_net=int((back & small).sum()),
            missed_from_start=int((back & (z["first"][sl][i, opp] == 0)).sum()),
        )
    return out


def summary(z, issue, sl):
    seen, opened, first, observed, mark, state = (
        z[k][sl] for k in ("seen", "opened", "first", "observed", "adverse", "state")
    )
    full = seen.all(1)
    weeks = (issue[sl] + 3 * old.grad.DAY) // old.r.blocks.WEEK

    def counts(key):
        leg = z["leg"][sl, key]
        yes = first[:, key] > 0
        hit = first[yes, key]
        return dict(
            timing=np.bincount(hit, minlength=13)[1:].tolist(),
            no=int((first[:, key] == 0).sum()),
            unknown=int((first[:, key] < 0).sum()),
            after_gap=int(((observed[:, key] > 0) & ~yes).sum()),
            before_gap=int((yes & (opened & ~seen).any(1)).sum()),
            adverse_mean=mark[yes, key].mean(0).tolist() if len(hit) else None,
            legs=np.bincount(leg[full] + 1, minlength=3).tolist(),
            supported=all(
                mask.sum() >= 100 and len(np.unique(weeks[mask])) >= 8
                for mask in (
                    full & yes,
                    full & ~yes,
                    full & (leg == 1),
                    full & (leg == 0),
                )
            ),
        )

    return dict(
        rows=len(state),
        full=int(full.sum()),
        scheduled_closed=int((~opened.all(1)).sum()),
        empty=int((~opened.any(1)).sum()),
        missing=int((opened & ~seen).any(1).sum()),
        states=np.bincount(state + 1, minlength=7).tolist(),
        full_states=np.bincount(state[full], minlength=6).tolist(),
        full_legs=np.bincount(z["order"][sl][full] + 1, minlength=7).tolist(),
        up=counts(0),
        down=counts(1),
    )


def verdict(pages):
    need(set(pages) == {"2022", "2023", "2024"}, "ROLLING_YEARS")
    ok = all(
        p[sl][k]["supported"]
        for p in pages.values()
        for sl in ("fit", "later")
        for k in ("up", "down")
    )
    return dict(status="TARGET_ONLY" if ok else "UNRESOLVED")


def measure(p, guard):
    t, prices, atr = moves.size_source(p, guard)
    tape = source.native.build_native_m5_targets(
        t - task.BAR,
        prices,
        source_ref=p["source_spec"]["manifest"],
        cutoff_ns=moves.decade.END,
    )
    prior = read(p["parent_result"])["pages"]
    pages = {}
    for key, entry in p["folds"].items():
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        rows, issue = d["rows"], d["issue"]
        need(
            moves.decade.year_axis(key, rows, issue) == entry["axis"]
            and np.array_equal(t[rows], issue),
            "ROLLING_AXIS",
        )
        _, cut, _ = a.base.year_bounds(int(key))
        fit, later = old.r.prior.split(issue, int(key))
        z = task.targets(t, prices, rows, atr[rows], cutoff=int(cut))
        compare(tape, rows, atr[rows], z, int(cut))
        page = {
            k: summary(z, issue, sl)
            for k, sl in (
                ("all", slice(None)),
                ("fit", fit),
                ("later", later),
                ("purge", slice(fit.stop, later.start)),
            )
        }
        for split, sl in (("fit", fit), ("later", later)):
            page[split]["refresh"] = {
                str(5 * k): refresh(z, rows, issue, prices, atr, sl, k)
                for k in range(1, 13)
            }
        n, u, v, uv, vu, tie = page["later"]["full_states"]
        prev = prior[key]["hour"]
        hit = prev["one"]
        need(
            [n, u, v, uv + vu + tie] == list(map(sum, hit["now_by_delayed"]))
            and uv + vu == hit["ordered"]
            and tie == hit["simultaneous"]
            and u + uv == hit["up_first"]
            and v + vu == hit["down_first"]
            and n + u + v + uv + vu + tie == prev["full"]
            and page["later"]["rows"] == prev["rows"]
            and ((z["first"][later] == 1).any(1) & z["seen"][later].all(1)).sum()
            == hit["first_bar"],
            "ROLLING_PREVIOUS",
        )
        pages[key] = dict(page, target_sha256=old.r.w.digest(z))
    need(
        not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"]
        and set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()},
        "ROLLING_COMPLETE",
    )
    return dict(
        pages=pages,
        decision=verdict(pages),
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "ROLLING_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "ROLLING_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
