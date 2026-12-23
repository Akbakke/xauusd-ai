"""Sensitivity of first-side imbalance to the frozen fit-only log odds."""

import sys
from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
from gx1.audit import native_m5_post_hit_rolling_swap_v1 as swap

x, r, need, read, ref, h, boot, diag = (
    swap.x,
    swap.r,
    swap.need,
    swap.read,
    swap.ref,
    swap.h,
    swap.boot,
    swap.diag,
)
NAME = "M5_FIRST_PASSAGE_POST_HIT_ROLLING_OFFSET_20261223_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(swap.ROOT / "TERMINAL.json"),
    sha256="3fa27bf08699a3ace3edcfad747c4b3d3f65a6fc860b2166eef9c5972590bec8",
)


def protocol():
    return dict(
        swap.protocol(),
        scope="ROLLING_OFFSET 001. Remove just the fit log odds offset of the frozen RREAD first-UP conditional. Preserve all standardized inputs, coefficients and remaining probability factors. Verify first ranking and measure sensitivity of bias, both recalls, calibration and joint losses on the same later TRAIN hours. No fit, threshold search, DEV, TEST or scaling.",
        first="Verify training frequencies against frozen first-side counts. Set only trial first-UP prior log odds to zero and keep standardized inputs fixed. Check independent odds transformation, exact ranking and paired loss spillovers on frozen trials.",
        sensitivity="For each year require a strictly positive 2.5 percentile for the reduction in absolute UP first-call bias vs original, 100 classified outcomes and 100 calls each side over eight UTC weeks per arm. Paired four-week draws. Separately flag if balanced accuracy or calibration worsens or if Brier or log loss does not improve with negative paired upper bounds. Report both recalls, ties, annual and monthly shifts. Sensitivity only. No scaling.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, p = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    w = p["current_work"]
    goal = w["direction_low_adverse_work"]["paired_path_goal"]
    lane = x.pool.scored.check.closed(p, swap.NAME, PARENT)
    pl, out = read(lane["plan"]), read(lane["result"])
    prior = x.pool.scored.check.closed(p, boot.RREAD, swap.PARENT)
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == goal["direction_program"]["first_comparison"]
        and not goal["direction_program"]["launch_authority"]
        and not goal["direction_program"]["decade"]["scaling_authorized"]
        and not goal["direction_program"]["regime_robustness"]["scale_authority"]
        and w["latest_terminal"] == PARENT
        and pl["protocol"] == swap.protocol()
        and pl["parent_plan"] == prior["plan"]
        and pl["parent_result"] == prior["result"]
        and pl["parent_terminal"] == prior["terminal"]
        and lane["result"]
        == goal["evidence"]["post_hit_rolling_swap"]["result"]
        == goal["direction_program"]["decade"]["rolling_swap_evidence"]
        and out["plan"] == lane["plan"]
        and out["source_unchanged"]
        and out["decision"] == swap.verdict(out["pages"])
        and out["decision"]["range"]["status"] == "FAIL"
        and not out["optimizer_updates"]
        and not out["test_data_used"]
        and len(pl["inputs"]) == 23
        and pl["maximum_invocations"] == 1
        and not any(
            pl[k]
            for k in (
                "training_authorized",
                "dev_scored",
                "TEST_authorized",
                "selection",
                "output_names",
            )
        ),
        "OFFSET_SOURCE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=swap.NAME
    )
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
        frozen_result=prior["result"],
        frozen_plan=prior["plan"],
        expected_boot=read(q["host_observation"])["boot"],
        evidence=[
            q["host_observation"],
            *pl["evidence"],
            prior["plan"],
            prior["result"],
        ],
        protocol=protocol(),
    )


def center(features, ck, pair):
    prior = ck["first_up_prior"].item()
    f = ck["frequency"]
    need(abs(np.log((f[1] + f[3]) / (f[2] + f[4])) - prior) < 1e-12, "OFFSET_PRIOR")
    changed = x.predict(features, dict(ck, first_up_prior=np.zeros(1)))
    changed[:, 0] = pair[:, 0]
    src, alt = pair[:, 1], changed[:, 1]
    wanted = src[:, 1:5].copy()
    wanted[:, ::2] *= np.exp(-prior)
    wanted *= src[:, 1:5].sum(1, keepdims=True) / wanted.sum(1, keepdims=True)
    need(
        np.array_equal(alt[:, [0, 5]], src[:, [0, 5]])
        and np.allclose(alt[:, 1:5], wanted, rtol=0, atol=1e-13),
        "OFFSET_ODDS",
    )
    return changed


def sensitivity(state, q, week, wt):
    i = (state >= 1) & (state <= 4)
    y = (state[i] == 1) | (state[i] == 3)
    slots = week[i]
    pos = q[i][:, :, [1, 3]].sum(2)
    neg = q[i][:, :, [2, 4]].sum(2)
    support = all(
        z.sum() >= 100 and len(np.unique(slots[z])) >= 8
        for z in (y, ~y, *(pos > neg).T, *(pos < neg).T)
    )
    err = (pos > neg).astype(float) - y[:, None]
    dif = err.mean(0)
    count = wt @ np.bincount(slots, minlength=wt.shape[1])
    ci = None
    if support and (count > 0).all():
        values = [
            np.abs(wt @ np.bincount(slots, weights=b, minlength=wt.shape[1])) / count
            for b in err.T
        ]
        ci = np.quantile(values[0] - values[1], [0.025, 0.975]).tolist()
    return dict(bias=dif.tolist(), ties=(pos == neg).sum(0).tolist(), ci=ci)


def detail(sub, state, q, week, wt, ck, first, year):
    need(abs(first["auc"] - first["control_auc"]) < 1e-12, "OFFSET_RANK")

    def month(i):
        v = x.panel(state[i], q[i], week[i], ck["frequency"], *x.EVENTS["first"])
        return dict(n=v["n"], up=v["positive"], calls=v["calls"])

    months = {
        k: month(i)
        for k, i in x.moves.w._issue_months(sub["issue"], year).items()
        if i.start < i.stop
    }
    return dict(
        sensitivity(state, q, week, wt),
        months=months,
        log_odds=ck["first_up_prior"].item(),
    )


def verdict(pages):
    result = swap.verdict(pages)
    for k, pg in pages.items():
        data = result["years"][k]
        f = data["first"]
        v = pg["original"]["primary"]["first"]
        ci = pg["offset"]["ci"]
        ok = (
            v["supported"]
            and f["swapped"]["balanced"] >= f["original"]["balanced"]
            and v["ece"][1] <= v["ece"][0]
            and all(
                v[m]["ci"][1] < 0 and v[m]["delta"] < 0 for m in ("brier", "log_loss")
            )
        )
        data["first"] = dict(
            original=f.get("original"),
            centered=f.get("swapped"),
            sensitivity="UNRESOLVED" if ci is None else "PASS" if ci[0] > 0 else "FAIL",
            retained_quality=bool(ok),
        )
    return result


def measure(p, guard):
    return swap.measure(p, guard, center=center, detail=detail, decide=verdict)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "OFFSET_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "OFFSET_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
