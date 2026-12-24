"""Both marginal hourly movements, with the same causal H1 distance and M5 clock."""

import math
import sys

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_h1_neutral_v1 as parent
from gx1.audit import native_m5_post_hit_h1_prefix_v1 as base
from gx1.models.native_m5_fresh_first_v1 import touch_brier

old, h, ref, read, need, diag, boot = (
    base.old,
    base.h,
    base.ref,
    base.read,
    base.need,
    base.diag,
    base.boot,
)
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_TOUCH_20261224_001"
ROOT = h.EVIDENCE / NAME
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="b8a7583c1e311873522c8d3791bf9d783d6ef90c0fb8a51be45aed068f14178a",
)
FILE, YEARS = "H1_TOUCH.npz", base.YEARS


def protocol():
    gate = {
        "question": "Can the same three chronological TRAIN prefixes supervise both marginal touch probabilities directly at every complete hourly window while retaining both touch order and neither in the verified path labels?",
        "change": "Replace only the conditional first-side auxiliary objective with UP-touch and DOWN-touch probabilities. At each M5 close take H1 Wilder ATR14 last closed by issue. Next 12 full M5 bars starting at +5. High and low crossings both inclusive. Neither 00, UP only 10, DOWN only 01, both or simultaneous first 11. Incomplete -1/-1. Keep first order, time, measured reversal and local FLAT separate. Two probabilities alone cannot imply joint probability or order.",
        "control": "Identical H1_PREFIX axes, target hashes, raw crossing leads and counts, earlier-only cutoffs and year tails. Use original targets for event order. Independently compare both marginal targets to raw extrema. Require all 212420 rows, 424746 visits, 1661 batches. No new sequence forward, optimization, calibration, DEV, TEST or scaling.",
        "loss": "Per earlier TRAIN prefix and side use log odds at the marginal training frequency with zero residual. Sum squared probability errors divided by twice the nominal 256. Require zero gradients and zero valid mass for missing rows, all analytic derivatives within 1e-14, loss within 1e-12 relative against both count formula and squared sum and difference decomposition. Fail on nonfinite, missing class, drift, identity or guard failure.",
        "later": "Frozen INITIAL and matched WARM/COLD required before any paired fit. Detached versus shared only. Keep original three losses, all five timeframes, eight specialist families and D1. Require both marginal probabilities and directional gain over own symmetric baseline and detached, including 2024. Never infer first-order probabilities, FLAT, profit or eligibility to scale from these two marginals alone.",
    }
    return dict(
        scope="H1_TOUCH 001. Same source pass as H1_PREFIX. Targets and loss gradients only.",
        gate=gate,
        side=gate["change"],
        target=base.protocol()["target"],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    work = policy["current_work"]
    g = work["direction_low_adverse_work"]["paired_path_goal"]
    program = g["direction_program"]
    d = program["decade"]
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and d["h1_touch_gate"] == protocol()["gate"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and not q["real_models_or_data_loaded"]
        and q["cases_passed"] > 0
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not d["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and work["latest_terminal"] == PARENT,
        "TOUCH_SCOPE",
    )
    evidence = [q["host_observation"]]
    for job, tag in ((parent, "h1_neutral"), (base, "h1_prefix")):
        e = g["evidence"]["post_hit_" + tag]
        lane = base.v.pool.scored.check.closed(policy, job.NAME, e["terminal"])
        pl, out = read(lane["plan"]), read(lane["result"])
        need(
            all(e[k] == lane[k] for k in ("plan", "result", "final_archive"))
            and lane["result"] == d[tag + "_evidence"]
            and pl["protocol"] == job.protocol()
            and out["claim"] == lane["claim"]
            and out["plan"] == lane["plan"]
            and out["decision"] == job.verdict(out["pages"])
            and out["source_unchanged"]
            and not out["payload"]["denied_attempts"]
            and pl["maximum_invocations"] == 1
            and not pl["TEST_authorized"]
            and not any(
                out[k]
                for k in (
                    "model_forwards",
                    "optimizer_updates",
                    "training_authorized",
                    "selection",
                    "dev_scored",
                    "test_data_used",
                    "scaling_authorized",
                )
            ),
            "TOUCH_EVIDENCE:" + tag,
        )
        diag.context.archive_verified(
            lane["final_archive"], lane["plan"], "FINAL", name=job.NAME
        )
        if job is parent:
            need(
                lane["terminal"] == PARENT and out["decision"]["status"] == "FAIL",
                "TOUCH_PARENT",
            )
            previous = lane
        else:
            evidence.extend(
                lane[k]
                for k in ("terminal", "plan", "claim", "result", "final_archive")
            )
    need(
        len(pl["inputs"]) == 16
        and pl["years"] == list(YEARS)
        and pl["output_names"] == [base.FILE]
        and out["decision"]["status"] == "TARGET_ONLY",
        "TOUCH_SOURCE",
    )
    for cut, entry in pl["folds"].items():
        need(
            entry["schedule"]
            == old.prefix.init.cold.batches(pl["axes"], entry["axis"]),
            "TOUCH_SCHEDULE:" + cut,
        )
    return dict(
        pl,
        name=NAME,
        output_root=str(ROOT),
        output_names=[FILE],
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=previous["plan"],
        parent_result=previous["result"],
        parent_final=previous["final_archive"],
        reference_result=lane["result"],
        expected_boot=read(q["host_observation"])["boot"],
        evidence=evidence + pl["evidence"],
    )


def targets(z, rows, prices, atr):
    """Keep both crossings, even if the same M5 bar first crossed both levels."""
    full = z["seen"].all(1)
    labels = np.where(full[:, None], z["first"] > 0, -1).astype(np.int8)
    i = rows[full]
    bars = i[:, None] + np.arange(1, 13)
    start = prices[i, 3]
    direct = np.column_stack(
        (
            prices[bars, 1].max(1) - start >= atr[i],
            start - prices[bars, 2].min(1) >= atr[i],
        )
    )
    need(
        np.array_equal(labels[full], direct)
        and np.array_equal(labels[full], z["observed"][full] > 0)
        and np.array_equal(
            labels[full],
            np.column_stack(
                [
                    np.isin(z["state"][full], base.v.EVENTS[key][0])
                    for key in ("up", "down")
                ]
            ),
        ),
        "TOUCH_CROSSINGS",
    )
    return labels


def support(labels):
    """Masked, neither, only UP, only DOWN, both."""
    need(
        labels.ndim == 2
        and labels.shape[1] == 2
        and labels.dtype == np.int8
        and np.isin(labels, (-1, 0, 1)).all()
        and np.array_equal(labels[:, 0] < 0, labels[:, 1] < 0),
        "TOUCH_LABELS",
    )
    up, down = labels.T
    return np.bincount(np.where(up < 0, 0, 1 + up + 2 * down), minlength=5).tolist()


def counts(hist):
    _, neither, up, down, both = hist
    return [[neither + down, up + both], [neither + up, down + both]]


def prior(count):
    c = np.asarray(count, dtype=np.int64)
    need(
        c.shape == (2, 2) and (c > 0).all() and c[0].sum() == c[1].sum(),
        "TOUCH_CLASSES",
    )
    return np.log(c[:, 1] / c[:, 0]).astype(np.float32).astype(np.float64)


def expected(hist, count):
    prob = 1 / (1 + np.exp(-prior(count)))
    neg, pos = np.asarray(counts(hist)).T
    return float((pos * (1 - prob) ** 2 + neg * prob**2).sum() / (2 * old.a.B))


def check_batches(labels, schedule):
    hist = support(labels)
    count = counts(hist)
    visits = old.prefix.visits(schedule)
    b = old.a.B
    need(b == 256 and sum(v[-1] for v in visits) == len(labels), "TOUCH_ROWS")
    base_rate = prior(count)
    prob = torch.from_numpy(1 / (1 + np.exp(-base_rate)))
    cursor, error = 0, 0.0
    losses = []
    for *_, n in visits:
        y = torch.from_numpy(labels[cursor : cursor + n]).long()
        logits = torch.from_numpy(base_rate).repeat(n, 1).requires_grad_()
        loss = touch_brier(logits, y, nominal_batch_rows=b)
        (grad,) = torch.autograd.grad(loss, logits)
        want = ((prob - y) * prob * (1 - prob) / b).masked_fill(y < 0, 0)
        diff = float((grad - want).abs().max())
        need(diff <= 1e-14 and not grad[y < 0].count_nonzero(), "TOUCH_GRADIENT")
        error = max(error, diff)
        losses.append(loss.item())
        cursor += n
    da, db = (prob.numpy() - labels[labels[:, 0] >= 0]).T
    activity = float(((da + db) ** 2).sum() / (4 * b))
    direction = float(((da - db) ** 2).sum() / (4 * b))
    return dict(
        rows=cursor,
        batches=len(visits),
        tails=[s["tail"] for s in schedule],
        support=hist,
        counts=count,
        prior=[pos / (neg + pos) for neg, pos in count],
        brier_sum=math.fsum(losses),
        activity=activity,
        direction=direction,
        max_gradient_error=error,
        touch_sha256=old.moves.decade.digest(labels),
    )


def verdict(pages):
    need(set(pages) == set(map(str, old.prefix.CUTS)), "TOUCH_CUTS")
    for item in pages.values():
        s = item["support"]
        need(
            len(s) == 5
            and min(s) > 0
            and sum(s) == item["rows"]
            and item["counts"] == counts(s)
            and item["prior"] == [pos / (neg + pos) for neg, pos in item["counts"]]
            and 0 <= item["max_gradient_error"] <= 1e-14
            and math.isclose(
                item["brier_sum"], expected(s, item["counts"]), rel_tol=1e-12
            )
            and math.isclose(
                item["brier_sum"], item["activity"] + item["direction"], rel_tol=1e-12
            ),
            "TOUCH_ACCOUNTING",
        )
    need(
        sum(v["rows"] for v in pages.values()) == 424746
        and sum(v["batches"] for v in pages.values()) == 1661
        and pages["2024"]["rows"] == 212420,
        "TOUCH_TOTALS",
    )
    return dict(status="TARGET_ONLY", unique_rows=212420, visits=424746, batches=1661)


def measure(p, guard):
    return base.measure(p, guard, touch=sys.modules[__name__])


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "TOUCH_ENTRY")
    q = read(ref(QUALIFICATION))
    obs = read(q["host_observation"])
    h.fresh(obs["observation"]["completed_utc"])
    boot.require_idle_queue(obs["observation"], q["queued_maintenance"])
    need(obs["boot"] == h.current_live_boot(), "TOUCH_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
