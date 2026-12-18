"""Paired follow-up of the late-peak signal. No change to the forecasting function."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch

from gx1.audit import native_m5_historical_path_conditional_v1 as frozen

diag, prior, learning, host, ref, read, need = (
    frozen.diag,
    frozen.prior,
    frozen.learning,
    frozen.host,
    frozen.ref,
    frozen.read,
    frozen.need,
)
NAME = "M5_HISTORICAL_PATH_LATE_EXTREME_20261218_001"
ROOT = host.EVIDENCE / NAME
PARENT = {
    "path": str(frozen.ROOT / "TERMINAL.json"),
    "sha256": "7c0747a2dd056fea8d8b6a336bb6fd1ff56b7d007176f1f1c1862a4f0802baf1",
}
SCORES = ("own", "width", "signed", "scaled_own")


def plan():
    qr = ref(ROOT.with_name(NAME + "_SOURCE_QUALIFICATION.json"))
    q = read(qr)
    host.head_clear(q["source_commit"])
    need(
        q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(ref(host.typed(b)) == b for b in q["sources"]),
        "SOURCE",
    )
    t = read(PARENT)
    p = read(t["plan"])
    r = read(t["result"])
    lane = read(ref(host.POLICY))[frozen.NAME.lower()]
    need(
        t["status"] == "COMPLETE"
        and t["exit_code"] == 0
        and not t["test_data_used"]
        and lane["remaining_invocations"] == t["remaining_invocations"] == 0
        and not lane["execution_authorized"]
        and lane["terminal"] == PARENT
        and lane["result"] == t["result"]
        and r["optimizer_updates"] == 0
        and not r["directional_gate"]
        and p["ratio_limits_M5_H1"] == frozen.LIMITS,
        "CONSUMED_PARENT",
    )
    diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=frozen.NAME
    )
    origin = read(p["origin"])
    prior.metadata(origin)
    inputs = {k: p["inputs"][k] for k in ("2025", "2026", "epoch1")}
    for k, b in inputs.items():
        host.typed(b)
        need(b == origin["inputs"][k], "EXACT_DEV")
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
                "origin",
                "snapshot",
                "years",
                "timeframes",
                "horizons",
                "ratio_limits_M5_H1",
            )
        },
        "name": NAME,
        "qualification": qr,
        "source_commit": q["source_commit"],
        "parent_terminal": PARENT,
        "parent_plan": t["plan"],
        "parent_result": t["result"],
        "parent_final": lane["final_archive"],
        "evidence": [
            p["origin"],
            origin["parent_result"],
            *origin["scores"].values(),
            p["snapshot"],
        ],
        "output_root": str(ROOT),
        "output_names": [],
        "inputs": inputs,
        "maximum_invocations": 1,
        "training_authorized": False,
        "TEST_authorized": False,
        "optimizer_updates": 0,
        "question": "After the pooled AUC finding, does forecast growth in U still rank the second-half first high within fixed pairs, beyond forecast width growth?",
        "design": "Post hoc DEV only. No refit. Same fixed pairs and limits. Both halves observed. Same scheduled time at midpoint and endpoint. Strict late peak vs first occurrence. Require canonical count and AUC parity. Discordant pairs only, half credit score ties. Equal weight all 287 leads. Delete all pairs incident to each UTC week, without rematching.",
        "scores": list(SCORES),
        "control": "D mirror, signed difference, ATR-scaled growth, original tight subset. No selection.",
        "stop": "U directional timing requires concordance >0.5 and >width both periods and after every week deletion, tight own >0.5. No promotion even on positive results.",
        "resources": "CPU one torch thread, 12G/512M. Prior 105315-row five-part evaluation 170.81s. Two packs, one checkpoint, no tape or quote opens. Estimate 25-100s.",
    }


def paired(values, label, pairs, eligible, tight, week):
    a, b = pairs.T
    supported = eligible[a] & eligible[b]
    use = supported & (label[a] != label[b])
    need(use.any(), "DISCORDANT_PAIRS")
    direction = np.where(label[a[use]], 1, -1)
    ranks = 0.5 + 0.5 * direction[:, None] * np.sign(values[a[use]] - values[b[use]])
    blocks = week[pairs[use]].ravel()
    n = int(week.max()) + 1
    keep = len(ranks) - np.bincount(blocks, minlength=n)
    need((keep > 0).all(), "WEEKLY_SUPPORT")
    removed = np.stack(
        [
            np.bincount(blocks, weights=np.repeat(col, 2), minlength=n)
            for col in ranks.T
        ],
        axis=1,
    )
    loo = (ranks.sum(0) - removed) / keep[:, None]
    subset = tight[use]
    return dict(
        supported=int(supported.sum()),
        discordant=len(ranks),
        tight=int(subset.sum()),
        scores=ranks.mean(0).tolist(),
        tight_own=frozen.mean(ranks[subset, 0]),
    ), loo


def half(y, v, h, j, c, old, mask):
    actual = y[:, h, c] > y[:, j, c]
    score = v[:, h, c].astype(float) - v[:, j, c]
    # With identical support, monotone F32 conversion can only hide a strict increase.
    need(
        int(actual[mask].sum()) == round(old["late"] * int(mask.sum()))
        and frozen.auc(score[mask], actual[mask]) == old["late_peak_auc"],
        "CANONICAL_PEAK_AND_AUC",
    )
    return actual, score


def evaluate(pack, v, atr, old, cutoff):
    issue = pack["issue_ns"]
    y = pack["target_bps"]
    pairs = frozen.match(issue, pack["current_sign"], atr)
    need(len(pairs) == old["conditional"]["pairs"], "SAME_PAIR_COUNT")
    a, b = pairs.T
    ratio = np.maximum(atr[a], atr[b]) / np.minimum(atr[a], atr[b])
    tight = (ratio <= frozen.LIMITS["tight"]).all(1)
    week = frozen.weeks(issue)
    grid = frozen.scheduled_grid(issue[0], cutoff)
    start = np.searchsorted(grid, issue)

    def count(k):
        return np.searchsorted(grid, issue + (k + 1) * frozen.BAR) - start

    result = {}
    sides = ("up", "down")
    rows = {s: [] for s in sides}
    loo = {s: [] for s in sides}
    for h in range(1, frozen.H):
        j = (h + 1) // 2 - 1
        n, m = count(j), count(h)
        mask = np.isfinite(y[:, h, 1]) & np.isfinite(y[:, j, 1]) & (n > 0) & (m > n)
        previous = old["timing"]["by_lead"][h]
        need(int(mask.sum()) == previous["both"], "CANONICAL_BOTH_HALVES")
        axes = [
            half(y, v, h, j, c, previous["epoch1"][s], mask)
            for c, s in zip((1, 4), sides, strict=True)
        ]
        same = (n[a] == n[b]) & (m[a] == m[b])
        for i, s in enumerate(sides):
            label, own = axes[i]
            other = axes[1 - i][1]
            scaled = np.divide(
                own, atr[:, 0], out=np.zeros_like(own), where=atr[:, 0] > 0
            )
            values = np.column_stack((own, own + other, own - other, scaled))
            row, deleted = paired(values, label, pairs[same], mask, tight[same], week)
            rows[s].append(row)
            loo[s].append(deleted)
    for s in sides:
        average = np.mean([x["scores"] for x in rows[s]], axis=0)
        jack = np.mean(loo[s], axis=0)
        diff = jack[:, 0] - jack[:, 1]
        need(all(x["tight"] for x in rows[s]), "TIGHT_SUPPORT")
        strict = frozen.mean([x["tight_own"] for x in rows[s]])
        result[s] = dict(
            scores=dict(zip(SCORES, average.tolist(), strict=True)),
            tight_own=strict,
            delete_week=jack.tolist(),
            own_minus_width_range=[float(diff.min()), float(diff.max())],
            by_lead_10_to_1440=rows[s],
            passes=bool(
                average[0] > max(0.5, average[1])
                and (jack[:, 0] > 0.5).all()
                and (diff > 0).all()
                and strict > 0.5
            ),
        )
    return result


@torch.no_grad()
def measure(p, guard):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(learning.SEED)
    _, scores, stats, layout, *_ = prior.metadata(read(p["origin"]))
    old = read(p["parent_result"])["years"]
    guard["active_inputs"] = [p["inputs"]["epoch1"]["path"]]
    model = learning.PathModel(stats)
    buffers = {k: x.clone() for k, x in model.named_buffers()}
    learning.restore(model, read(p["epoch1_record"]))
    need(
        all(torch.equal(x, buffers[k]) for k, x in model.named_buffers()),
        "SAME_STATISTICS",
    )
    model.eval()
    before = {k: x.clone() for k, x in model.state_dict().items()}
    years = {}
    columns = [
        layout["names"].index(k)
        for k in ("snapshot:signal:ctx_cont.atr_bps", "snapshot:H1:atr_bps_14")
    ]
    for year in p["years"]:
        key = str(year)
        pack = learning.load_pack(p, year, guard)
        atr = pack["values"][:, columns].astype(float)
        v, _logits = frozen.replay(pack, {"epoch1": model}, {"epoch1": scores[key]})[
            "epoch1"
        ]
        del pack["values"], _logits
        years[key] = evaluate(pack, v, atr, old[key], learning.year_bounds(year)[2])
        print(
            "PAIRED_LATE",
            year,
            years[key]["up"]["scores"],
            years[key]["down"]["scores"],
            flush=True,
        )
        del v, pack
    need(
        all(torch.equal(x, before[k]) for k, x in model.state_dict().items())
        and all(x.grad is None for x in model.parameters()),
        "FROZEN_MODEL",
    )
    return dict(
        years=years,
        gate=all(v["up"]["passes"] for v in years.values()),
        canonical_count_and_auc_parity=True,
        optimizer_updates=0,
        model_weights_unchanged=True,
        test_data_used=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
