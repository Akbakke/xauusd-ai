"""Strict TRAIN windows, annual batches and shared issue-time regime cutoffs."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_ten_moments_v1 as prev

h, diag, boot, need, read, ref = prev.h, prev.diag, prev.boot, prev.need, prev.read, prev.ref
s, init, ten = prev.s, prev.init, prev.ten
a, regime, strength = s.a, s.regimes, s.s
decade = init.decade
NAME = "M5_FIRST_PASSAGE_POST_HIT_PREFIX_20261221_001"
PARENT_NAME = prev.NAME
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="41bb38053a1884ddc24dee6c42ccc6ee0280aca2563e3808840eee310946c013",
)
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
ROOT = h.EVIDENCE / NAME
CUTS = (2022, 2023, 2024)


def protocol():
    return dict(
        gate=ten.evaluation(),
        scope="TRAIN only. Six original starts. Both arms use the same subsequent year, shared latest prior TRAIN issues from 2021 and identical year tails. Verify first, opposite and close support on the shortened batch. No fitting or forecast.",
        window="Keep all issues with 24h maturity strictly before 1 January UTC, including unknowns. No later data in weights, normalization, priors, calibration or cutoffs.",
        regimes="Compute common H1 ADX and ATR boundaries on scheduled +5/+60 issues of the earlier recent arm. Closed M5 through D1 at issue. Lock each pair before appending its next year. Sessions may overlap. Count support, never select.",
        confidence="Only after a separate fit of that fold's recent sequence and PCONTRAST. Use earlier scheduled scores with strength.boundaries, keep ties. Full-epoch thresholds and models are ineligible.",
        limitation="Structural and coverage checks only. Scheduled validation counts are neither predictions nor proof of adequate calls on both sides. Reused TRAIN years. No DEV, TEST, scale or launch authority.",
    )


def visits(schedule):
    """Actual batch order. A cut within December also shortens the last batch."""
    seq = []
    end = year = None
    for row in schedule:
        n = row["rows"]
        need(
            n == row["stop"] - row["first"] > 0
            and row["batches"] == (n + a.B - 1) // a.B
            and row["tail"] == n % a.B
            and (end is None or (end == row["first"] and year + 1 == row["year"])),
            "PREFIX_ORDER",
        )
        year, end = row["year"], row["stop"]
        for i in range(row["batches"]):
            seq.append([len(seq) + 1, 1, year, i, min(a.B, n - i * a.B)])
    need(seq and sum(x[-1] for x in seq) == schedule[-1]["stop"] - schedule[0]["first"], "PREFIX_TOTAL")
    return seq


def schedules(source, starts, folds):
    need([z["validation_year"] for z in folds] == list(CUTS), "PREFIX_CUTS")
    result = {}
    for fold in folds:
        cut = fold["validation_year"]
        axes = source["chronology"][str(cut)]
        val = axes["validation"]
        need(
            val["rows"] == fold["validation_rows"]
            and val["first_issue_ns"] >= init.warm.cut_ns(cut)
            and val["last_target_maturity_ns"] < init.warm.cut_ns(cut + 1)
            and all(v == val[k] for k, v in source["axes"][str(cut)].items()),
            "PREFIX_HOLDOUT",
        )
        for arm in init.warm.SCOPES:
            key = f"{cut}_{arm}"
            axis = axes[arm]
            spec = fold[arm]
            pop = starts[key]["population"]
            rows = init.cold.batches(source["axes"], axis)
            seq = visits(rows)
            need(
                rows == source["schedule"][key]
                and seq[-1][2] == cut - 1
                and len(seq) == spec["batches"]
                and seq[-1][-1] == spec["last_batch"]
                and axis["rows"] == spec["rows"] == pop["issue_rows"]
                and pop["cutoff_ns"] == init.warm.cut_ns(cut) > axis["last_target_maturity_ns"]
                and pop["last_issue_ns"] + decade.DAY == axis["last_target_maturity_ns"]
                and all(
                    pop["selected_" + k] == axis[k] for k in ("issue_ns_sha256", "source_rows_sha256")
                )
                and rows[-1]["stop"] + fold["purged_training_tail"] == val["first_source_row"],
                "PREFIX_START",
            )
            result[key] = rows
        recent = result[f"{cut}_recent"]
        need(recent == result[f"{cut}_history"][-len(recent) :], "PREFIX_COMMON")
    return result


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    p = read(ref(h.POLICY))
    goal = p["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = s.check.closed(p, PARENT_NAME, PARENT)
    ev = goal["evidence"]
    reg = program["regime_robustness"]
    split = reg["train_prefix_reconciliation"]
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and not program["launch_authority"]
        and not reg["scale_authority"]
        and not split["full_fit_thresholds_eligible"]
        and parent["result"] == program["decade"]["ten_moments_evidence"]
        and program["decade"]["one_epoch_gate"] == ten.evaluation(),
        "PREFIX_SOURCES",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    origin = s.check.closed(p, init.PARENT_NAME, init.PARENT)
    cold = read(origin["plan"], init.cold.PLAN)
    data = read(split["labels"])
    starts = read(split["starts"])["starts"]
    warm = read(cold["parent_plan"], init.warm.PLAN)
    need(
        cold["protocol"] == init.cold.protocol()
        and cold["parent_result"] == split["starts"] == ev["post_hit_starts"]["result"]
        and warm["parent_result"] == split["labels"] == ev["post_hit_labels"]["result"]
        and cold["chronology"] == data["chronology"] == warm["chronology"]
        and origin["result"] == ev["post_hit_restore"]["result"]
        and split["batch_size"] == a.B == 256
        and read(cold["snapshot"])["archive"] == cold["inputs"]["archive"]
        and tuple(a.TRAIN) == (2021, *CUTS)
        and s.AT == 11,
        "PREFIX_BIND",
    )
    sched = schedules(cold, starts, split["folds"])
    initial = ev["post_hit_ten_initial"]["result"]
    need(
        initial == program["decade"]["initial_evidence"]
        and read(initial)["native_forwards"] == ten.TOTAL,
        "PREFIX_INITIAL",
    )
    inputs = {k: cold["inputs"][k] for k in ("archive", *map(str, a.TRAIN))}
    need(
        all(data["years"][str(y)]["output"]["arrays"] == inputs[str(y)] for y in a.TRAIN),
        "PREFIX_INPUT",
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=[
            init.PARENT,
            origin["plan"],
            origin["result"],
            cold["parent_plan"],
            split["starts"],
            split["labels"],
            cold["snapshot"],
            initial,
        ],
        restore_plan=origin["plan"],
        initial=initial,
        starts=split["starts"],
        label_result=split["labels"],
        axes=cold["axes"],
        snapshot=cold["snapshot"],
        chronology=cold["chronology"],
        schedule=sched,
        years=list(a.TRAIN),
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        dev_scored=False,
        selection=False,
        training_authorized=False,
        TEST_authorized=False,
    )


def partition(annual, item, provider, cut):
    """Slice *all* target and clock tensors before the trainer counts the last batch."""
    rows, targets, clock = annual
    n = item["rows"]
    dates = provider.issue_ns[rows]
    limit = init.warm.cut_ns(cut) - decade.DAY
    need(
        0 < n <= len(rows)
        and len(rows) == len(clock)
        and all(len(z) == len(rows) for z in targets)
        and rows[0] == item["first"]
        and rows[n - 1] + 1 == item["stop"]
        and np.all(np.diff(rows) == 1)
        and np.all(np.diff(dates) > 0)
        and n == int(np.searchsorted(dates, limit)),
        "PREFIX_PARTITION",
    )
    return rows[:n], tuple(t[:n] for t in targets), clock[:n]


def lock(issue, scheduled, values, axis, cut):
    n = axis["rows"]
    limit = init.warm.cut_ns(cut)
    need(
        issue.dtype == np.int64
        and issue.ndim == 1
        and issue.shape == scheduled.shape
        and len(values) == len(issue) == len(scheduled)
        and len(issue) >= n > 0
        and scheduled.dtype == np.bool_
        and np.all(np.diff(issue) > 0)
        and n == np.searchsorted(issue, limit - decade.DAY)
        and issue[-1] < limit
        and decade.digest(issue[:n]) == axis["issue_ns_sha256"]
        and issue[n - 1] + decade.DAY == axis["last_target_maturity_ns"] < limit,
        "PREFIX_CLOCK",
    )
    take = scheduled[:n]
    x = values[:n][take]
    cuts = regime.boundaries(x)
    for i, k in enumerate(regime.FIELDS[1:], 1):
        column = x[:, 2, i]
        for m, threshold in enumerate(cuts[k], 1):
            need(
                3 * int((column < threshold).sum())
                < m * len(x)
                <= 3 * int((column <= threshold).sum()),
                "PREFIX_QUANTILE",
            )
    return dict(fit_rows=n, issued=len(x), scheduled_sha256=decade.digest(issue[:n][take]), limits=cuts)


def confidence_cuts(issue, gap, axis, cut, validated_lock):
    """Consumers must supply the exact earlier fit predictions in original order."""
    need(
        issue.dtype == np.int64
        and issue.ndim == 1
        and issue.shape == gap.shape
        and len(issue) == axis["rows"] > 0
        and np.all(np.diff(issue) > 0)
        and decade.digest(issue) == axis["issue_ns_sha256"]
        and issue[-1] + decade.DAY == axis["last_target_maturity_ns"] < init.warm.cut_ns(cut),
        "PREFIX_CONFIDENCE_AXIS",
    )
    calendar = a.clock(issue)
    take = (calendar[:, 0] & calendar[:, s.AT]).numpy()
    need(
        int(take.sum()) == validated_lock["issued"]
        and decade.digest(issue[take]) == validated_lock["scheduled_sha256"],
        "PREFIX_CONFIDENCE_CLOCK",
    )
    return strength.boundaries(strength.confidence(gap[take]))


def coverage(values, issued, side, issue, cuts):
    groups = {k: m for k, m in regime.groups(values, cuts)}
    groups["session"] = dict(strength.sessions(issue))

    def report(mask):
        counts = np.bincount(side[issued & mask].astype(np.int64) + 1, minlength=4)
        need(len(counts) == 4 and int(counts.sum()) == int((issued & mask).sum()), "PREFIX_COUNTS")
        return dict(issued=int(counts.sum()), unknown_equal_up_down=counts.tolist())

    result = {k: {z: report(mask) for z, mask in masks.items()} for k, masks in groups.items()}
    result["all"] = report(np.ones_like(issued))
    return result


def measure(p, guard):
    a.reset()
    provider = s.check.load_provider(p, "archive", guard)
    initial = read(p["initial"])["years"]
    records = read(p["label_result"])["years"]
    for cut in CUTS:
        for arm in init.warm.SCOPES:
            init.warm.fit_axis(p["chronology"][str(cut)][arm], cut, arm, provider.issue_ns)
    locks, checks, validation = {}, {}, {}
    past = []
    for year in a.TRAIN:
        k = str(year)
        if year in CUTS:
            locks[k] = lock(
                *(np.concatenate(z) for z in zip(*past, strict=True)),
                p["chronology"][k]["recent"],
                year,
            )
        annual = init.partition(p, guard, year, records[k], provider)
        rows, targets, clock = annual
        issue = provider.issue_ns[rows]
        issued = (clock[:, 0] & clock[:, s.AT]).numpy()
        side = targets[-1][:, s.AT].numpy()
        need(not ((side >= 0) & ~issued).any(), "PREFIX_MISSING")
        values, proof = regime.closed_context(provider, issue, year)
        if year in CUTS:
            validation[k] = coverage(values, issued, side, issue, locks[k]["limits"])
        past.append((issue, issued, values))
        base = initial[k]["support"]
        checks[k] = dict(
            clock=proof, rows=len(rows), scheduled=int(issued.sum()), year_tail_support=base[-1]
        )
        actual = init.epoch.support(targets, clock, len(base) - 1, (len(rows) - 1) % a.B + 1)
        need(actual == base[-1], "PREFIX_SUPPORT")
        if year < 2024:
            item = p["schedule"][str(year + 1) + "_recent"][-1]
            ids, y, t = partition(annual, item, provider, year + 1)
            i = item["batches"] - 1
            short = init.epoch.support(y, t, i, item["tail"] or a.B)
            need(
                all(v <= b for v, b in zip(short, base[i], strict=True))
                and (len(ids) < len(rows) or short == base[-1]),
                "PREFIX_TAIL",
            )
            checks[k]["last_train_support"] = short
        del annual, clock, targets, side
    full = regime.boundaries(np.concatenate([x[m] for _, m, x in past]))
    need(
        sum(len(t) for t, _, _ in past) == 283363
        and sum(int(m.sum()) for _, m, _ in past) == 280975
        and set(guard["physical_payload_opens"]) == {x["path"] for x in p["inputs"].values()}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "PREFIX_COMPLETE",
    )
    return dict(
        locks=locks,
        validation=validation,
        checks=checks,
        full_comparison_only=full,
        optimizer_updates=0,
        model_forwards=0,
        dev_scored=False,
        test_data_used=False,
        training_authorized=False,
        selection=False,
        confidence_fitted=False,
        economic_edge_proven=False,
        scaling_authorized=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "PREFIX_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "PREFIX_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
