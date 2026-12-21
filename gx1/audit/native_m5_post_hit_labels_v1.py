"""Build reusable post-hit sequence labels for ten years on the native TRAIN clock."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
import torch
from gx1.audit import native_m5_post_hit_decade_v1 as decade
from gx1.audit import native_m5_post_hit_v1 as task
from gx1.audit import native_m5_passage_ordered_check_v1 as ordered_check
from gx1.contracts import market_state_native_m5_targets_v1 as native

h, diag, boot, need, ref, read = (
    decade.h,
    decade.diag,
    decade.boot,
    decade.need,
    decade.ref,
    decade.read,
)
a, base, source = task.a, task.a.base, decade.source
NAME = "M5_FIRST_PASSAGE_POST_HIT_LABELS_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT_NAME = decade.NAME
PARENT = dict(
    path=str(decade.ROOT / "TERMINAL.json"),
    sha256="7f0c6247a4c355bf5cc3663a02f87530f64289c1c5792e055847fc19aa0b0d90",
)
YEARS = decade.YEARS
FIELDS = ("end", "outcome", "present", "crossings", "close")
CUTS = (2022, 2023, 2024, 2025)


def filename(year):
    return f"LABELS_{year}.npz"


def protocol():
    return dict(
        years=list(YEARS),
        function=task.path.FUNCTION,
        horizons=list(base.HORIZONS),
        batch=a.B,
        scope="TRAIN labels only. Original raw 2009-24 M5 history and manifest, every eligible 2015-24 issue. No model, statistics fit, calibration, feature selection, future cohorts or external data.",
        target="Original issue ATR14 and 0.5 ATR barriers from the exact +5 close. Same-bar ties remain ambiguous. First missing open bar censors ordered risk. Retain endpoint pairs, including neutral and unknown, on the original clock. Never select issues on outcomes.",
        checks="Recreate canonical price facts and all first, opposite and directional labels. Require exact frozen target digest and lead counts for 2021-24 and identical first risk counts. Check paired chronology for the 2015 and 2021 starts.",
        cuts=list(CUTS),
        purge="Exclusive January boundary for every full 24-hour maturity, applied to the earlier TRAIN prefix and each later validation year separately. No shuffled rows. 2025 marks the TRAIN end only.",
        limitation="Label support and time separation do not qualify fitting, scaling, DEV or predictive edge.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]
    done = ev["post_hit_decade"]
    t = read(PARENT)
    prev = read(t["plan"])
    prior = read(t["result"])
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"]
        == prev["first_comparison"]
        == goal["direction_program"]["first_comparison"]
        and goal["direction_program"]["decade"]["evidence"] == t["result"]
        and not goal["direction_program"]["launch_authority"]
        and not goal["direction_program"]["regime_robustness"]["scale_authority"],
        "LABEL_QUALIFICATION",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == done["terminal"] == PARENT
        and t["plan"] == done["plan"] == lane["plan"]
        and t["result"] == lane["result"] == done["result"]
        and t["result"]["sha256"]
        == "8eae4ec454b303b080a12a8bfc359b109b1743540a9e1d1d6c4660f5f363a901"
        and lane["final_archive"] == done["final_archive"]
        and lane["final_archive"]["sha256"]
        == "8843c5c3afd9d48c7eaa87cc8174aca64be39381e1be3a835813255266079994"
        and t["status"] == "COMPLETE"
        and lane["state"] == "COMPLETE_CONSUMED"
        and t["remaining_invocations"]
        == t["exit_code"]
        == lane["remaining_invocations"]
        == 0
        and t["source_unchanged"]
        and not any(
            (
                t["relaunch_allowed"],
                t["test_data_used"],
                lane["execution_authorized"],
                lane["training_authorized"],
            )
        ),
        "LABEL_PARENT",
    )
    diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    decade.check_result(prior, prev)
    old = ev["post_hit_initial"]
    witness = read(old["result"])
    original = read(old["plan"])
    need(
        old["plan"] == witness["plan"] == read(old["terminal"])["plan"]
        and old["result"] == read(old["terminal"])["result"]
        and old["result"]["sha256"]
        == "ac9ca25ded56184c5011340e72cd5cf388f954894de91bb0f89c63177bfea55c"
        and old["plan"]["sha256"]
        == "fe81b7f998de0606d0baff221f35dd1340286227e27e05e04b7aa709ae225563"
        and original["function"] == task.path.FUNCTION
        and witness["source_unchanged"]
        and not any(
            witness[k] for k in ("optimizer_updates", "test_data_used", "dev_scored")
        )
        and original["axes"] == prev["prior_axes"]
        and original["raw"]["raw_plan"] == decade.raw.RAW_PLAN
        and original["horizons"] == list(base.HORIZONS)
        and callable(ordered_check.facts)
        and task.H == 288
        and a.B == 256
        and a.first.hit.THRESHOLD == 0.5
        and task.TICK * task.H == decade.DAY
        and base.FIT_END == decade.END,
        "LABEL_ORIGINAL",
    )
    spec = prev["feature_source_spec"]
    metadata = prev["feature_source_metadata"]
    need(
        decade.source_prefix(
            read(decade.raw.RAW_PLAN), source.source_manifest(spec["manifest"])
        )
        == (spec, metadata, prev["annual"]),
        "LABEL_SOURCE",
    )
    inputs = {k: v for k, v in prev["inputs"].items() if k != "witness"}
    need(
        len(inputs) == 16
        and all(h.typed(x).suffix == ".parquet" for x in inputs.values()),
        "LABEL_INPUTS",
    )
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        first_comparison=q["first_comparison"],
        parent_plan=t["plan"],
        parent_terminal=PARENT,
        parent_result=t["result"],
        parent_final=lane["final_archive"],
        evidence=[
            old["terminal"],
            old["result"],
            old["plan"],
            original["sequence_result"],
            spec["manifest"],
            decade.raw.RAW_PLAN,
            prior["snapshot"],
        ],
        expected_boot=read(q["host_observation"])["boot"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[filename(y) for y in YEARS],
        source_spec=spec,
        source_metadata=metadata,
        axes=prior["axes"],
        years=list(YEARS),
        original=old["result"],
        original_first=read(original["sequence_result"])["train_counts"],
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        model_forwards=0,
        selection=False,
    )


def range_rows(clock, rows, first, until):
    """Select by calendar only, keeping a strict full-day maturity buffer."""
    lower = source.ns(f"{first}-01-01T00:00:00+00:00")
    upper = source.ns(f"{until}-01-01T00:00:00+00:00")
    need(
        first in YEARS
        and until in CUTS
        and first < until
        and clock.ndim == 1
        and clock.shape == rows.shape
        and clock.dtype == rows.dtype == np.int64
        and (np.diff(clock) > 0).all()
        and (np.diff(rows) == 1).all(),
        "LABEL_ORDER",
    )
    start, stop, edge = map(
        int, np.searchsorted(clock, [lower, upper - decade.DAY, upper])
    )
    need(
        start < stop and lower <= clock[start] and clock[stop - 1] + decade.DAY < upper,
        "LABEL_EXCLUSIVE",
    )
    return dict(
        first_source_row=int(rows[start]),
        last_source_row=int(rows[stop - 1]),
        first_issue_ns=int(clock[start]),
        last_issue_ns=int(clock[stop - 1]),
        last_target_maturity_ns=int(clock[stop - 1]) + decade.DAY,
        rows=stop - start,
        excluded_tail=edge - stop,
        issue_ns_sha256=decade.digest(clock[start:stop]),
        source_rows_sha256=decade.digest(rows[start:stop]),
    )


def chronological(clock, rows):
    result = {}
    for cut in CUTS:
        recent = range_rows(clock, rows, 2021, cut)
        history = range_rows(clock, rows, 2015, cut)
        need(
            history["last_source_row"] == recent["last_source_row"]
            and history["rows"] - recent["rows"] == decade.EARLY,
            "LABEL_MATCH",
        )
        validation = range_rows(clock, rows, cut, cut + 1) if cut < 2025 else None
        if validation is not None:
            need(
                history["last_target_maturity_ns"] < validation["first_issue_ns"]
                and history["last_source_row"] + history["excluded_tail"] + 1
                == validation["first_source_row"],
                "LABEL_PURGE",
            )
        result[str(cut)] = dict(recent=recent, history=history, validation=validation)
    return result


def confirm(original, report):
    for key in ("rows", "label_sha256", "counts", "exposures", "events"):
        need(original[key] == report[key], "LABEL_PARITY_" + key)


def materialize_year(p, tape, year, old):
    meta = p["axes"][str(year)]
    rows = np.arange(
        meta["first_source_row"], meta["last_source_row"] + 1, dtype=np.int64
    )
    issue = tape.issue_ns[rows]
    need(
        np.array_equal(tape.source_row[rows], rows)
        and decade.year_axis(str(year), rows, issue) == meta,
        "LABEL_FEATURE_JOIN",
    )
    n = len(rows)
    pack = dict(issue_ns=issue, source_rows=rows)
    z = a.first.competing_passage(tape, pack, decade.END, delay=1)
    z.update(pack)
    clock = a.clock(issue)
    end, code = a.tensors(z)
    seen = torch.empty_like(clock)
    cross = torch.empty((n, task.H - 1), dtype=torch.int8)
    side = torch.empty((n, task.H), dtype=torch.int8)
    risk = torch.zeros(4, dtype=torch.int64)
    counts = torch.zeros((task.H, 3), dtype=torch.int64)
    exp = torch.zeros((task.H - 2, 2), dtype=torch.int64)
    events = torch.zeros_like(exp)
    hour = np.zeros(9, dtype=np.int64)
    pack["target_bps"] = np.empty((n, task.H, 7), np.float32)
    for i in range(0, n, 2048):
        sl = slice(i, i + 2048)
        facts = base.path_targets.gather_horizon_path(
            tape,
            issue[sl],
            source_rows=rows[sl],
            horizon_minutes=base.HORIZONS,
            fold_upper_ns=decade.END,
        )
        need(
            np.array_equal(facts["native_source_rows"], rows[sl])
            and np.array_equal(facts["atr_asof"], z["atr_asof"][sl])
            and np.array_equal(np.isfinite(facts["target_bps"]), facts["raw_mask"]),
            "LABEL_FACTS",
        )
        pack["target_bps"][sl] = facts["target_bps"]
        del facts
        y, use, hit, state = task.labels(tape, pack, z, clock, sl)
        need(
            torch.equal(end[sl], y[0])
            and torch.equal(code[sl], y[1])
            and bool((hit <= use).all()),
            "LABEL_ORDERED",
        )
        seen[sl], cross[sl], side[sl] = y[2:]
        risk += a.risk.exposure_counts(end[sl], code[sl], clock[sl])
        exp += use.sum(0)
        events += hit.sum(0)
        hour += np.bincount(state, minlength=9)
        for k in range(3):
            counts[:, k] += (y[-1] == k).sum(0)
    parity = a.verify_original(tape, pack, decade.END)
    del pack["target_bps"]
    targets = (end, code, seen, cross, side)
    digest = task.target_digest(pack, clock, targets)
    need(
        parity == 3 * a.B
        and (counts.sum(1) <= n).all()
        and (events <= exp).all()
        and int(hour.sum()) == n
        and (risk > 0).all(),
        "LABEL_COUNTS",
    )
    report = dict(
        rows=n,
        label_sha256=digest,
        counts=counts.tolist(),
        exposures=exp.tolist(),
        events=events.tolist(),
        first_risk=risk.tolist(),
        hour_states=hour.tolist(),
        hour_sides=np.bincount(side[:, task.HOUR].numpy() + 1, minlength=4).tolist(),
        canonical_checks=parity,
        first_outcome=np.bincount(code.numpy() + 1, minlength=5).tolist(),
    )
    if year in a.TRAIN:
        confirm(old[str(year)], report)
    arrays = dict(
        **pack,
        clock=clock.numpy(),
        **{k: v.numpy() for k, v in zip(FIELDS, targets, strict=True)},
    )
    report["output"] = a.save(p, filename(year), arrays)
    return report


def check_result(r, p):
    records = r["years"]
    need(
        set(records) == set(p["axes"])
        and sum(x["rows"] for x in records.values()) == decade.ROWS
        and r["original_first"] == p["original_first"]
        and r["chronology"]["2025"]["history"]["rows"] == decade.ROWS
        and r["chronology"]["2025"]["validation"] is None
        and r["batches_per_epoch"] == 2772
        and not any(
            r[k]
            for k in (
                "optimizer_updates",
                "model_forwards",
                "selection",
                "training_authorized",
                "test_data_used",
                "dev_scored",
                "scaling_authorized",
            )
        ),
        "LABEL_RESULT",
    )
    old = read(p["original"])["labels"]
    for year, x in records.items():
        h.typed(x["output"]["arrays"], ROOT / filename(year))
        need(
            x["rows"]
            == p["axes"][year]["rows"]
            == sum(x["hour_sides"])
            == sum(x["hour_states"])
            == sum(x["first_outcome"])
            and set(x["output"]["array_headers"])
            == set(FIELDS) | {"clock", "source_rows", "issue_ns"},
            "LABEL_SUPPORT",
        )
        if year in old:
            confirm(old[year], x)


def measure(p, guard):
    torch.set_num_threads(1)
    guard["active_inputs"] = [x["path"] for x in p["inputs"].values()]
    source.checked_inputs(p)
    bars, ohlc, decoded = source.read_source(p)
    source.checked_inputs(p)
    guard["active_inputs"] = []
    need(
        len(bars) == decoded == 1109657 and bars[-1] + task.TICK < decade.END,
        "LABEL_HISTORY",
    )
    tape = native.build_native_m5_targets(
        bars, ohlc, source_ref=p["source_spec"]["manifest"], cutoff_ns=decade.END
    )
    del bars, ohlc
    chronology = chronological(tape.issue_ns, tape.source_row)
    need(chronology["2025"]["history"]["excluded_tail"] == 265, "LABEL_CUTOFF")
    print("LABEL_TAPE", decoded, flush=True)
    old = read(p["original"])["labels"]
    records = {}
    for year in YEARS:
        row = materialize_year(p, tape, year, old)
        records[str(year)] = row
        print("LABEL_READY", year, row["rows"], flush=True)
    first = np.sum([records[str(y)]["first_risk"] for y in a.TRAIN], axis=0).tolist()
    r = dict(
        years=records,
        original_first=first,
        chronology=chronology,
        batches_per_epoch=sum((x["rows"] + a.B - 1) // a.B for x in records.values()),
        selection=False,
        training_authorized=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        optimizer_updates=0,
        model_forwards=0,
    )
    check_result(r, p)
    need(
        set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()}
        | {str(ROOT / name) for name in p["output_names"]}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "LABEL_BOOKEND",
    )
    return r


def main():
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "LABEL_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "LABEL_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)


if __name__ == "__main__":
    main()
