"""Audit a frozen raw close forecast against the actual market-state targets at +60."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import hashlib
import io
import sys
import zipfile
import numpy as np
from gx1.audit import native_m5_post_hit_move_prior_v1 as prev
from gx1.contracts import market_state_native_m5_targets_v1 as native

h, need, read, ref, boot, diag = (
    prev.h,
    prev.need,
    prev.read,
    prev.ref,
    prev.boot,
    prev.diag,
)
pool, blocks, decade, a, w = prev.pool, prev.blocks, prev.decade, prev.a, prev.w
NAME = "M5_FIRST_PASSAGE_POST_HIT_ACTIVE_STATE_20261223_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION = (
    h.EVIDENCE / (NAME + "_" + tag + ".json")
    for tag in ("PLAN", "SOURCE_QUALIFICATION")
)
PARENT = dict(
    path=str(prev.ROOT / "TERMINAL.json"),
    sha256="f95982c996bf60c68c4deaf0591efc0f6cf7bc845d2fb17b5777f6a36765a585",
)
AT = native.DIRECTION_PATH_STATE_HORIZONS.index(60)
FIELDS = ("activity", "activity_known", "direction_known", "up")


def protocol():
    return dict(
        scope="Original 2022-24 TRAIN folds. Assess compatibility of binary +5 to +60 calls with a distinct future dynamic state on all native scales at +60 only. No threshold, selection, forecast change, training, DEV scoring, TEST, trading or scale.",
        source="Authenticate full immutable target archive. Decode only the prefix ending before 2025. Verify future state against the later current state at exactly +60. No future metadata in predictions.",
        contract=native.direction_path_target_contract()["contract_sha256"],
        sample="All known unequal original pairs. Separately count QUIET, unknown activity, active unknown direction and active known. QUIET keeps its latent direction. An observed first reversal before or at +60 survives later censoring. Distinguish returns to initial direction.",
        hypothesis="Excess UP calls persist in 2024 even among genuinely active states with known direction on every scale. Require all five paired four-week lower 2.5 percentiles above zero on supported panels. Diagnostic only, no inference of prospective filter quality.",
        controls="Report agreement with raw sign and current direction persistence on matched support, both recalls, turns versus ordered barrier crossings, monthly and regime variation. Never interpret a raw close score as a calibrated state probability.",
        support=blocks.protocol()["support"],
        uncertainty=pool.protocol()["blocks"],
        seed=blocks.SEED,
    )


def certified(node):
    link = node["direction_path_work"]["genuine_full_day_DATA"]
    t, b, r = (read(link[k]) for k in ("terminal", "plan", "result"))
    final = link["physical_FINAL"]["receipt"]
    ack = read(final)
    cert = r["outputs"]["direction_path_target_certificate"]
    c = read(cert)
    target = r["outputs"]["direction_path_target_arrays"]
    need(
        link["result"]["sha256"]
        == "ff7488513feccd02c6f1248c0647f6bf2dc9d3203e4a83d8ea761816de3558d4"
        and t["result"] == link["result"]
        and t["plan"] == link["plan"] == r["plan"]
        and t["status"] == "COMPLETE"
        and t["exit_code"] == 0
        and not t["test_data_used"]
        and r["data_qualified"]
        and r["source_unchanged"]
        and not r["test_data_used"]
        and not any(
            b[k] for k in ("M1_used", "GC_used", "TEST_authorized", "TEST_read_allowed")
        )
        and ack["run_id"] == b["name"]
        and ack["label"] == "FINAL"
        and ack["independent_member_readback"]
        and c["target_contract"] == native.direction_path_target_contract()
        and c["target_arrays"] == target
        and c["lower_ns"] == prev.source.ns("2021-01-01T00:00:00+00:00")
        and c["rows"] == 354550
        and not c["M1_used"]
        and not c["TEST_rows"]
        and c["fit_cutoff_ns"] <= prev.source.SEALED_TEST_START_NS,
        "ACTIVE_STATE_SOURCE",
    )
    return (
        target,
        cert,
        [final, cert, *(link[k] for k in ("plan", "terminal", "result"))],
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, policy = read(ref(QUALIFICATION)), read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    prog = goal["direction_program"]
    lane = pool.scored.check.closed(policy, prev.NAME, PARENT)
    last = read(lane["result"], prev.ROOT / "RESULT.json")
    old = read(lane["plan"], prev.PLAN)
    folds, inputs, evidence = pool.folds(policy)
    target, cert, proof = certified(node)
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == prog["first_comparison"]
        and not prog["launch_authority"]
        and not prog["regime_robustness"]["scale_authority"]
        and not prog["decade"]["scaling_authorized"]
        and lane["result"]
        == goal["evidence"]["post_hit_move_prior"]["result"]
        == prog["decade"]["move_prior_evidence"]
        and last["plan"] == lane["plan"]
        and last["source_unchanged"]
        and last["decision"] == prev.comparison(last["pages"])
        and old["protocol"] == prev.protocol()
        and folds == old["folds"]
        and all(old["inputs"][k] == v for k, v in inputs.items())
        and read(cert)["source_manifest"] == old["source_spec"]["manifest"],
        "ACTIVE_STATE_SCOPE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=prev.NAME
    )
    rows = sum(meta["total_rows"] for meta in old["source_metadata"].values())
    need(rows == 1109657 - decade.PRIOR, "ACTIVE_STATE_ROWS")
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        folds=folds,
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        output_root=str(ROOT),
        expected_boot=read(q["host_observation"])["boot"],
        inputs=dict(inputs, states=target),
        state_certificate=cert,
        train_rows=rows,
        evidence=[q["host_observation"], *proof, *evidence],
        output_names=[],
        maximum_invocations=1,
        optimizer_updates=0,
        model_forwards=0,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        selection=False,
    )


def prefix(archive, name, header, n):
    with archive.open(name + ".npy") as stream:
        fmt = np.lib.format
        version = fmt.read_magic(stream)
        need(version in ((1, 0), (2, 0)), "ACTIVE_STATE_NPY")
        shape, order, dtype = (
            fmt.read_array_header_1_0
            if version == (1, 0)
            else fmt.read_array_header_2_0
        )(stream)
        need(
            list(shape) == header["shape"]
            and dtype.str == header["dtype"]
            and not order
            and not dtype.hasobject
            and 0 < n <= shape[0],
            "ACTIVE_STATE_HEADER",
        )
        size = int(np.prod(shape[1:])) * dtype.itemsize
        need(
            stream.tell() + shape[0] * size == archive.getinfo(name + ".npy").file_size,
            "ACTIVE_STATE_SIZE",
        )
        out = (
            np.empty((n, *shape[1:2]), dtype)
            if name.startswith("state_")
            else np.empty((n, *shape[1:]), dtype)
        )
        for i in range(0, n, 4096):
            count = min(4096, n - i)
            block = np.frombuffer(stream.read(count * size), dtype).reshape(
                count, *shape[1:]
            )
            out[i : i + count] = block[:, :, AT] if name.startswith("state_") else block
        return out


def states(p, guard):
    binding = p["inputs"]["states"]
    guard["active_inputs"] = [binding["path"]]
    payload = h.typed(binding).read_bytes()
    guard["active_inputs"] = []
    need(hashlib.sha256(payload).hexdigest() == binding["sha256"], "ACTIVE_STATE_SHA")
    headers = read(p["state_certificate"])["array_headers"]
    keys = [
        "issue_ns",
        "source_rows",
        "first_event_observed",
        "first_event_time_ns",
        "risk_known_through_ns",
    ]
    keys.extend(prefix + f for prefix in ("current_", "state_") for f in FIELDS)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        need(
            sorted(archive.namelist()) == sorted(k + ".npy" for k in headers),
            "ACTIVE_STATE_KEYS",
        )
        data = {k: prefix(archive, k, headers[k], p["train_rows"]) for k in keys}
    t = data["issue_ns"]
    need(
        (np.diff(t) > 0).all()
        and t[-1] < decade.END
        and np.array_equal(data["source_rows"], np.arange(len(t)) + decade.PRIOR),
        "ACTIVE_STATE_TRAIN",
    )
    return data


def align(d, raw):
    issue = raw["issue"]
    pos = raw["rows"] - decade.PRIOR
    end = issue + prev.HOUR
    close = d["issue_ns"]
    at = np.searchsorted(close, end)
    need(
        end[-1] < decade.END
        and (pos >= 0).all()
        and np.array_equal(close[pos], issue)
        and (at < len(close)).all(),
        "ACTIVE_STATE_CLOCK",
    )
    observed = close[at] == end
    for k in FIELDS:
        need(
            np.array_equal(
                d["state_" + k][pos], observed[:, None] & d["current_" + k][at]
            ),
            "ACTIVE_STATE_JOIN_" + k,
        )
    event = d["first_event_time_ns"][pos]
    risk = d["risk_known_through_ns"][pos]
    present = d["first_event_observed"][pos]
    now = d["current_direction_known"][pos]
    need(
        np.array_equal(present, event >= 0)
        and np.array_equal(risk >= 0, now)
        and (~present | ((issue[:, None] < event) & (event <= risk))).all(),
        "ACTIVE_STATE_RISK",
    )
    turned = present & (event <= end[:, None])
    return dict(
        issue=issue,
        side=raw["side"],
        gap=raw["recent"],
        barrier=raw["state"],
        turn=turned,
        continuous=now & (risk >= end[:, None]),
        turn_known=turned | (now & (risk >= end[:, None])),
        **{k: d[k][pos] for k in d if k.startswith(("current_", "state_"))},
    )


def hits(call, y, mask):
    return dict(
        n=int(mask.sum()),
        up=int(y[mask].sum()),
        up_calls=int((call[mask] > 0).sum()),
        right_up=int((mask & y & (call > 0)).sum()),
        right_down=int((mask & ~y & (call < 0)).sum()),
    )


def panel(d, j, take, weeks, sampling=None):
    curr = d["current_direction_known"][:, j]
    prev_up = d["current_up"][:, j]
    call, truth = d["gap"], d["state_up"][:, j]
    active = d["state_activity"][:, j]
    known = (d["side"] > 0) & take
    valid = known & d["state_activity_known"][:, j]
    use = valid & active & d["state_direction_known"][:, j]
    same = use & curr
    turn = d["turn"][:, j]
    common = known & d["turn_known"][:, j] & np.isin(d["barrier"], [0, 1, 2, 3, 5, 6])
    both = np.isin(d["barrier"], [5, 6])
    report = hits(call, truth, use)
    flat = int((valid & ~active).sum())
    report.update(
        known=int(known.sum()),
        flat=flat,
        unknown_activity=int((known & ~valid).sum()),
        unknown_direction=int(
            (valid & active & ~d["state_direction_known"][:, j]).sum()
        ),
        raw_agrees=int(((truth == (d["side"] == 1)) & use).sum()),
        up_bias=(report["up_calls"] - report["up"]) / report["n"]
        if report["n"]
        else None,
        supported=blocks.counts(call[use], truth[use], weeks[use])["supported"],
    )
    need(
        report["n"] + flat + report["unknown_activity"] + report["unknown_direction"]
        == report["known"],
        "ACTIVE_STATE_PARTS",
    )
    if sampling is not None:
        slots, wt = sampling
        idx = slots[use]
        n = wt @ np.bincount(idx, minlength=wt.shape[1])
        err = (call[use] > 0).astype(float) - truth[use]
        b = wt @ np.bincount(idx, weights=err, minlength=wt.shape[1])
        report.update(
            paired=hits(call, truth, same),
            persistence=hits(np.where(prev_up, 1, -1), truth, same),
            turn_known=int((known & d["turn_known"][:, j]).sum()),
            turns=int((turn & known).sum()),
            turned_back=int(
                (turn & same & d["continuous"][:, j] & (prev_up == truth)).sum()
            ),
            common=int(common.sum()),
            both_barriers=int((common & both).sum()),
            dynamic=int((common & turn).sum()),
            intersection=int((common & both & turn).sum()),
            interval=blocks.summary(
                report["up_bias"],
                np.divide(b, n, out=np.full(len(n), np.nan), where=n > 0),
                test=False,
            )
            if report["supported"]
            else None,
        )
    return report


def decision(pages):
    missing, stops = [], []
    for tf in native.TIMEFRAMES:
        z = pages["2024"][tf]["all"]
        if not z["supported"] or not z["interval"]:
            missing.append(tf)
        elif z["interval"]["lo"] <= 0:
            stops.append(tf)
    return dict(
        status="NOT_ESTABLISHED"
        if stops
        else "UNRESOLVED"
        if missing
        else "UP_EXCESS_PERSISTS",
        missing=missing,
        stops=stops,
    )


def measure(p, guard):
    data = states(p, guard)
    rows, masks, pages, months = {}, {}, {}, {}
    for key in pool.WINDOWS:
        if key != "pooled":
            entry = p["folds"][key]
            old = read(entry["plan"])
            raw = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
            need(
                decade.year_axis(key, raw["rows"], raw["issue"]) == entry["axis"]
                and pool.scored.tables(raw, int(key)) == read(entry["result"])["table"],
                "ACTIVE_STATE_FOLD",
            )
            take = masks[key] = dict(blocks.masks(raw, old["cuts"], old["limits"]))
            d = rows[key] = align(data, raw)
            axes = [d["issue"]]
        else:
            d = {k: np.concatenate([z[k] for z in rows.values()]) for k in rows["2022"]}
            take = {
                k: np.concatenate([z[k] for z in masks.values()]) for k in masks["2022"]
            }
            axes = [z["issue"] for z in rows.values()]
        weeks, slots, weights = pool.stratified(axes)
        pages[key] = {
            tf: {
                k: panel(d, j, v, weeks, (slots, weights) if k == "all" else None)
                for k, v in take.items()
            }
            for j, tf in enumerate(native.TIMEFRAMES)
        }
        if key != "pooled":
            for m, sl in w._issue_months(d["issue"], int(key)).items():
                selected = np.zeros(len(weeks), bool)
                selected[sl] = True
                months[m] = {
                    tf: panel(d, j, selected, weeks)
                    for j, tf in enumerate(native.TIMEFRAMES)
                }
    need(
        len(months) == 36
        and len(take) == 50
        and all(v["all"]["known"] == 203026 for v in pages["pooled"].values())
        and h.current_live_boot() == p["expected_boot"]
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"])
        == {v["path"] for v in p["inputs"].values()},
        "ACTIVE_STATE_COMPLETE",
    )
    return dict(
        pages=pages,
        months=months,
        decision=decision(pages),
        order_rejected=True,
        model_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "ACTIVE_STATE_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "ACTIVE_STATE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
