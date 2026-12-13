"""Frozen, no-fit evidence of information across all five native timeframes."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics
from gx1.audit.native_m5_price_path_research_v1 import ref
from gx1.contracts import market_state_native_m5_targets_v1 as targets

from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as baseline
from gx1.audit import native_m5_h1_dynamic_linear_data_v1 as data
from gx1.audit import native_m5_h1_linear_host_v1 as archives
from gx1.audit import native_m5_price_fact_order_host_v1 as host

NAME = "M5_FIVE_TF_DIRECTION_LINKS_20261213_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PARENT_TERMINAL = {"path": str(host.EVIDENCE / "M5_H1_M5_LATER_DEV_20261213_001/TERMINAL.json"),
                   "sha256": "dda340ae32f87b354c75d54732d33119f6d39b85ef9877adaa29f73396fe4844"}
PARENT_RESULT = {"path": str(host.EVIDENCE / "M5_H1_M5_LATER_DEV_20261213_001/RESULT.json"),
                 "sha256": "30131bf1f87124ec7b9fa67ee7e19fd34487cf4fff1757a85e0e1060a081924e"}
MODULE = "gx1/audit/native_m5_five_tf_direction_links_v1.py"


def require(ok, issue):
    if not ok:
        raise ValueError("FIVE_TF_DIRECTION_LINKS_" + issue)


def scope():
    from gx1.contracts import market_state_native_m5_targets_v1 as target
    t = host.read(PARENT_TERMINAL)
    r = host.read(PARENT_RESULT)
    require(t["result"] == PARENT_RESULT and t["status"] == "COMPLETE" and t["test_data_used"] is False
            and r["scores"]["decision"]["all_predeclared_later_gates_passed"], "EXACT_PREVIOUS_TERMINAL")
    s = (MODULE, "gx1/audit/native_m5_h1_dynamic_linear_data_v1.py", "gx1/audit/native_m5_h1_dynamic_linear_campaign_v1.py",
         "gx1/contracts/market_state_native_m5_targets_v1.py", "gx1/audit/native_m5_price_path_research_v1.py",
         "gx1/audit/native_m5_h1_linear_host_v1.py", "gx1/audit/native_m5_price_fact_order_host_v1.py",
         "gx1/contracts/gx1_capped_execution_v1.py", "gx1/contracts/immutable_event_authority_v1.py", "scripts/gx1_capped_run.sh",
         "GX1_RULES.md")
    return {
        "schema_version": KEY, "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / k) for k in s],
        "parent_terminal": PARENT_TERMINAL, "parent_result": PARENT_RESULT,
        "inputs": data.input_refs(), "target_queries_minutes": dict(zip(target.TIMEFRAMES, target.DYNAMIC_TRANSITION_HORIZONS)),
        "years": list(baseline.YEARS), "common_outcome_maturity_minutes": max(target.DYNAMIC_TRANSITION_HORIZONS),
        "analysis": "All 20 directed links. For each target's issue-time known active side, compare future known active UP rates between context's current known active UP and DOWN. Report support, QUIET, UNKNOWN and paired UTC weeks. Diagnostic only.",
        "fit_authorized": False, "TEST_authorized": False,
        "class": "audit", "memory": "4G", "swap": "512M", "deadline_seconds": 180,
    }


def archive_paths(label):
    prefix = ROOT.with_name(NAME + "_" + label)
    return tuple(prefix.with_suffix(x) for x in (".tar.gz", ".manifest.json", ".receipt.json"))


def archive_phase(label, binding, refs):
    plan = host.read(binding, PLAN)
    members = {host.typed(ref): ref for ref in refs}
    require(len(members) == len(refs) and members.get(PLAN) == binding
            and all((p.is_relative_to(host.REPO) or p.is_relative_to(host.EVIDENCE)) and p.suffix
                    in {".py", ".json", ".md", ".sh", ".log"} for p in members), "ARCHIVE_MEMBERS")
    if label == "SOURCE":
        expected = [*plan["sources"], PARENT_TERMINAL, PARENT_RESULT]
    else:
        t = host.read(members[ROOT / "TERMINAL.json"])
        require(t["plan"] == binding and t["test_data_used"] is False, "ARCHIVE_TERMINAL")
        expected = [t["claim"]]
        if t["status"] == "COMPLETE":
            expected.append(t["result"])
    require(all(members.get(Path(r["path"])) == r for r in expected), "ARCHIVE_REQUIRED")
    return archives.write_local_archive(NAME, KEY, label, binding, members, archive_paths(label))


def archive_ok(label, binding, reference):
    target, manifest, receipt = archive_paths(label)
    r = host.read(reference, receipt)
    m = host.read(r["manifest"], manifest)
    require(r["archive"] == host.file_ref(target) and r["plan"] == m["plan"] == binding
            and r["name"] == m["name"] == NAME and r["label"] == m["label"] == label
            and r["members_verified"] == len(m["members"]) and r["storage_scope"] == "local_3090"
            and r["fsync_file_and_parent"] is r["independent_member_readback"] is True, "ARCHIVE_RECEIPT")


def _data_require(condition, reason):
    if not condition:
        raise ValueError("FIVE_TF_DIRECTION_DATA_" + reason)


def _read_columns(path, cert, query):
    headers = cert["array_headers"]
    timeframe = np.arange(len(query))
    columns = {}
    keys = ("issue_ns", "source_rows", "endpoint_source_rows", *data.CURRENT, *data.FUTURE)
    with np.load(path, allow_pickle=False) as archive:
        _data_require(set(archive.files) == set(headers) == set(targets.DIRECTION_PATH_ARRAY_DTYPES), "MEMBER_INVENTORY")
        for key in keys:
            value = archive[key]
            header = headers[key]
            _data_require(value.dtype.str == header["dtype"] == targets.DIRECTION_PATH_ARRAY_DTYPES[key]
                     and list(value.shape) == header["shape"] == list(targets._direction_path_shape(key, cert["rows"]))
                     and data._digest(value) == header["sha256"], "HEADER_AND_SHA:" + key)
            if key in data.FUTURE:
                selected = value[:, timeframe, query]
            elif key == "endpoint_source_rows":
                selected = value[:, query]
            else:
                selected = value
            columns[key] = selected.copy()
            del selected, value
    return columns


def _validate_axes(columns, cert, horizons):
    issue, rows, endpoints = (columns[key] for key in ("issue_ns", "source_rows", "endpoint_source_rows"))
    _data_require(len(issue) == len(rows) == cert["rows"] == data.ROWS
             and np.all(issue % targets.TICK_NS == 0) and np.all(np.diff(issue) > 0)
             and np.all(np.diff(rows) == 1) and rows[0] >= 0
             and data.FIT_START_NS <= issue[0] < issue[-1] < data.FIT_END_NS
             and data._digest(issue) == cert["issue_ns_sha256"]
             and data._digest(rows) == cert["source_rows_sha256"], "EXACT_COMPLETE_TRAIN_CLOCK")
    for tf, minutes in enumerate(horizons):
        expected = issue + minutes * 60 * 1_000_000_000
        index = np.searchsorted(issue, expected)
        safe = np.minimum(index, len(issue) - 1)
        observed = (expected < data.FIT_END_NS) & (index < len(issue)) & (issue[safe] == expected)
        # An interior gap is not imputed. An exact observed endpoint remains
        # valid under its own FSM activity and direction observability masks.
        _data_require(np.array_equal(endpoints[:, tf], np.where(observed, rows[safe], -1))
                 and not np.any((columns["state_activity_known"][:, tf]
                                 | columns["state_direction_known"][:, tf]) & ~observed),
                 "EXACT_OBSERVED_MATURE_ENDPOINT:" + data.TIMEFRAMES[tf])
    for prefix in ("state", "current"):
        active, known_active, up, known_side = (
            columns[prefix + suffix] for suffix in ("_activity", "_activity_known", "_up", "_direction_known"))
        _data_require(active.shape == known_active.shape == up.shape == known_side.shape == (len(issue), len(horizons))
                 and all(x.dtype == np.bool_ for x in (active, known_active, up, known_side))
                 and not np.any(active & ~known_active) and not np.any(up & ~known_side),
                 "INDEPENDENT_ACTIVITY_AND_DIRECTION_MASKS:" + prefix)


def load_five_tf_data(refs, cert):
    """Read only the pinned canonical TRAIN NPZ, one hash-verified member at a time."""
    pinned = data.input_refs()
    for key in ("direction_path_target_arrays", "direction_path_target_certificate"):
        _data_require(refs[key] == pinned[key], "PINNED:" + key)
    blob = refs["direction_path_target_arrays"]
    spec = cert["target_contract"]
    _data_require(cert["target_arrays"] == blob and cert["rows"] == data.ROWS
             and cert["lower_ns"] == data.FIT_START_NS and cert["fit_cutoff_ns"] == data.FIT_END_NS
             and cert["TEST_rows"] == 0 and cert["M1_used"] is False
             and cert["future_target_metadata_as_forward_input"] is False
             and spec == targets.direction_path_target_contract()
             and tuple(spec["timeframes"]) == data.TIMEFRAMES, "CERTIFIED_TRAIN_ONLY_TARGET")
    query = spec["native_state_query_indices"]
    horizons = tuple(spec["state_horizon_minutes"][i] for i in query)
    _data_require(horizons == targets.DYNAMIC_TRANSITION_HORIZONS == (5, 15, 60, 240, 1440),
             "CANONICAL_OWN_TF_QUERIES")
    path = Path(blob["path"])
    _data_require(ref(path) == blob, "PAYLOAD_SHA_AT_OPEN")
    columns = _read_columns(path, cert, query)
    _validate_axes(columns, cert, horizons)
    _data_require(ref(path) == blob, "PAYLOAD_SHA_AT_CLOSE")
    return columns


TIMEFRAMES = targets.TIMEFRAMES
LEADS = {tf: int(targets.MULTI_TF_SHIFT[tf].value // baseline.MINUTE_NS) for tf in TIMEFRAMES}
PURGE_NS = max(LEADS.values()) * baseline.MINUTE_NS


def _require(ok, field):
    if not ok:
        raise ValueError("FIVE_TF_DIRECTION_LINKS_" + field)


def _axis(year):
    return tuple(int(np.datetime64(f"{y}-01-01", "ns").astype(np.int64)) for y in (year, year + 1))


def _support(active, activity_known, side, up):
    return {
        "rows": len(active), "QUIET": int(np.count_nonzero(activity_known & ~active)),
        "activity_UNKNOWN": int(np.count_nonzero(~activity_known)),
        "active_side_UNKNOWN": int(np.count_nonzero(active & ~side)),
        "UP": int(np.count_nonzero(side & up)), "DOWN": int(np.count_nonzero(side & ~up)),
    }


def _stratum(num, den):
    nd, nu = map(int, den.sum(axis=0))
    kd, ku = map(int, num.sum(axis=0))
    has_both = (den[:, 0] > 0) & (den[:, 1] > 0)
    paired_den, paired_num = den[has_both], num[has_both]
    ordering = paired_num[:, 1] * paired_den[:, 0] - paired_num[:, 0] * paired_den[:, 1]
    rate_down, rate_up = (kd / nd if nd else None), (ku / nu if nu else None)
    paired = int(has_both.sum())
    pair_count = int(np.sum(paired_den[:, 0] * paired_den[:, 1], dtype=np.int64))
    if rate_down is None or rate_up is None:
        contrast, sign = None, None
    else:
        contrast = 100 * (rate_up - rate_down)
        sign = (ku * nd > kd * nu) - (ku * nd < kd * nu)
    return {
        "context_DOWN": {"known": nd, "future_UP": kd, "probability_UP": rate_down},
        "context_UP": {"known": nu, "future_UP": ku, "probability_UP": rate_up},
        "context_UP_minus_DOWN_pp": contrast, "sign": sign,
        "weeks": {"observed": len(den), "paired": paired, "unpaired": len(den) - paired,
                  "UP_context_higher": int((ordering > 0).sum()), "DOWN_context_higher": int((ordering < 0).sum()),
                  "equal": int((ordering == 0).sum()), "within_week_context_pairs": pair_count,
                  "pair_weighted_UP_minus_DOWN_pp": 100 * int(ordering.sum()) / pair_count if pair_count else None},
    }


def _pair(week_ids, n_weeks, future_side, future_up, target_cur_side, target_cur_up,
          context_cur_side, context_cur_up):
    valid = future_side & target_cur_side & context_cur_side
    codes = 4 * week_ids[valid] + 2 * target_cur_up[valid] + context_cur_up[valid]
    den = np.bincount(codes, minlength=4 * n_weeks).reshape(n_weeks, 2, 2)
    num = np.bincount(codes[future_up[valid]], minlength=4 * n_weeks).reshape(n_weeks, 2, 2)
    _require(den.sum() == valid.sum() and np.all(num <= den), "EXACT_PAIR_POPULATION")
    return {
        "matched_capacity": {"eligible_on_target_alone": int((future_side & target_cur_side).sum()),
                             "context_known_active": int(valid.sum())},
        "current_target_DOWN": _stratum(num[:, 0], den[:, 0]),
        "current_target_UP": _stratum(num[:, 1], den[:, 1]),
    }


def _stable(values):
    signs = [v["sign"] for v in values]
    stable_sign = signs[0] if signs[0] in (-1, 1) and all(x == signs[0] for x in signs) else None
    paired_min = min(v["weeks"]["paired"] for v in values)
    weekly_key = "UP_context_higher" if stable_sign == 1 else "DOWN_context_higher"
    return {
        "same_nonzero_sign_all_years": stable_sign,
        "minimum_absolute_contrast_pp": min(abs(v["context_UP_minus_DOWN_pp"]) for v in values)
                                       if stable_sign is not None else None,
        "minimum_paired_weeks": paired_min,
        "paired_week_majority_agrees_in_each_year": stable_sign is not None and all(
            v["weeks"][weekly_key] > v["weeks"]["paired"] // 2 for v in values
        ),
    }


def measure_five_tf(a):
    """Compare all ordered links on one common mature population per year."""
    issue = a["issue_ns"]
    _require(TIMEFRAMES == ("M5", "M15", "H1", "H4", "D1")
             and tuple(LEADS.values()) == (5, 15, 60, 240, 1440), "CANONICAL_TF_AXIS")
    _require(issue.ndim == 1 and issue.dtype == np.int64 and len(issue) > 0
             and issue[0] >= _axis(2021)[0] and issue[-1] < _axis(baseline.YEARS[-1])[1]
             and (issue[1:] > issue[:-1]).all(), "CHRONOLOGICAL_PRE_TEST_ISSUES")
    for key in metrics._LABELS:
        _require(a[key].shape == (len(issue), len(TIMEFRAMES)) and a[key].dtype == np.bool_, "STATE_LAYOUT:" + key)
    for prefix in ("state", "current"):
        _require(not np.any(a[prefix + "_activity"] & ~a[prefix + "_activity_known"])
                 and not np.any(a[prefix + "_up"] & ~a[prefix + "_direction_known"]), "STATE_MASKS:" + prefix)
    pairs = {(target, context): {} for target in TIMEFRAMES for context in TIMEFRAMES if target != context}
    yearly = {}
    for year in baseline.YEARS:
        start, end = _axis(year)
        selected = (issue >= start) & (issue < end - PURGE_NS)
        _require(selected.any(), "NONEMPTY_MATURE_YEAR")
        week = (issue[selected] - 4 * baseline.DAY_NS) // (7 * baseline.DAY_NS)
        unique_weeks, week_ids = np.unique(week, return_inverse=True)
        future_known = a["state_activity_known"][selected]
        future_active = future_known & a["state_activity"][selected]
        future_side, future_up = future_active & a["state_direction_known"][selected], a["state_up"][selected]
        cur_known = a["current_activity_known"][selected]
        cur_active = cur_known & a["current_activity"][selected]
        cur_side, cur_up = cur_active & a["current_direction_known"][selected], a["current_up"][selected]
        yearly[str(year)] = {
            "score_start_ns": start, "score_issue_end_exclusive_ns": end - PURGE_NS,
            "observation_end_exclusive_ns": end, "score_rows": int(selected.sum()), "calendar_week_ids": unique_weeks.tolist(),
            "timeframe_support": {
                tf: {"future": _support(future_active[:, i], future_known[:, i], future_side[:, i], future_up[:, i]),
                     "current": _support(cur_active[:, i], cur_known[:, i], cur_side[:, i], cur_up[:, i])}
                for i, tf in enumerate(TIMEFRAMES)
            },
        }
        for target, context in pairs:
            t, c = TIMEFRAMES.index(target), TIMEFRAMES.index(context)
            pairs[target, context][str(year)] = _pair(week_ids, len(unique_weeks), future_side[:, t], future_up[:, t],
                                                        cur_side[:, t], cur_up[:, t], cur_side[:, c], cur_up[:, c])
    links = []
    for (target, context), years in pairs.items():
        strata = {key: _stable([x[key] for x in years.values()]) for key in ("current_target_DOWN", "current_target_UP")}
        down, up = (v["same_nonzero_sign_all_years"] for v in strata.values())
        links.append({"target_timeframe": target, "context_timeframe": context, "target_lead_minutes": LEADS[target],
                      "by_year": years, "by_target_current_side": strata,
                      "same_nonzero_sign_all_years_both_target_sides": down if down is not None and down == up else None})
    return {"schema_version": "gx1_five_tf_direction_links_v1", "timeframes": list(TIMEFRAMES),
            "target_leads_minutes": LEADS, "common_maturity_purge_minutes": max(LEADS.values()),
            "years": yearly, "links": links, "fit_calls": 0, "test_data_used": False,
            "estimand": "Descriptive P(future target UP | known future target active side, known current target and context active sides). No feature selection, causal effect or model performance."}


def run(binding, preflight, cap):
    require(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_ENV")
    plan = host.read(binding, PLAN)
    host.head_clear(plan["source_commit"])
    require(plan == scope() and not ROOT.exists() and not ROOT.is_symlink(), "EXACT_FRESH_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    p = host.read(policy_ref, host.POLICY)
    g, w = p[KEY], p["current_work"]
    n = w["direction_low_adverse_work"]
    require(all(p[k] is False for k in baseline.FLAGS) and n["TEST_authorized"] is False
            and w["latest_terminal"] == PARENT_TERMINAL and g["plan"] == binding
            and g["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
            and g["remaining_invocations"] == int(not preflight)
            and g["execution_authorized"] is not preflight and g["TEST_authorized"] is g["fit_authorized"] is False,
            "EXACT_CLOSED_FIT_POLICY")
    archive_ok("SOURCE", binding, g["SOURCE_backup"])
    cert, _ = data.validate_input_metadata(plan["inputs"])
    if preflight:
        require(w["prepared_plan"] == n["prepared_plan"] == binding and w["active_plan"] is n["active_plan"] is None,
                "CLOSED_PREFLIGHT")
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT", "plan": binding, "execution": cap}
    pre = host.read(g["preflight"])
    require(pre["status"] == "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT" and pre["plan"] == binding
            and w["active_plan"] == n["active_plan"] == binding and w["active_stage"] == n["active_stage"] == KEY,
            "LIVE_PREFLIGHT")
    ROOT.mkdir()
    claim = host.publish(ROOT / "CLAIM.json", {"plan": binding, "policy": policy_ref,
                                              "execution": cap, "observed_utc": host.stamp()})
    began = time.monotonic()
    terminal = {"plan": binding, "claim": claim, "test_data_used": False}

    def timeout(_sig, _frame):
        raise TimeoutError("FIVE_TF_DIRECTION_LINKS_DEADLINE")

    handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(plan["deadline_seconds"])
    try:
        target_ref = plan["inputs"]["direction_path_target_arrays"]
        opens = baseline._payload_guard({"target": target_ref})
        arrays = load_five_tf_data(plan["inputs"], cert)
        review = measure_five_tf(arrays)
        host.head_clear(plan["source_commit"])
        require(plan == scope() and host.file_ref(host.POLICY) == policy_ref and host.file_ref(PLAN) == binding
                and opens.get(target_ref["path"], 0) > 0 and host.file_ref(Path(target_ref["path"])) == target_ref,
                "BOOKENDS")
        result = host.publish(ROOT / "RESULT.json", {
            "plan": binding, "claim": claim, "review": review, "payload_opens": opens,
            "seconds": time.monotonic() - began, "fit_calls": 0, "model_forwards": 0,
            "test_data_used": False, "source_unchanged": True,
        })
        terminal.update(status="COMPLETE", result=result, exit_code=0, source_unchanged=True)
    except BaseException as error:
        terminal.update(status="FAILED_CONSUMED", exit_code=1, error_type=type(error).__name__,
                        error=str(error), source_unchanged=None)
        host.publish(ROOT / "TERMINAL.json", terminal)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(ROOT / "TERMINAL.json", terminal)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--refs-sha256")
    args = parser.parse_args()
    binding = {"path": str(PLAN), "sha256": args.sha256}
    cap = host.capped()
    if args.phase in ("SOURCE", "FINAL"):
        path = ROOT.with_name(NAME + "_" + args.phase + "_ARCHIVE_REFS.json")
        refs = host.read({"path": str(path), "sha256": args.refs_sha256}, path)
        require(refs["plan"] == binding and refs["label"] == args.phase, "ARCHIVE_CONFIG")
        value = archive_phase(args.phase, binding, refs["refs"])
    else:
        value = run(binding, args.phase == "preflight", cap)
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
