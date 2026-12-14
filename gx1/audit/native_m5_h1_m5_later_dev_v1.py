"""Frozen confirmation of the H1/M5 count reference on later, reused DEV."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
from scipy.special import logit

from gx1.audit import native_m5_h1_dynamic_linear_data_v1 as h1_data
from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics
from gx1.audit import native_m5_price_path_research_v1 as raw_owner
from gx1.contracts import market_state_native_m5_targets_v1 as target
from gx1.audit import native_m5_h1_m5_context_v1 as candidate
from gx1.audit import native_m5_h1_dynamic_linear_campaign_v1 as earlier
from gx1.audit import native_m5_h1_linear_host_v1 as archive
from gx1.audit import native_m5_price_fact_order_host_v1 as host

NAME = "M5_H1_M5_LATER_DEV_20261213_001"
KEY = NAME.lower()
ROOT = host.EVIDENCE / NAME
PLAN = ROOT.with_name(NAME + "_PLAN.json")
PARENT_TERMINAL = {"path": str(candidate.ROOT / "TERMINAL.json"),
                   "sha256": "5b95c0a69de7e6b0df76132e2a3e6635e39a4973c04ec65e759e3e1850da3eba"}
PARENT_RESULT = {"path": str(candidate.ROOT / "RESULT.json"),
                 "sha256": "17d416db6480a827d1a9ea210a37cb9e84227f81cc338cc1fe069a282ccdcae0"}
MODULE = "gx1/audit/native_m5_h1_m5_later_dev_v1.py"
FIVE_NAME = "M5_FIVE_TF_LATER_DEV_20261213_001"
FIVE_ROOT = host.EVIDENCE / FIVE_NAME
FIVE_PLAN = FIVE_ROOT.with_name(FIVE_NAME + "_PLAN.json")
FEATURE_NAME = "M5_FIVE_TF_FEATURE_LATER_DEV_20261213_001"
FEATURE_ROOT = host.EVIDENCE / FEATURE_NAME
FEATURE_PLAN = FEATURE_ROOT.with_name(FEATURE_NAME + "_PLAN.json")
WARM_ROOT = host.EVIDENCE / "M5_FIVE_TF_FEATURE_WARM_20261213_001"
WARM_TERMINAL = {"path": str(WARM_ROOT / "TERMINAL.json"),
                 "sha256": "08444a67a01cef98d32ed8ce52db85f1b3f69e33ae05d9bb6692816459690a4d"}
WARM_RESULT = {"path": str(WARM_ROOT / "RESULT.json"),
               "sha256": "c7d4d75694e93ba2b1d822d3cb8c2d9bfea454c02b58b45db467089807be602c"}
WARM_ARCHIVES = {
    "SOURCE": {"path": str(WARM_ROOT.with_name(WARM_ROOT.name + "_SOURCE.receipt.json")),
               "sha256": "f137858c46f5ef7129cd1d05ebc235f370c736400b6bdcf4ae36dea1f34b2781"},
    "FINAL": {"path": str(WARM_ROOT.with_name(WARM_ROOT.name + "_FINAL.receipt.json")),
              "sha256": "cdca46eb56c1bace17312d484c0ea689e75a75ea9fb1615e4595d9d0eef66bde"},
}
REVIEW_NAME = "M5_D1_H4_OBSERVABILITY_20261213_001"
REVIEW_ROOT = host.EVIDENCE / REVIEW_NAME
REVIEW_PLAN = REVIEW_ROOT.with_name(REVIEW_NAME + "_PLAN.json")
REVIEW_PARENT_TERMINAL = {"path": str(FIVE_ROOT / "TERMINAL.json"),
                          "sha256": "fa09e886d647c110ce4f6f85cc6efecb84c9a9bdbd837d5b51a62624c4476cf7"}
REVIEW_PARENT_RESULT = {"path": str(FIVE_ROOT / "RESULT.json"),
                        "sha256": "637be5752ba42afdf8269a3b09fd65ce1a20999a5e73349a7e29347b6f8284bc"}
FIVE_TERMINAL = {"path": str(host.EVIDENCE / "M5_FIVE_TF_NEWTON_20261213_001/TERMINAL.json"),
                 "sha256": "e51fe046c406e3bc48cd02203aeee9ad215c66e44c39fa4f487ca1bb9c616224"}
FIVE_RESULT = {"path": str(host.EVIDENCE / "M5_FIVE_TF_NEWTON_20261213_001/RESULT.json"),
               "sha256": "35d979555b1563d3d51494544d4096224caaa57f1d6449a2d564ee7f1a8953a5"}


def need(ok, issue):
    if not ok:
        raise ValueError("H1_M5_LATER_DEV_" + issue)


def campaign(*, five=False, review=False, feature=False):
    _study_route(five, review, feature)
    if feature:
        return _feature_campaign()
    if review:
        return _observability_campaign()
    if five:
        return _five_campaign()
    terminal = host.read(PARENT_TERMINAL)
    r = host.read(PARENT_RESULT)
    p = host.read(terminal["plan"])
    need(terminal["result"] == PARENT_RESULT and terminal["status"] == "COMPLETE"
         and terminal["test_data_used"] is r["test_data_used"] is False
         and r["scores"]["all_development_gains_qualified"] is True, "QUALIFIED_FROZEN_PARENT")
    paths = tuple(dict.fromkeys((MODULE, *candidate.SOURCES, *LATER_SOURCE_OWNERS)))
    return {
        "schema_version": KEY, "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / path) for path in paths],
        "prior_result": p["parent_result"], "prior_terminal": p["parent_terminal"],
        "context_result": PARENT_RESULT, "context_terminal": PARENT_TERMINAL,
        "inputs": later_inputs(), "score_start_utc": "2026-01-01", "score_end_exclusive_utc": "2026-06-01",
        "probability_source": "Chronologically latest registered 2025 fold. Last fit from mature 2021–24 rows. No refit.",
        "purge": "H1+60 endpoint strictly before each score month's end",
        "decision": "Pooled strict side AUC, UP and DOWN AP, side and joint NLL/Brier gain over both references; side NLL and Brier gains versus persistence in majority of the fixed months.",
        "prior_project_use": "Jan–Jun 2026 was used for prior BEST and early-stop selection on a different label. Later DEV only.",
        "fit_authorized": False, "TEST_authorized": False,
        "class": "audit", "memory": "4G", "swap": "512M", "deadline_seconds": 600,
    }


def _five_campaign():
    from gx1.audit import native_m5_five_tf_probability_v1 as fit
    terminal = host.read(FIVE_TERMINAL)
    r = host.read(FIVE_RESULT)
    p = host.read(terminal["plan"])
    scores = r["scores"]
    need(terminal["status"] == "COMPLETE" and terminal["result"] == FIVE_RESULT
         and terminal["test_data_used"] is r["test_data_used"] is scores["test_data_used"] is False
         and tuple(scores["target_leads_minutes"][tf] for tf in fit.links.TIMEFRAMES) == (5, 15, 60, 240, 1440)
         and set(scores["side_qualified_all_years"]) == set(fit.links.TIMEFRAMES)
         and any(scores["side_qualified_all_years"].values())
         and all(x["fit"]["converged"] and x["fit"]["gradient_inf_norm_sum"] <= 1e-4
                 for fold in scores["folds"].values() for x in fold["targets"].values()), "EXACT_FIVE_TF_PARENT")
    paths = tuple(dict.fromkeys((MODULE, *fit.SOURCES, *LATER_SOURCE_OWNERS)))
    return {
        "schema_version": FIVE_NAME.lower(), "source_commit": host.git("rev-parse", "HEAD"),
        "sources": [host.file_ref(host.REPO / path) for path in paths],
        "prior_result": p["parent_result"], "prior_terminal": p["parent_terminal"],
        "context_result": FIVE_RESULT, "context_terminal": FIVE_TERMINAL,
        "inputs": later_inputs(), "score_start_utc": "2026-01-01", "score_end_exclusive_utc": "2026-06-01",
        "probability_source": "All five heads and both frozen references from the registered 2025 fold. Earlier mature 2021–24 fit only. No refit.",
        "purge": "1440 minutes common maturity strictly before each score month's end",
        "decision": "Per TF, both sides AP, AUC and side NLL/Brier pooled gains over both references, with side NLL and Brier gains versus own persistence in majority of the fixed months. Joint diagnostics separately when identifiable.",
        "prior_project_use": "Jan–Jun 2026 was used for prior BEST and early-stop selection on a different label. Later DEV only.",
        "fit_authorized": False, "TEST_authorized": False,
        "class": "audit", "memory": "4G", "swap": "512M", "deadline_seconds": 600,
    }


def _observability_campaign():
    from gx1.audit import native_m5_d1_h4_observability_v1 as diagnostic
    seed = _five_campaign()
    terminal = host.read(REVIEW_PARENT_TERMINAL)
    result = host.read(REVIEW_PARENT_RESULT)
    plan = host.read(terminal["plan"])
    need(terminal["status"] == "COMPLETE" and terminal["result"] == REVIEW_PARENT_RESULT
         and terminal["test_data_used"] is result["test_data_used"] is False
         and result["fit_calls"] == 0 and plan["context_result"] == FIVE_RESULT
         and result["scores"]["passed_later_side_gate_by_timeframe"]["H4"] is True,
         "EXACT_FROZEN_LATER_PARENT")
    additional = [host.file_ref(host.REPO / path) for path in diagnostic.SOURCES]
    sources = list({ref["path"]: ref for ref in (*seed["sources"], *additional)}.values())
    return {
        **seed, "schema_version": REVIEW_NAME.lower(), "sources": sources,
        "prior_result": FIVE_RESULT, "prior_terminal": FIVE_TERMINAL,
        "context_result": REVIEW_PARENT_RESULT, "context_terminal": REVIEW_PARENT_TERMINAL,
        "train_target_inputs": diagnostic.train_target_inputs(),
        "provider_d1_inputs": diagnostic.provider_d1_inputs(),
        "decision": "Reproduce fixed H4 candidate and persistence losses and separate 2025 to later-DEV changes by exact five-state code mix and conditional outcomes. Compare D1 exact +1440 availability to existing provider-qualified next full D1 truth at exact same issue times; preserve different clocks and UNKNOWN.",
        "forecast_selection": False, "diagnosis_only": True,
    }


def _feature_campaign():
    from gx1.audit import native_m5_five_tf_feature_residual_v1 as feature_fit

    seed = _five_campaign()
    terminal, warm = host.read(WARM_TERMINAL), host.read(WARM_RESULT)
    fit_plan = host.read(terminal["plan"], feature_fit.PLAN)
    later_terminal, later = host.read(REVIEW_PARENT_TERMINAL), host.read(REVIEW_PARENT_RESULT)
    state_plan = host.read(later_terminal["plan"], FIVE_PLAN)
    fold = warm["scores"]["folds"][feature_fit.state_fit.estimator.FROZEN_FOLD]
    need(terminal["status"] == later_terminal["status"] == "COMPLETE"
         and terminal["result"] == WARM_RESULT and terminal["plan"] == warm["plan"]
         and later_terminal["result"] == REVIEW_PARENT_RESULT and later_terminal["plan"] == later["plan"]
         and terminal["test_data_used"] is warm["test_data_used"] is later_terminal["test_data_used"] is later["test_data_used"] is False
         and warm["source_unchanged"] is later["source_unchanged"] is True and later["fit_calls"] == 0
         and fit_plan["frozen_state_result"] == state_plan["context_result"] == FIVE_RESULT
         and fit_plan["frozen_state_terminal"] == state_plan["context_terminal"] == FIVE_TERMINAL
         and state_plan["inputs"] == seed["inputs"]
         and state_plan["score_start_utc"] == seed["score_start_utc"]
         and state_plan["score_end_exclusive_utc"] == seed["score_end_exclusive_utc"]
         and warm["scores"]["decision"]["by_timeframe"]["M5"]["qualified"] is True
         and fold["scores"]["fit_end_exclusive_ns"] == later["scores"]["frozen_fit_end_exclusive_ns"]
         and fold["fit"]["converged"] is fold["fit"]["optimizer_success"] is True,
         "EXACT_QUALIFIED_FEATURE_FIT_AND_MATCHED_STATE_LATER")
    sources = tuple(dict.fromkeys((MODULE, *feature_fit.SOURCES, *LATER_SOURCE_OWNERS)))
    return {
        **seed, "schema_version": FEATURE_NAME.lower(),
        "sources": [host.file_ref(host.REPO / path) for path in sources],
        "context_result": WARM_RESULT, "context_terminal": WARM_TERMINAL,
        "prior_result": FIVE_RESULT, "prior_terminal": FIVE_TERMINAL,
        "state_later_result": REVIEW_PARENT_RESULT, "state_later_terminal": REVIEW_PARENT_TERMINAL,
        "warm_fit_plan": terminal["plan"], "warm_archives": WARM_ARCHIVES,
        "feature_inputs": fit_plan["target_inputs"],
        "frozen_fit_fold": feature_fit.state_fit.estimator.FROZEN_FOLD,
        "frozen_coefficient_sha256": feature_fit.optimizer.coefficient_sha256(
            np.asarray(fold["coefficients"], dtype=np.float64)),
        "frozen_normalization_sha256": hashlib.sha256(host.encoded(fold["fit_normalization"])).hexdigest(),
        "predeclared_axes": later["data_coverage"],
        "probability_source": "One preselected warm 2025 fold from mature 2021–24 prefixes, all five clocks, frozen coefficient matrix and fit-only scaler. Same frozen Newton offset and activity probabilities. No fitting, threshold selection or feature selection.",
        "decision": "All five pooled side gains (NLL, Brier, AUC, UP AP, DOWN AP) must be defined and positive against each of prior, persistence and frozen Newton, with both NLL and Brier strictly better in at least three of five fixed months against each. Ties or missing metrics are non-wins. Report H4 at equal UTC-week, UTC-four-hour and contiguous side-run weight. QUIET and UNKNOWN preserved; D1 remains side only for this target.",
    }


def _study_route(five, review, feature=False):
    need(sum((five, review, feature)) <= 1, "EXACT_STUDY_ROUTE")
    if feature:
        return FEATURE_ROOT, FEATURE_PLAN
    if review:
        return REVIEW_ROOT, REVIEW_PLAN
    if five:
        return FIVE_ROOT, FIVE_PLAN
    return ROOT, PLAN


def archive_paths(label, *, five=False, review=False, feature=False):
    root, _ = _study_route(five, review, feature)
    prefix = root.with_name(root.name + "_" + label)
    return tuple(prefix.with_suffix(suffix) for suffix in (".tar.gz", ".manifest.json", ".receipt.json"))


def packed(label, binding, refs, *, five=False, review=False, feature=False):
    root, plan_path = _study_route(five, review, feature)
    plan = host.read(binding, plan_path)
    members = {host.typed(ref): ref for ref in refs}
    need(len(members) == len(refs) and members.get(plan_path) == binding
         and all((p.is_relative_to(host.EVIDENCE) or p.is_relative_to(host.REPO))
                 and p.suffix in {".json", ".py", ".md", ".sh", ".log"} for p in members), "ARCHIVE_MEMBERS")
    if label == "SOURCE":
        required = [*plan["sources"], plan["context_terminal"], plan["context_result"],
                    plan["prior_terminal"], plan["prior_result"]]
        if feature:
            required.extend((plan["state_later_terminal"], plan["state_later_result"],
                             plan["warm_fit_plan"], *plan["warm_archives"].values()))
    else:
        t = host.read(members[root / "TERMINAL.json"])
        need(t["plan"] == binding and t["test_data_used"] is False, "ARCHIVE_TERMINAL")
        required = [t["claim"]]
        if t["status"] == "COMPLETE":
            required.append(t["result"])
    need(all(members.get(Path(ref["path"])) == ref for ref in required), "ARCHIVE_REQUIRED")
    paths = archive_paths(label, five=five, review=review, feature=feature)
    return archive.write_local_archive(root.name, root.name.lower(), label, binding, members, paths)


def archive_ok(label, binding, receipt, *, five=False, review=False, feature=False):
    root, _ = _study_route(five, review, feature)
    name = root.name
    bundle, manifest, path = archive_paths(label, five=five, review=review, feature=feature)
    a = host.read(receipt, path)
    m = host.read(a["manifest"], manifest)
    need(a["archive"] == host.file_ref(bundle) and a["name"] == m["name"] == name
         and a["plan"] == m["plan"] == binding and a["label"] == m["label"] == label
         and a["members_verified"] == len(m["members"]) and a["storage_scope"] == "local_3090"
         and a["fsync_file_and_parent"] is a["independent_member_readback"] is True, "ARCHIVE_RECEIPT")


RUNS = Path("/home/andre2/GX1_RUNS")
REPO = Path("/home/andre2/src/GX1_CURRENT")
EVIDENCE = RUNS / "GX1_DIRECTION_LOW_ADVERSE_20261203_001"
RAW = RUNS / "NATIVE_M5_BAR_DIRECTION_TARGETS_20261119_003"
CACHE = RUNS / "NATIVE_M5_TECHNICAL_ONLY_CACHE_20261129_001"
PRIOR_DEV = RUNS / "GX1_NATIVE_TA_ACCURACY_REPORTING_PREPARATION_20261130_001"
LATER_SOURCE_OWNERS = (
    "gx1/audit/native_m5_price_path_research_v1.py",
    "gx1/audit/native_m5_first_hit_opportunity_study_v1.py",
    "gx1/contracts/market_state_native_m5_targets_v1.py",
    "gx1/contracts/xau_tape_provenance_v1.py",
    "gx1/features/htf_features.py",
    "gx1/features/technical_indicators_v1.py",
)
MONTH_EDGES = tuple(int(np.datetime64(f"2026-{month:02d}-01", "ns").astype(np.int64))
                    for month in range(1, 7))
LOWER_NS = MONTH_EDGES[0]
UPPER_NS = MONTH_EDGES[-1]
CANDIDATE_ROWS = 28910
JUNE_ROWS = 6024
EXPECTED_2026_ROWS = CANDIDATE_ROWS + JUNE_ROWS


def _binding(path, sha):
    return {"path": str(path), "sha256": sha}


def later_inputs():
    """Exact previously produced artifacts for one later-DEV target projection."""
    return {
        "native_manifest": _binding(
            Path("/home/andre2/GX1_DATA/data/native_xau/XAU_M5_NATIVE_2009_20260701_PAIR_WEEKCLOSED_20260927/MANIFEST.json"),
            "ca0012e5e30f7808876d666fe4d32e3fb873fddb6fc6178bd47b97eb89194cca"),
        "raw_plan": _binding(REPO / "configs/research/NATIVE_M5_BAR_DIRECTION_TARGETS_20261119_003.json",
                             "6c7d1c93a30b68d609a275bccceb0c4b37d3728831ab4beefc29bb666f91026e"),
        "raw_result": _binding(RAW / "RESULT.json", "d2c300b6f3c8164b84bd4c0a8b4cf743feeb303019fac6d5b2488d66d7255980"),
        "raw_terminal": _binding(RAW / "TERMINAL.json", "ca626a356e90243cd86c91c78b6e815180e5550e9a99db0fb683ad62b5a110a6"),
        "raw_tape": _binding(RAW / "TARGETS.npz", "49be65ca13f79b3a97eb869cb63bf4718ddc166f1178465857a31e93dc236e3b"),
        "feature_snapshot": _binding(CACHE / "FEATURE_INPUTS.json",
                                     "a01de76521d9c831302ff3f2509815fadc8f90448b1f997732307caa7ac1088c"),
        "train_state_certificate": _binding(
            EVIDENCE / "M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001/DYNAMIC_TARGET_CERTIFICATE.json",
            "f57869c13577fc26e5646a8a5655784a7736d73eb553ea3477e52c45fe188c15"),
        "prior_dev_report": _binding(PRIOR_DEV / "EPOCH005_VALIDATION_BEHAVIOR_SUMMARY.json",
                                     "7d034f377206ce65e8659b44d6a3aee5eed65d5b6fc6fc9cb5361639e2e90a5c"),
    }


def validate_later_inputs(refs):
    """Verify source, scope, old DEV exposure, and capacity metadata without opening arrays."""
    need(refs == later_inputs(), "PINNED_REFS")
    docs = {key: raw_owner.read(value) for key, value in refs.items() if key != "raw_tape"}
    plan, result, terminal = (docs[key] for key in ("raw_plan", "raw_result", "raw_terminal"))
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
             and terminal["plan"] == result["plan"] == refs["raw_plan"]
             and terminal["claim"] == result["claim"]
             and terminal["result"] == refs["raw_result"]
             and terminal["target_tape"] == result["target_tape"] == refs["raw_tape"]
             and terminal["source_unchanged"] is result["source_unchanged"] is True
             and terminal["test_data_used"] is result["test_data_used"] is plan["test_data_used"] is False
             and terminal["relaunch_allowed"] is False and terminal["remaining_invocations"] == 0
             and all(result[key] == plan[key] == 0 for key in ("model_forwards", "normalization_fits", "optimizer_steps")),
             "COMPLETED_PRETEST_NATIVE_BAR_FACTS")
    source = result["source_spec"]
    snapshot = docs["feature_snapshot"]["surfaces_metadata"]
    feature = snapshot["source_binding"]
    feature_spec = feature["source_spec"]
    manifest = docs["native_manifest"]
    closure = target.dynamic_transition_contract()["closure_contract"]
    state = docs["train_state_certificate"]
    need(LOWER_NS == h1_data.FIT_END_NS < UPPER_NS == plan["development_val_start_ns"]
             < source["cutoff_ns"] == plan["sealed_test_start_ns"] == h1_data.SOURCE_END_NS
             == feature_spec["cutoff_ns"]
             and source == plan["source_spec"]
             and source["manifest"] == feature_spec["manifest"] == feature["native_m5_manifest"]
             == refs["native_manifest"] == state["source_manifest"]
             and source["parts"] == feature_spec["parts"]
             and manifest["timeframe"] == "M5"
             and manifest["bar_duration_seconds"] == plan["source_resolution_seconds"] == 300
             and manifest["market_closure_contract"] == closure
             and plan["target_contract"] == result["target_contract"] == target.contract()
             and state["target_contract"] == target.dynamic_transition_contract()
             and state["fit_cutoff_ns"] == state["state_source_identity"]["cutoff_ns"] == LOWER_NS
             and state["TEST_rows"] == 0 and state["M1_used"] is False,
             "PRETEST_SCOPE_AND_SAME_CAUSAL_NATIVE_SOURCE")
    report = result["report"]
    axis = snapshot["axes"]
    old_dev = docs["prior_dev_report"]
    need(old_dev["TEST_used"] is False and old_dev["rows"] == EXPECTED_2026_ROWS
             and "Jan-Jun2026" in old_dev["scope"] and old_dev["conditional_side"]["H1"]["known_count"] == 20414
             and report["issue_rows_by_year"]["2026"] == old_dev["rows"]
             and report["fact_period_rows"]["reused_development_VAL_2026_06"] == JUNE_ROWS
             and report["selected_issue_rows"] == report["source_rows"] == feature["rows"] == axis["rows"]
             and axis["issue_start_ns"] == h1_data.FIT_START_NS and axis["issue_end_ns"] == h1_data.SOURCE_END_NS
             and docs["feature_snapshot"]["arrays"]["retained_issue_rows"]["shape"] == [h1_data.ROWS + EXPECTED_2026_ROWS],
             "CERTIFIED_EXPECTED_POPULATION_AND_REUSED_DEV")
    return {"refs": refs, "snapshot_axes": axis, "source_rows": report["source_rows"],
            "first_issue_ns": report["first_issue_ns"], "last_issue_ns": report["last_issue_ns"],
            "train_axis": state["state_source_identity"], "closure": closure,
            "prior_dev_rows": old_dev["rows"], "prior_dev_h1_known": old_dev["conditional_side"]["H1"]["known_count"]}


def _monthly_maturity(issue_ns, lead_ns=h1_data.HORIZON_NS):
    month = np.searchsorted(MONTH_EDGES, issue_ns, side="right")
    need(np.all((month >= 1) & (month <= 5)), "EXACT_JAN_MAY")
    deadline = issue_ns + lead_ns
    return month.astype(np.int8), deadline < np.asarray(MONTH_EDGES, dtype=np.int64)[month]


def _project(tape, states, issue, source_rows, *, all_timeframes=False):
    """Gather the native own-timeframe forecasts and their causal current states."""
    h1, m5 = target.TIMEFRAMES.index("H1"), target.TIMEFRAMES.index("M5")
    need(target.DYNAMIC_TRANSITION_HORIZONS[h1] == h1_data.HORIZON_MINUTES, "NATIVE_H1_QUERY")
    if all_timeframes:
        need(tuple(target.TIMEFRAMES) == h1_data.TIMEFRAMES
             and target.DYNAMIC_TRANSITION_HORIZONS == (5, 15, 60, 240, 1440), "NATIVE_FIVE_TF_QUERIES")
        horizons_ns = np.asarray(target.DYNAMIC_TRANSITION_HORIZONS, dtype=np.int64) * 60_000_000_000
        future = current = slice(None)
        expected = issue[:, None] + horizons_ns
        maturity_lead = int(horizons_ns.max())
    else:
        future, current = h1, [h1, m5]
        expected = issue + h1_data.HORIZON_NS
        maturity_lead = h1_data.HORIZON_NS
    result = target.gather_dynamic_transition(tape, states, issue, fold_upper_ns=UPPER_NS)
    need(np.array_equal(result["issue_ns"], issue) and np.array_equal(result["source_rows"], source_rows)
             and np.array_equal(result["endpoint_ns"][:, future], expected)
             and result["model_input"] is False, "EXACT_SOURCE_JOIN")
    need(np.all(result["current_atr_available_ns"][:, current] <= issue[:, None])
             and np.all(result["current_anchor_atr_available_ns"][:, current] <= issue[:, None]),
             "CAUSAL_ISSUE_STATES")
    month, mature = _monthly_maturity(issue, maturity_lead)
    observed = result["endpoint_observed"][:, future] & (mature[:, None] if all_timeframes else mature)
    activity_known = result["state_activity_known"][:, future] & observed
    direction_known = result["state_direction_known"][:, future] & observed
    a = {
        "issue_ns": issue,
        "source_rows": source_rows,
        "score_month": month,
        "score_mature": mature,
        "state_activity": result["state_activity"][:, future] & activity_known,
        "state_activity_known": activity_known,
        "state_up": (result["state_direction"][:, future] == 1) & direction_known,
        "state_direction_known": direction_known,
        "current_activity": result["current_activity"][:, current],
        "current_activity_known": result["current_activity_known"][:, current],
        "current_up": (result["current_direction"][:, current] == 1) & result["current_direction_known"][:, current],
        "current_direction_known": result["current_direction_known"][:, current],
    }
    need(not np.any(a["current_activity"] & ~a["current_activity_known"])
             and not np.any((a["state_activity_known"] | a["state_direction_known"]) & ~observed), "INDEPENDENT_MASKS")
    return a, observed


def _load_later_state_tape(refs, metadata):
    """Bind the complete historical prefix once, then stop the FSM before June."""
    from gx1.audit.native_m5_first_hit_opportunity_study_v1 import _dynamic_train_prefix

    if metadata is None:
        metadata = validate_later_inputs(refs)
    need(metadata["refs"] == refs == later_inputs(), "EXACT_PRECHECKED_METADATA")
    raw = raw_owner.load_tape({"inputs": refs})
    cols = metadata["snapshot_axes"]
    need(len(raw.issue_ns) == len(raw.source_row) == cols["rows"] == metadata["source_rows"]
             and raw.cutoff_ns == h1_data.SOURCE_END_NS and dict(raw.source_ref) == refs["native_manifest"]
             and raw.issue_ns[0] == metadata["first_issue_ns"] and raw.issue_ns[-1] == metadata["last_issue_ns"]
             and h1_data._digest(raw.issue_ns) == cols["issue_ns_sha256"]
             and h1_data._digest(raw.source_row) == cols["source_row_sha256"], "EXACT_RAW_AND_INPUT_CLOCK_AXES")
    origin = int(np.searchsorted(raw.issue_ns, LOWER_NS, side="left"))
    train = metadata["train_axis"]
    need(origin == train["rows"]
             and h1_data._digest(raw.issue_ns[:origin]) == train["issue_ns_sha256"]
             and h1_data._digest(raw.source_row[:origin]) == train["source_rows_sha256"], "EXACT_TRAIN_HISTORY_PREFIX")
    tape = _dynamic_train_prefix(raw, UPPER_NS)
    del raw
    need(tape.cutoff_ns == UPPER_NS and len(tape.issue_ns) - origin == CANDIDATE_ROWS
             and np.all(tape.issue_ns < UPPER_NS)
             and all(np.all(b.available_ns < UPPER_NS) for b in tape.bars_by_timeframe.values()), "NO_JUNE_STATE_BUILD")
    states = target.build_dynamic_transition_tape(tape, source_closure_contract=metadata["closure"],
                                                   max_rows=len(tape.issue_ns))
    return tape, states, origin, metadata


def _later_coverage(refs, metadata, tape, origin, a, observed, all_timeframes):
    issue, source_rows = a["issue_ns"], a["source_rows"]
    cohorts = {}
    for month in range(1, 6):
        candidates = a["score_month"] == month
        mature = candidates & a["score_mature"]
        cohorts[f"2026-{month:02d}"] = {
            "start_ns": MONTH_EDGES[month - 1],
            "end_exclusive_ns": MONTH_EDGES[month],
            "candidate_rows": int(candidates.sum()),
            "mature_score_rows": int(mature.sum()),
            "immature_excluded_rows": int(np.count_nonzero(candidates & ~mature)),
        }
        counts = cohorts[f"2026-{month:02d}"]
        if all_timeframes:
            counts["exact_endpoint_observed_by_timeframe"] = {
                tf: int(np.count_nonzero(candidates & observed[:, tf_index]))
                for tf_index, tf in enumerate(target.TIMEFRAMES)
            }
        else:
            counts["exact_h1_endpoint_observed"] = int(np.count_nonzero(candidates & observed))
    evidence = {
        "candidate_rows": len(issue),
        "source_before_state_cap_rows": metadata["source_rows"],
        "source_state_rows": len(tape.issue_ns),
        "exact_prior_native_TRAIN_history_rows": origin,
        "first_issue_ns": int(issue[0]),
        "last_issue_ns": int(issue[-1]),
        "issue_ns_sha256": h1_data._digest(issue),
        "source_rows_sha256": h1_data._digest(source_rows),
        "score_mature_sha256": h1_data._digest(a["score_mature"]),
        "state_observation_cutoff_exclusive_ns": UPPER_NS,
        "by_score_month": cohorts,
        "raw_tape": refs["raw_tape"],
        "state_contract_sha256": target.dynamic_transition_contract()["contract_sha256"],
        "genuine_feature_payloads_opened": 0,
        "whole_pre_January_history_for_FSM": True,
        "test_data_used": False,
        "historical_project_DEV_previously_used": True,
        "historical_project_DEV_summary": refs["prior_dev_report"],
        "score_role": "frozen_later_confirmation_on_previously_reused_project_DEV",
    }
    if all_timeframes:
        evidence["native_query_leads_minutes"] = dict(zip(target.TIMEFRAMES, target.DYNAMIC_TRANSITION_HORIZONS))
        evidence["common_maturity_purge_minutes"] = max(target.DYNAMIC_TRANSITION_HORIZONS)
    return evidence


def load_later_labels(refs, metadata=None, *, all_timeframes=False):
    """Rebuild pre-June states from the pinned tape, using common maturity across selected queries."""
    need(type(all_timeframes) is bool, "EXACT_ALL_TIMEFRAMES_MODE")
    tape, states, origin, metadata = _load_later_state_tape(refs, metadata)
    issue, source_rows = tape.issue_ns[origin:].copy(), tape.source_row[origin:].copy()
    a, observed = _project(tape, states, issue, source_rows, all_timeframes=all_timeframes)
    need(raw_owner.ref(refs["raw_tape"]["path"]) == refs["raw_tape"], "SOURCE_SHA_BOOKEND")
    return a, _later_coverage(refs, metadata, tape, origin, a, observed, all_timeframes)


LATER_FULL_DAY_LABEL_KEYS = (
    "issue_ns", "source_rows", "endpoint_source_rows",
    "state_activity", "state_activity_known", "state_up", "state_direction_known",
    "first_event_observed", "first_event_time_ns", "first_event_source_rows", "first_event_id",
    "risk_known_through_ns", "issue_direction_known",
    "current_activity", "current_activity_known", "current_up", "current_direction_known",
)


def _full_day_projection(tape, states, native, native_observed):
    """Lift only eligible issues to the complete label grid in bounded chunks."""
    issues, source_rows = native["issue_ns"], native["source_rows"]
    selected = np.flatnonzero(native["score_mature"])
    n = len(selected)
    need(n > 0 and np.all(np.diff(issues[selected]) > 0)
         and np.all(np.diff(source_rows[selected]) > 0), "EXACT_UNIQUE_MATURE_ISSUE_AXIS")
    labels = {key: np.empty(target._direction_path_shape(key, n), dtype=target.DIRECTION_PATH_ARRAY_DTYPES[key])
              for key in LATER_FULL_DAY_LABEL_KEYS}
    query = np.asarray(target.DIRECTION_PATH_NATIVE_STATE_QUERY_INDICES, dtype=np.intp)
    native_leads_ns = np.asarray(target.DYNAMIC_TRANSITION_HORIZONS, dtype=np.int64) * 60_000_000_000
    tf = np.arange(len(target.TIMEFRAMES))
    state_keys = ("state_activity", "state_activity_known", "state_up", "state_direction_known")
    current_keys = ("current_activity", "current_activity_known", "current_up", "current_direction_known")
    cap = target.DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS
    calls = 0
    for month in range(1, 6):
        take = np.flatnonzero(native["score_month"][selected] == month)
        cutoff = MONTH_EDGES[month]
        for left in range(0, len(take), cap):
            to = take[left:left + cap]
            rows = selected[to]
            query_issue = issues[rows]
            chunk = target.project_direction_path_targets(tape, states, query_issue, fold_upper_ns=cutoff,
                                                          max_rows=cap)
            need(np.array_equal(chunk["issue_ns"], query_issue)
                 and np.array_equal(chunk["source_rows"], source_rows[rows])
                 and np.all(query_issue >= MONTH_EDGES[month - 1])
                 and np.all(query_issue + target.DIRECTION_PATH_HAZARD_HORIZONS[-1] * 60_000_000_000 < cutoff),
                 "EXACT_FULL_DAY_MONTH_AND_SOURCE_JOIN")
            endpoint_rows = chunk["endpoint_source_rows"][:, query]
            expected_times = query_issue[:, None] + native_leads_ns
            expected_positions = np.searchsorted(tape.issue_ns, expected_times)
            expected_observed = native_observed[rows]
            observed_positions = expected_positions[expected_observed]
            need(np.array_equal(endpoint_rows >= 0, expected_observed)
                 and np.all(observed_positions < len(tape.issue_ns))
                 and np.array_equal(tape.issue_ns[observed_positions], expected_times[expected_observed])
                 and np.array_equal(endpoint_rows[expected_observed], tape.source_row[observed_positions])
                 and all(np.array_equal(chunk[key][:, tf, query], native[key][rows]) for key in state_keys)
                 and all(np.array_equal(chunk[key], native[key][rows]) for key in current_keys)
                 and np.array_equal(chunk["issue_direction_known"], chunk["current_direction_known"]),
                 "EXACT_FULL_DAY_NATIVE_QUERY_PARITY")
            for key in LATER_FULL_DAY_LABEL_KEYS:
                labels[key][to] = chunk[key]
            calls += 1
    need(np.array_equal(labels["issue_ns"], issues[selected])
         and np.array_equal(labels["source_rows"], source_rows[selected]), "EXACT_COMBINED_MATURE_ISSUE_AXIS")
    return labels, calls


def load_later_full_day_labels(refs, metadata=None):
    """Return compact canonical labels on the exact mature Jan--May issue axis.

    Labels contain all 288 endpoints and five TFs plus per-issue/TF first
    event and risk fields. The coverage includes the original native-query
    evidence and SHA256 of both selected axes for the frozen cache join.
    """
    tape, states, origin, metadata = _load_later_state_tape(refs, metadata)
    issue, source_rows = tape.issue_ns[origin:].copy(), tape.source_row[origin:].copy()
    native, observed = _project(tape, states, issue, source_rows, all_timeframes=True)
    labels, calls = _full_day_projection(tape, states, native, observed)
    need(raw_owner.ref(refs["raw_tape"]["path"]) == refs["raw_tape"], "SOURCE_SHA_BOOKEND")
    base = _later_coverage(refs, metadata, tape, origin, native, observed, True)
    return labels, {
        "native_queries": base,
        "mature_rows": len(labels["issue_ns"]),
        "mature_issue_ns_sha256": h1_data._digest(labels["issue_ns"]),
        "mature_source_rows_sha256": h1_data._digest(labels["source_rows"]),
        "full_day_target_contract_sha256": target.direction_path_target_contract()["contract_sha256"],
        "timeframes": list(target.TIMEFRAMES),
        "state_horizon_minutes": list(target.DIRECTION_PATH_STATE_HORIZONS),
        "hazard_horizon_minutes": list(target.DIRECTION_PATH_HAZARD_HORIZONS),
        "projection_calls": calls,
        "exact_native_query_parity": True,
        "exclusive_month_cutoffs": True,
        "test_data_used": False,
    }


FIT_YEAR = "2025"
MONTHS = tuple(f"2026-{m:02d}" for m in range(1, 6))
START = "2026-01-01"
END = "2026-06-01"


def _ns(date):
    return int(np.datetime64(date, "ns").astype(np.int64))


def _predictions(a, receipt, old_fit):
    states = metrics._PERSISTENCE_STATES
    h1, m5 = (metrics._current_state({key: a[key][:, i] for key in metrics._LABELS
                                       if key.startswith("current_")}) for i in (0, 1))
    base = {}
    for head in ("activity", "side"):
        saved = old_fit[head]
        pri = saved["prior_probability"]
        p = np.array([saved["persistence"][key]["positive_probability"] for key in states])
        need(0 < pri < 1 and np.isfinite(p).all() and np.all((0 < p) & (p < 1))
                 and p[states.index("UNKNOWN")] == pri, "FROZEN_TRANSITION_TABLE_" + head)
        base[head] = (np.full(len(h1), logit(pri)), logit(p)[h1])
    required_pairs = {(states[i], states[j]) for i in candidate.SIDE_STATES for j in candidate.SIDE_STATES}
    cells = receipt["cells"]
    need(len(cells) == len(required_pairs) and {(c["H1"], c["M5"]) for c in cells} == required_pairs,
             "FROZEN_FOUR_CELLS")
    side = base["side"][1].copy()
    assignments = []
    for cell in cells:
        h1_prob = old_fit["side"]["persistence"][cell["H1"]]["positive_probability"]
        n, k = cell["prefix_known"], cell["prefix_UP"]
        saved_prob = cell["probability_UP"]
        expected = (k + candidate.SHRINKAGE * h1_prob) / (n + candidate.SHRINKAGE)
        need(type(n) is type(k) is int and 0 <= k <= n and 0 < saved_prob < 1
                 and cell["H1_probability_UP"] == h1_prob and saved_prob == expected, "FROZEN_CELL_ARITHMETIC")
        here = (h1 == states.index(cell["H1"])) & (m5 == states.index(cell["M5"]))
        if n:
            side[here] = logit(saved_prob)
        assignments.append({**cell, "later_input_rows": int(here.sum())})
    return {"candidate": (base["activity"][1], side),
            "persistence": (base["activity"][1], base["side"][1]),
            "prior": (base["activity"][0], base["side"][0])}, assignments


def _score(predictions, masks, selection):
    arms, comparisons = candidate._summaries(predictions, masks, selection)
    return {"support": metrics._support(masks, selection), "arms": arms, "gains": comparisons}


def score_later(a, old_parent, context_result):
    """Apply the archived 2021–24 prefix tables with no fitting or calibration."""
    scores = context_result["scores"]
    source = old_parent["folds"][FIT_YEAR]
    fit = scores["folds"][FIT_YEAR]
    fit_clock = source["clock"]
    need(context_result["test_data_used"] is False and scores["test_data_used"] is False
             and old_parent["test_data_used"] is False and scores["all_development_gains_qualified"] is True
             and fit["strict_gains_over_both_references"] is True and fit["clock"] == fit_clock
             and fit["fit_rows"] == source["fit_rows"] and fit_clock["fit_first_ns"] == _ns("2021-01-01")
             and fit_clock["fit_issue_end_exclusive_ns"] == _ns("2025-01-01") - earlier.LEAD_NS,
             "QUALIFIED_FROZEN_2025_PREFIX")
    issue = a["issue_ns"]
    need(issue.ndim == 1 and issue.dtype == np.int64 and len(issue) > 0
             and _ns(START) <= issue[0] <= issue[-1] < _ns(END) and (issue[1:] > issue[:-1]).all(),
             "STRICT_LATER_ISSUES")
    for key in metrics._LABELS:
        shape = (len(issue), 2) if key.startswith("current_") else (len(issue),)
        need(a[key].shape == shape and a[key].dtype == np.bool_, "STATE_LAYOUT:" + key)
    need(not np.any(a["state_activity"] & ~a["state_activity_known"])
             and not np.any(a["state_up"] & ~a["state_direction_known"])
             and not np.any(a["current_activity"] & ~a["current_activity_known"])
             and not np.any(a["current_up"] & ~a["current_direction_known"]), "STATE_MASKS")
    month = issue.astype("datetime64[ns]").astype("datetime64[M]")
    valid = issue + earlier.LEAD_NS < (month + np.timedelta64(1, "M")).astype("datetime64[ns]").astype(np.int64)
    need(np.array_equal(valid, a["score_mature"]), "EXACT_LOADER_MATURITY")
    rows = np.flatnonzero(valid)
    need(tuple(str(m) for m in np.unique(month[rows])) == MONTHS, "FIVE_MATURE_MONTHS")
    inputs = {key: a[key][rows] for key in metrics._LABELS}
    predictions, assignments = _predictions(inputs, fit, source["fit"])
    masks = metrics._masks(inputs, np.arange(len(rows), dtype=np.int64))
    pooled = _score(predictions, masks, slice(None))
    monthly = {
        name: _score(predictions, masks, month[rows] == np.datetime64(name, "M"))
        for name in MONTHS
    }
    weeks = (issue[rows] - 4 * earlier.DAY_NS) // (7 * earlier.DAY_NS)
    boundaries = np.r_[0, np.flatnonzero(weeks[1:] != weeks[:-1]) + 1, len(rows)]
    weekly = [{"block_id": int(weeks[lo]), **_score(predictions, masks, slice(lo, hi))}
              for lo, hi in zip(boundaries[:-1], boundaries[1:])]
    need(sum(m["support"]["rows"] for m in monthly.values()) ==
             sum(w["support"]["rows"] for w in weekly) == pooled["support"]["rows"] == len(rows),
             "EXACT_TIME_PARTITIONS")
    monthly_gains = [m["gains"]["persistence"] for m in monthly.values()]
    win_nll = sum(m["side.NLL"] is not None and m["side.NLL"] > 0 for m in monthly_gains)
    win_brier = sum(m["side.Brier"] is not None and m["side.Brier"] > 0 for m in monthly_gains)
    win_both = sum(all(m[key] is not None and m[key] > 0 for key in ("side.NLL", "side.Brier"))
                   for m in monthly_gains)
    pooled_pass = all(all(x is not None and x > 0 for x in arm.values()) for arm in pooled["gains"].values())
    monthly_pass = win_both > len(MONTHS) // 2
    return {"schema_version": "gx1_h1_m5_frozen_later_score_v1", "fit_clock": fit_clock,
            "score_start_ns": _ns(START), "score_end_exclusive_ns": _ns(END),
            "monthly_purge_seconds": earlier.LEAD_NS // 1_000_000_000,
            "input_rows": len(issue), "purged_rows": int((~valid).sum()), "cells": assignments,
            "pooled": pooled, "monthly": monthly, "weekly": weekly, "test_data_used": False,
            "decision": {"pooled_all_seven_gains_over_both": pooled_pass,
                         "months_won_side_NLL_vs_persistence": win_nll,
                         "months_won_side_Brier_vs_persistence": win_brier,
                         "months_won_both_vs_persistence": win_both,
                         "monthly_majority_both_vs_persistence": monthly_pass,
                         "all_predeclared_later_gates_passed": pooled_pass and monthly_pass}}


def run(binding, preflight, cap, *, five=False, review=False, feature=False):
    root, plan_path = _study_route(five, review, feature)
    key = root.name.lower()
    need(sys.dont_write_bytecode and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_ENV")
    plan = host.read(binding, plan_path)
    host.head_clear(plan["source_commit"])
    need(plan == campaign(five=five, review=review, feature=feature) and not root.exists() and not root.is_symlink(), "EXACT_FRESH_PLAN")
    policy_ref = host.file_ref(host.POLICY)
    policy = host.read(policy_ref, host.POLICY)
    g, w = policy[key], policy["current_work"]
    n = w["direction_low_adverse_work"]
    need(all(policy[k] is False for k in earlier.FLAGS) and n["TEST_authorized"] is False
         and w["latest_terminal"] == plan["context_terminal"] and g["plan"] == binding
         and g["status"] == ("PREPARED" if preflight else "ADMITTED_ONE_USE")
         and g["execution_authorized"] is not preflight and g["remaining_invocations"] == int(not preflight)
         and g["TEST_authorized"] is g["fit_authorized"] is False, "EXACT_CLOSED_FIT_POLICY")
    archive_ok("SOURCE", binding, g["SOURCE_backup"], five=five, review=review, feature=feature)
    metadata = validate_later_inputs(plan["inputs"])
    parent = host.read(plan["context_result"])
    old = None if five else host.read(plan["prior_result"])
    if review:
        from gx1.audit import native_m5_d1_h4_observability_v1 as diagnostic
        diagnostic_meta = diagnostic.validate_diagnostic_inputs(plan, old, parent)
    if feature:
        from gx1.audit import native_m5_five_tf_feature_residual_v1 as feature_fit
        for label, ref in plan["warm_archives"].items():
            feature_fit.archive_verified(ref, plan["warm_fit_plan"], label)
        _, _, feature_layout = feature_fit.features.validate_feature_metadata(plan["feature_inputs"])
        initial = feature_fit._parent_coefficients(parent, feature_layout)
        later = host.read(plan["state_later_result"])
        need(g["relaunch_authorized"] is False
             and plan["predeclared_axes"] == later["data_coverage"]
             and feature_fit.optimizer.coefficient_sha256(initial[plan["frozen_fit_fold"]]) == plan["frozen_coefficient_sha256"],
             "FROZEN_FEATURE_COEFFICIENTS_AND_AXES")
        feature_fit.state_fit.estimator.frozen_later_tables(old)
    if five:
        from gx1.audit.native_m5_five_tf_probability_model_v1 import frozen_later_tables, score_frozen_later
        if preflight:
            frozen_later_tables(parent)
    if preflight:
        need(w["prepared_plan"] == n["prepared_plan"] == binding
             and n["active_plan"] is w["active_plan"] is None, "CLOSED_PREFLIGHT")
        frozen_refs = {k: plan[k] for k in ("frozen_coefficient_sha256", "frozen_normalization_sha256")} if feature else {}
        return {"status": "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT", "plan": binding, "execution": cap, **frozen_refs}
    pre = host.read(g["preflight"])
    need(pre["status"] == "PREFLIGHT_PASS_NO_CLAIM_NO_PAYLOAD_NO_FIT" and pre["plan"] == binding
         and w["active_plan"] == n["active_plan"] == binding and w["active_stage"] == n["active_stage"] == key,
         "EXACT_PREFLIGHT_AND_STAGE")
    if feature:
        need(all(pre[k] == plan[k] for k in ("frozen_coefficient_sha256", "frozen_normalization_sha256")),
             "FROZEN_PREFLIGHT_IDENTITIES")
    root.mkdir()
    claim = host.publish(root / "CLAIM.json", {"plan": binding, "policy": policy_ref, "execution": cap,
                                              "observed_utc": host.stamp()})
    began = time.monotonic()
    terminal = {"plan": binding, "claim": claim, "test_data_used": False}

    def deadline(_sig, _frame):
        raise TimeoutError("H1_M5_LATER_DEV_DEADLINE")

    handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(plan["deadline_seconds"])
    try:
        bound_payloads = {"raw_tape": plan["inputs"]["raw_tape"]}
        if review:
            bound_payloads.update(diagnostic.diagnostic_payloads(plan))
        if feature:
            bound_payloads["feature_archive"] = plan["feature_inputs"]["feature_archive"]
        opens = earlier._payload_guard(bound_payloads)
        labels, coverage = load_later_labels(plan["inputs"], metadata, all_timeframes=five or review or feature)
        extra = {}
        need(opens.get(plan["inputs"]["raw_tape"]["path"], 0) > 0, "EXACT_REAL_TAPE_OPEN")
        if review:
            result = diagnostic.evaluate(plan, diagnostic_meta, labels, old, parent)
        elif feature:
            need(coverage == plan["predeclared_axes"], "EXACT_LATER_AXES_CLOCK_AND_MATURITY")
            X, geometry = feature_fit.features.load_features(
                plan["feature_inputs"], labels["issue_ns"], labels["source_rows"], later=True)
            residual, fit_bindings = feature_fit.frozen_later_residual(X, geometry, parent)
            del X
            result = feature_fit.review.score_frozen_feature_later(labels, old, later["scores"], residual)
            need(fit_bindings["fit_fold"] == plan["frozen_fit_fold"]
                 and fit_bindings["coefficients_sha256"] == plan["frozen_coefficient_sha256"]
                 and fit_bindings["fit_normalization_sha256"] == plan["frozen_normalization_sha256"]
                 and all(opens.get(ref["path"], 0) > 0 and host.file_ref(Path(ref["path"])) == ref
                         for ref in bound_payloads.values()), "EXACT_FROZEN_COEFFICIENTS_AND_PAYLOAD_BOOKENDS")
            extra = {"feature_geometry": geometry, "frozen_feature_fit": fit_bindings}
        elif five:
            result = score_frozen_later(labels, parent)
        else:
            result = score_later(labels, old, parent)
        host.head_clear(plan["source_commit"])
        need(plan == campaign(five=five, review=review, feature=feature) and host.file_ref(host.POLICY) == policy_ref
             and host.file_ref(plan_path) == binding, "SOURCE_POLICY_BOOKENDS")
        result_ref = host.publish(root / "RESULT.json", {
            "plan": binding, "claim": claim, "scores": result, "data_coverage": coverage,
            "seconds": time.monotonic() - began, "fit_calls": 0, "model_forwards": 0, "payload_opens": opens,
            "test_data_used": False, "source_unchanged": True, "economic_edge_proven": False, **extra,
        })
        terminal.update(status="COMPLETE", result=result_ref, exit_code=0, source_unchanged=True)
    except BaseException as error:
        terminal.update(status="FAILED_CONSUMED", exit_code=1, error_type=type(error).__name__,
                        error=str(error), source_unchanged=None)
        host.publish(root / "TERMINAL.json", terminal)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    return host.publish(root / "TERMINAL.json", terminal)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("phase", choices=("preflight", "run", "SOURCE", "FINAL"))
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--refs-sha256")
    routes = parser.add_mutually_exclusive_group()
    routes.add_argument("--five", action="store_true")
    routes.add_argument("--observability", action="store_true")
    routes.add_argument("--feature-residual", action="store_true")
    args = parser.parse_args()
    root, plan_path = _study_route(args.five, args.observability, args.feature_residual)
    binding = {"path": str(plan_path), "sha256": args.sha256}
    cap = host.capped()
    if args.phase in ("SOURCE", "FINAL"):
        path = root.with_name(root.name + "_" + args.phase + "_ARCHIVE_REFS.json")
        refs = host.read({"path": str(path), "sha256": args.refs_sha256}, path)
        need(refs["plan"] == binding and refs["label"] == args.phase, "ARCHIVE_CONFIG")
        value = packed(args.phase, binding, refs["refs"], five=args.five, review=args.observability, feature=args.feature_residual)
    else:
        value = run(binding, args.phase == "preflight", cap, five=args.five, review=args.observability, feature=args.feature_residual)
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
