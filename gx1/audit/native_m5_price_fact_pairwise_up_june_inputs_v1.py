"""Archived metadata for the frozen paired UP June DEV check."""

from gx1.audit import native_m5_price_fact_centered_up_cross_inputs_v1 as cross
from gx1.audit import native_m5_price_fact_centered_up_june_inputs_v1 as june
from gx1.contracts import native_m5_price_fact_frozen_eval_v1 as fold
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control
from gx1.contracts import native_m5_price_fact_targets_v1 as targets


TRAIN = "M5_PRICE_FACT_AUX0_PAIRWISE_UP_TRAIN_20261216_001"
TRAIN_PLAN = june.pin(TRAIN + "_PLAN.json", "6986ccef0a6ae91f3a6d4041d14dacdcf852970ec6d1c780e2f3db890ebb9108")
TRAIN_TERMINAL = june.pin(TRAIN + "/TERMINAL.json", "b7dec201cefeb00ddc1c0ebe08a509c46a9d53b825e59600e2f973ce2bbc5a2d")
TRAIN_FINAL = june.pin(TRAIN + "_FINAL.receipt.json", "8fdfbb54b278ef11e0661d6bb88ab8e0a69de9b78d0cbd43d5f1d25677c6b643")
AXES, LEADS, ROWS = cross.AXES, june.LEADS, june.ROWS
ARMS = ("ordinary", "pairwise")
host = june.host


def _need(ok, reason):
    if not ok:
        raise ValueError("PAIRWISE_UP_JUNE_INPUTS_" + reason)


def _frozen_heads(stats):
    terminal, members, manifest = june.complete_archive(TRAIN_TERMINAL, TRAIN_FINAL, TRAIN)
    root = host.EVIDENCE / TRAIN
    plan = host.read(TRAIN_PLAN)
    result = host.read(terminal["result"], root / "FROZEN_FIT.json")
    ref = result["frozen_heads"]
    measured = result["measured"]
    forecast_ref = result["forecast"]["arrays"]
    june.members_include(members, ref, forecast_ref)
    _need(terminal["plan"] == result["plan"] == TRAIN_PLAN and terminal["claim"] == result["claim"]
          and terminal["remaining_invocations"] == 0 and terminal["relaunch_allowed"] is False
          and plan["name"] == TRAIN and plan["metadata"]["fit_statistics"] == stats
          and plan["native_training_authorized"] is plan["test_data_used"] is result["test_data_used"] is False
          and result["TRAIN_only"] is True and measured["frozen_state_preserved_in_forecast"] is True
          and measured["score_calls"] == 0 and ref["path"] == str(root / "FROZEN_HEADS.json")
          and forecast_ref["path"] == str(root / "TRAIN_FORECAST.npz")
          and plan["TRAIN_rows"] == measured["rows"] == stats["rows"] == 354550
          and measured["batches_per_arm"] == plan["optimizer_updates_per_arm"] == 3694
          and measured["optimizer_updates"] == dict.fromkeys(ARMS, 3694)
          and measured["NN_forwards"] == result["NN_forwards"] == result["june_outcome_rows"] == 0
          and result["score"]["archived_sci005_scores_exact"] is True,
          "COMPLETE_TRAIN_FROZEN_BEFORE_SCORE")
    return ref, [TRAIN_PLAN, TRAIN_TERMINAL, TRAIN_FINAL, manifest, terminal["result"]]


def _persistence(original, truth_ref, headers, stats, old_meta):
    refs = june.PERSISTENCE_REFS
    terminal, members, manifest = june.complete_archive(refs["terminal"], refs["final"], june.PERSISTENCE)
    root = host.EVIDENCE / june.PERSISTENCE
    plan = host.read(terminal["plan"])
    result = host.read(terminal["result"], root / "RESULT.json")
    ref = refs["forecast"]
    june.members_include(members, ref)
    bound = plan["inputs"]
    _need(terminal["remaining_invocations"] == 0 and terminal["relaunch_allowed"] is False
          and result["claim"] == terminal["claim"]
          and result["plan"] == terminal["plan"] == old_meta["persistence_plan"]
          and result["forecast"] == old_meta["persistence_forecast"] == ref
          and ref["path"] == str(root / "FORECAST.json") and terminal["result"] == old_meta["persistence_result"]
          and result["test_data_used"] is False and result["reused_development_only"] is True
          and result["fit_calls"] == result["optimizer_updates"] == 0 and result["june_outcome_rows"] == ROWS
          and result["payload"]["denied_attempts"] == 0
          and set(result["payload"]["physical_payload_opens"]) == {value["path"] for value in bound.values()}
          and bound["june_original"] == original["arrays"] and bound["june_truth"] == truth_ref
          and plan["metadata"]["original_headers"] == original["array_headers"]
          and plan["metadata"]["truth_headers"] == headers and plan["metadata"]["fit_statistics"] == stats
          and plan["metadata"]["frozen_persistence"]["fit_statistics_sha256"] == stats["contract_sha256"]
          and tuple(plan["metadata"]["frozen_persistence"]["lead_minutes"]) == LEADS,
          "EXACT_DURABLE_CAUSAL_PERSISTENCE")
    return ref, [refs["terminal"], refs["final"], manifest, terminal["result"], terminal["plan"]]


def bindings():
    """Authenticate plans, metadata and FINAL member references without opening binary inputs."""
    matched, original = june.original()
    matched_plan = host.read(matched["plan"])
    certificate_ref = matched["target_certificate"]
    certificate = host.read(certificate_ref)
    truth_ref, truth_headers = certificate["target_arrays"], certificate["array_headers"]
    source, hidden_headers, capture_parents = cross._original_hidden_and_head(
        {"june_axis": original["arrays"], "feature_archive": matched_plan["inputs"]["feature_archive"]}, matched,
    )
    score, _, score_parents = cross._complete(cross.JUNE_SCORE_REFS, june.SCORE)
    level, _, level_parents = cross._complete(cross.PREDECESSOR, cross.LEVEL_RANK)
    score_plan = host.read(cross.JUNE_SCORE_REFS["plan"])
    level_plan = host.read(cross.PREDECESSOR["plan"])
    score_ref = host.read(cross.JUNE_SCORE_REFS["terminal"])["result"]
    level_ref = host.read(cross.PREDECESSOR["terminal"])["result"]
    old_meta = score_plan["metadata"]
    stats_ref = old_meta["price_statistics"]
    stats = host.read(stats_ref)
    targets._sealed(stats, "PAIRWISE_UP_JUNE_TRAIN_STATISTICS_SEAL")
    _need(certificate["rows"] == score["score"]["rows"] == level["diagnostic"]["rows_June"] == ROWS
          and certificate["population_role"] == "DEV_JUNE2026"
          and certificate["lower_ns"] == fold.LOWER_NS and certificate["observation_cutoff_ns"] == fold.UPPER_NS
          and certificate["TEST_rows"] == stats["TEST_rows"] == 0 and stats["SCORE_statistics"] is False
          and certificate["UNKNOWN_preserved"] is certificate["price_known_independent_of_FSM_ATR"] is True
          and truth_ref == matched["target_arrays"] == score_plan["inputs"]["truth"] == level_plan["inputs"]["june_truth"]
          and original["arrays"] == score_plan["inputs"]["sci005"] == level_plan["inputs"]["june_sci005"]
          and truth_headers == old_meta["truth_headers"] == level_plan["metadata"]["headers"]["june_truth"]
          and original["array_headers"] == old_meta["reference_headers"] == level_plan["metadata"]["headers"]["june_sci005"]
          and stats_ref == level_plan["metadata"]["fit_statistics"] == matched_plan["inputs"]["price_fact_fit_statistics"]
          and level_plan["previous_terminal"] == cross.JUNE_SCORE_REFS["terminal"]
          and level_plan["metadata"]["june_comparison"] == score_ref
          and level_plan["metadata"]["persistence_forecast"] == old_meta["persistence_forecast"]
          and score["reused_development_only"] is level["reused_development_only"] is True
          and score["score"]["historical_reference_replay_exact"] is level["diagnostic"]["june_original_scores_replayed"] is True
          and all(run[key] == 0 for run in (score, level) for key in ("fit_calls", "optimizer_updates", "NN_forwards"))
          and tuple(score["score"]["lead_minutes"]) == LEADS
          and all(hidden_headers[key] == truth_headers[key] == original["array_headers"][key]
                  and score["score"]["axis_proof"][key + "_sha256"] == hidden_headers[key]["sha256"] for key in AXES)
          and cross._headers_match(truth_headers, hidden_headers,
                                   (("net_change_bps", "<f8", 288), ("net_price_known", "|b1", 288)))
          and cross._headers_match(original["array_headers"], hidden_headers, ((cross.UP, "<f4", 288),)),
          "MATCHED_ARCHIVED_JUNE_AXES_PRIOR_AND_SCORE")
    heads_ref, fit_parents = _frozen_heads(stats)
    persistence_ref, causal_parents = _persistence(original, truth_ref, truth_headers, stats, old_meta)
    inputs = {"june_hidden": source["sci005_hidden"], "sci005_forecast": original["arrays"], "june_truth": truth_ref}
    metadata = {"june_hidden_headers": hidden_headers, "sci005_forecast_headers": original["array_headers"],
                "june_truth_headers": truth_headers, "train_heads": heads_ref, "persistence_forecast": persistence_ref,
                "fit_statistics": stats, "archived_june": score_ref, "archived_equal_persistence": level_ref}
    refs = [*fit_parents, *causal_parents, *score_parents, *level_parents, *capture_parents,
            *june.MATCHED.values(), matched["plan"], certificate_ref, stats_ref]
    # The original SCI005 RESULT is authenticated as a manifest member by the capture owner.
    parents = {ref["path"]: ref for ref in refs if ref != control.CONTROL["result"]}
    _need(all(parents[ref["path"]] == ref for ref in refs if ref != control.CONTROL["result"]),
          "CONFLICTING_PARENT_REFERENCES")
    return inputs, metadata, list(parents.values())
