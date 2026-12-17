"""Read DATA003 packets and complete native TRAIN contexts without a model."""

import hashlib
import json
from pathlib import Path

import numpy as np

from gx1.audit import build_native_m5_ta_feature_cache_v1 as cache
from gx1.audit import native_m5_price_fact_whole_h1_train_work_v1 as science
from gx1.audit import native_m5_price_fact_whole_h1_support_v1 as support
from gx1.audit import native_m5_whole_h1_year_contrast_visits_v1 as visits
from gx1.audit.native_m5_first_hit_opportunity_frozen_eval_v1 import _qualify_provider_windows
from gx1.audit.native_m5_low_adverse_data_v1 import decode_selected
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control
from gx1.contracts import native_m5_price_fact_targets_v1 as price


DATA = "M5_WHOLE_H1_YEAR_CONTRAST_DATA_20261216_003"
TARGETS = "M5_EARLY_TRAIN_2019_2020_TARGETS_QUALIFICATION_20261216_002"
SCI = "M5_PRICE_FACT_AUX0_WHOLE_H1_SCI_20261216_002"
DATA_PLAN = control.pin(DATA + "_PLAN.json", "506c018ed3de6bd956a25fdf09dd328ade623fc58834589efc30f1f711751554")
DATA_RESULT = control.pin(DATA + "/RESULT.json", "bd7212faed4cc441f43b6faa5af21ab754d8a23ef0274395e4cffc13c0774f2a")
DATA_TERMINAL = control.pin(DATA + "/TERMINAL.json", "16862204eda5daaed2a36417ebbc396dedda9f5464f2250d575a099eb8fb52aa")
DATA_FINAL = control.pin(DATA + "_FINAL.receipt.json", "2d555b1b4c7dd1194002ec7baafd94df1e6a26b03ca70014c7de4d65742e1c2a")
VISITS = control.pin(DATA + "/VISITS.json", "8895c9a2d7e6b18606a054da97b03867a13165cbf4225fa1cd5379c767d9e6d5")
EARLY_SNAPSHOT = control.pin(DATA + "/FEATURE_INPUTS.json", "8ff5caa3245fd398894078d5c7cc574c8a7c83064f28ec7ccc81f3db0cc3d9b0")
EARLY_RESULT = control.pin(TARGETS + "/RESULT.json", "f9a9601b2a95c04e4d1ddeaab291feb5ff4022f29c5438c9085ca77610a238e6")
EARLY_TERMINAL = control.pin(TARGETS + "/TERMINAL.json", "72d809c9c2557877aae6cb79c908f30d4098abbc385f0b5b9df44ba2cacb2873")
EARLY_FINAL = control.pin(TARGETS + "_FINAL.receipt.json", "ea66fb2ef00a2109e007eef20aa0c39611b3c69d2dd587355dbfbbce925b168c")
SCI_PLAN = control.pin(SCI + "_PLAN.json", "a9b4f5892f1e8c4116a6556f96be31b0f96f66e567a49742f734e194d9c9651d")
SCI_RESULT = control.pin(SCI + "/RESULT.json", "d8d49bbf81e47c7eba861d55f8625d67767c5b828b185d53f501794270c2819a")
SCI_TERMINAL = control.pin(SCI + "/TERMINAL.json", "62b6881c5034dbb6cdd37cb95f998c588b189e2558623adc95672c434587d409")
SCI_FINAL = control.pin(SCI + "_FINAL.receipt.json", "c8c7bde37f4f18c89ff0cf6e26f911189d8d6448bb8cd0ffcca6a7203aca770e")
PACKETS = ("early_first_B96", "early_tail_B29", "original_first_B96")
EARLY_HEADER_NAMES = dict(zip(PACKETS[:2], ("initial_B96", "tail_B29"), strict=True))
EARLY_ROLES = ("earlier_feature_archive", "earlier_price", "earlier_state")
ORIGINAL_ROLES = ("feature_archive", "train_truth", "joint_train_truth")
ARCHIVE_ROLES = (*EARLY_ROLES, *ORIGINAL_ROLES)
FEATURE_KEYS = {"seq_x", "snap_x", "ctx_cont", "ctx_cat", "seq_m5", "seq_m15", "seq_h1", "seq_h4", "seq_d1"}
FACTORY_SHA256 = "3a683368e6b742fb61687e30c4c1d6e316402e1e14620cf733498093c560f740"
FROZEN_M = 743_949_693
ARMS = ("earlier_2019_2020", "matched_budget_original_prefix")


def _need(condition, detail):
    if not bool(condition):
        raise ValueError("WHOLE_H1_YEAR_CONTRAST_PACKETS_" + detail)


def _typed_roles(data_result, early_result, original_plan):
    return {
        "earlier_feature_archive": data_result["earlier_archive"],
        "earlier_price": early_result["price_archive"]["arrays"],
        "earlier_state": early_result["whole_provider_state_archive"]["arrays"],
        **{key: original_plan["inputs"][key] for key in ORIGINAL_ROLES},
    }


def bindings():
    """Resolve six numerical roles plus immutable JSON parents."""
    data_result, early_result, original_plan = map(cache.read, (DATA_RESULT, EARLY_RESULT, SCI_PLAN))
    source = original_plan["inputs"]
    aux0 = cache.read(source["aux0_plan"])
    aux0_refs = aux0["inputs"]
    owners = [*(source[key] for key in ("aux0_plan", "support_plan", "support_result", "support_terminal")),
              *(aux0_refs[key] for key in (*science.mechanics.MODEL_DOCUMENTS, *science.mechanics.INITIAL_DOCS,
                                           "feature_snapshot"))]
    parents = [DATA_PLAN, DATA_RESULT, DATA_TERMINAL, DATA_FINAL, VISITS, EARLY_SNAPSHOT,
               EARLY_RESULT, EARLY_TERMINAL, EARLY_FINAL, SCI_PLAN, SCI_RESULT, SCI_TERMINAL, SCI_FINAL, *owners]
    return _typed_roles(data_result, early_result, original_plan), list({ref["path"]: ref for ref in parents}.values())


def _read_terminal(ref, result_ref):
    terminal = cache.read(ref)
    _need(terminal["result"] == result_ref and terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
          and terminal["remaining_invocations"] == 0 and terminal["relaunch_allowed"] is False
          and terminal["source_unchanged"] is True and terminal["test_data_used"] is False, "COMPLETE_PARENT_TERMINAL")
    return terminal


def _boundary_schedule(schedule, result):
    census = schedule["census"]
    earlier = census["prefixes"]["earlier_2019_2020"]["visits"]
    original = census["shared_original_suffix"]["visits"]
    _need(census["batch_rows"] == 96 and census["prefix_visits"] == len(earlier) == result["prefix_visits_each"] == 1477
          and census["suffix_visits"] == len(original) == result["shared_suffix_visits"] == 3694
          and census["rows_per_arm"] == result["rows_per_arm"] == 496275
          and census["original_steps_verified"] == 3694 and census["matched_prefix_price_update_schedule"] is True
          and census["test_data_used"] is schedule["test_data_used"] is result["test_data_used"] is False,
          "EXACT_DATA003_SCHEDULE")
    selected = dict(zip(PACKETS, (earlier[0], earlier[-1], original[0]), strict=True))
    for entry, expected in zip(selected.values(), ((0, 0, 0, 96, 26496, 36, 48), (1476, 1476, 141696, 29, 406, 12, 17),
                                                  (1477, 0, 0, 96, 26496, 0, 37)), strict=True):
        keys = ("global_visit", "segment_batch", "source_offset_start", "rows", "price_known_points", "h1_DOWN", "h1_UP")
        _need(tuple(entry[key] for key in keys) == expected
              and entry["source_offset_stop_exclusive"] == entry["source_offset_start"] + entry["rows"]
              and entry["observed_denominator"] == 2 * entry["price_known_points"]
              and entry["h1_known"] == entry["h1_DOWN"] + entry["h1_UP"]
              and entry["price_update"] is entry["h1_update"] is True, "EXACT_BOUNDARY_VISIT")
    return selected


def prepare(inputs):
    """Authenticate DATA003, native initial state and target/feature headers without numerical I/O."""
    original_plan, early_result, data_plan, data_result = map(cache.read, (SCI_PLAN, EARLY_RESULT, DATA_PLAN, DATA_RESULT))
    visit_bytes = Path(VISITS["path"]).read_bytes()
    _need(hashlib.sha256(visit_bytes).hexdigest() == VISITS["sha256"], "EXACT_VISITS_BYTES")
    schedule = json.loads(visit_bytes)
    _need(inputs == _typed_roles(data_result, early_result, original_plan), "EXACT_INPUT_ROLES")
    data_terminal = _read_terminal(DATA_TERMINAL, DATA_RESULT)
    early_terminal = _read_terminal(EARLY_TERMINAL, EARLY_RESULT)
    original_terminal = _read_terminal(SCI_TERMINAL, SCI_RESULT)
    _need(original_terminal["plan"] == SCI_PLAN == data_plan["original_plan"]
          and data_plan["original_result"] == schedule["original_science"] == SCI_RESULT
          and early_terminal["plan"] == early_result["plan"] and early_terminal["claim"] == early_result["claim"]
          and early_result["test_data_used"] is False and early_result["DEV_rows"] == 0
          and data_terminal["plan"] == data_result["plan"] == schedule["plan"] == DATA_PLAN
          and data_terminal["claim"] == data_result["claim"] == schedule["claim"]
          and schedule["earlier_targets"] == data_plan["earlier_targets"] == EARLY_RESULT
          and data_result["visit_schedule"] == VISITS
          and schedule["earlier_features"] == data_result["earlier_features"] == EARLY_SNAPSHOT
          and data_result["DEV_rows"] == data_result["fit_calls"] == data_result["model_forwards"]
          == data_result["normalization_fits"] == data_result["denied_payload_opens"] == 0, "DATA003_LINEAGE")
    selection = _boundary_schedule(schedule, data_result)
    native = science.prepare(original_plan["inputs"])
    aux0, docs = native["aux0"], native["docs"]
    refs = aux0["inputs"]
    compatibility = data_result["source_compatibility"]
    _need(data_plan["frozen_refs"] == data_result["frozen_refs"]
          == {key: refs[key] for key in data_result["frozen_refs"]}
          and set(data_result["frozen_refs"]) == {"feature_snapshot", "initial_result", "input_binding",
                                                   "normalization", "price_fact_fit_statistics"}
          and data_result["frozen_global_TRAIN_M"] == docs["price_fact_fit_statistics"]["global_TRAIN_M"] == FROZEN_M
          and data_result["frozen_original_rows_divisor"] == docs["price_fact_fit_statistics"]["rows"] == visits.ORIGINAL_ROWS
          and docs["price_fact_fit_statistics"]["fit_cutoff_ns"] == visits.TRAIN_UPPER_NS
          and compatibility["original_model_binding"] == docs["input_binding"]
          and compatibility["frozen_normalization"] == refs["normalization"]
          and compatibility["retrospective_TRAIN_only"] is True, "FROZEN_ORIGINAL_OBJECTIVE_AND_NORMALIZATION")
    snapshots = {"early": EARLY_SNAPSHOT, "original": refs["feature_snapshot"]}
    early_snapshot, original_snapshot = map(cache.read, snapshots.values())
    es, os = (doc["surfaces_metadata"] for doc in (early_snapshot, original_snapshot))
    expected_provider = es["provider_contract"]["contract_sha256"]
    early_axes, original_axes = es["axes"]["contract_sha256"], os["axes"]["contract_sha256"]
    _need(early_snapshot["archive"] == inputs["earlier_feature_archive"]
          and original_snapshot["archive"] == inputs["feature_archive"]
          and all(len(doc["arrays"]) == 27 and doc["reload_all_arrays_dtype_shape_equal_nan_and_bytes_sha256"] is True
                  for doc in (early_snapshot, original_snapshot))
          and es["provider_contract"] == os["provider_contract"] and es["field_lineage"] == os["field_lineage"]
          and expected_provider == docs["input_binding"]["feature_provider_contract_sha256"]
          and docs["normalization"]["source_axes_sha256"] == docs["input_binding"]["source_axes_sha256"] == original_axes
          and docs["normalization"]["contract_sha256"] == docs["input_binding"]["input_normalization_sha256"]
          and early_axes != original_axes and early_axes == compatibility["earlier_source_axes_sha256"],
          "DISTINCT_PROVIDER_AXES_AND_SHARED_FROZEN_TRANSFORM")
    early_coverage = compatibility["qualified_windows_and_domains"]
    _need(early_coverage["rows"] == visits.EARLY_ROWS
          and early_coverage["input_ready_all"] is early_coverage["all_issue_axis_preserved"]
          is early_coverage["category_domain_all_rows"] is True
          and early_coverage["input_normalization_refit"] is early_coverage["model_constructed_at_qualification"] is False
          and all(early_coverage[key + "_sha256"] == visits.EARLY_AXES[key] for key in visits.AXES)
          and set(early_coverage["causal_windows"]) == set(docs["input_binding"]["timeframes"])
          and all(cell["causal_closed_tails"] == cell["consecutive_source_windows"] == visits.EARLY_ROWS
                  for cell in early_coverage["causal_windows"].values()), "DATA003_FULL_EARLY_SOURCE_QUALIFICATION")
    feature_headers = compatibility["boundary_packets"]
    for key, header_key in EARLY_HEADER_NAMES.items():
        _need(set(feature_headers[header_key]["inputs"]) == FEATURE_KEYS
              and feature_headers[header_key]["source_rows_sha256"] == selection[key]["source_rows_sha256"],
              "SIGNED_EARLIER_FEATURE_PACKET")
    initial = native["initial"]["initial_result"]["factory"]
    _need(initial["factory_state"]["state"] == FACTORY_SHA256, "EXACT_INITIAL_FACTORY_DIGEST")
    return {**native, "inputs": dict(inputs), "selection": selection, "snapshots": snapshots,
            "census": schedule["census"], "visit_bytes": visit_bytes,
            "source_axes": {"early": early_axes, "original": original_axes}, "early_feature_headers": feature_headers,
            "target_headers": {
                "earlier_price": early_result["price_archive"]["array_headers"],
                "earlier_state": early_result["whole_provider_state_archive"]["array_headers"],
                "train_truth": docs["price_fact_task_contract"]["array_headers"],
                "joint_train_truth": native["labels"]["array_headers"],
            },
            "initial_identity": {**{key: refs[key] for key in ("initial_plan", "initial_result", "initial_terminal")},
                                 "factory_state_sha256": FACTORY_SHA256}}


def _headers(arrays):
    return {key: {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": visits._digest(array)}
            for key, array in arrays.items()}


def _early_h1_masks(state, issue_ns):
    h1 = support.H1
    known = state["side_known"][:, h1]
    up = state["side_up"][:, h1]
    mature = state["mature"][:, h1]
    start = state["target_start_ns"][:, h1]
    close = state["validity_ns"][:, h1]
    present = state["target_present"][:, h1]
    observed = state["state_hlc_observed"][:, h1] & state["provider_hlc_observed"][:, h1]
    _need(np.array_equal(mature, present & (close < visits.TRAIN_UPPER_NS))
          and np.all(start[present] >= issue_ns[present])
          and np.all(close[present] - start[present] == 3_600_000_000_000)
          and not np.any(known & ~(mature & observed & state["activity_known"][:, h1] & state["activity"][:, h1])),
          "EARLIER_WHOLE_H1_CERTIFIED_SIDE")
    return known, up


def _verify_visit_support(price_known, known, up, visit):
    points, known_count, up_count = (int(mask.sum()) for mask in (price_known, known, up))
    _need(not np.any(up & ~known) and points == visit["price_known_points"]
          and 2 * points == visit["observed_denominator"] and known_count == visit["h1_known"]
          and up_count == visit["h1_UP"] and known_count - up_count == visit["h1_DOWN"]
          and visits._digest(price_known) == visit["price_known_sha256"]
          and visits._digest(known) == visit["h1_known_sha256"] and visits._digest(up) == visit["h1_up_sha256"],
          "EXACT_NATIVE_VISIT_TARGET_SUPPORT")


def _target_packet(prices, states, visit, *, original_labels=None):
    take = slice(visit["source_offset_start"], visit["source_offset_stop_exclusive"])
    truth = {key: array[take].copy() for key, array in prices.items()}
    price.require_price_fact_truth(truth, fold_upper_ns=visits.TRAIN_UPPER_NS)
    _need(len(truth["issue_ns"]) == visit["rows"]
          and all(visits._digest(truth[key]) == visit[key + "_sha256"] for key in visits.AXES), "EXACT_NATIVE_VISIT_AXES")
    state = {key: states["state__" + key][take] for key in support.joint.JOINT_STATE_KEYS}
    if original_labels is None:
        known, up = _early_h1_masks(state, truth["issue_ns"])
    else:
        state["target_observation_certificate_ref"] = original_labels["observation_certificate"]
        known, up = science.mechanics.h1.certified_h1_side(
            state, fold_upper_ns=visits.TRAIN_UPPER_NS, observation_contracts=original_labels["observation_contracts"])
    known, up = np.ascontiguousarray(known), np.ascontiguousarray(up)
    _verify_visit_support(truth["net_price_known"], known, up, visit)
    return {"price_truth": truth, "h1_known": known, "h1_up": up, "visit": dict(visit)}


def _load_segment(inputs, prepared, group, selected):
    feature_role, price_role, state_role = EARLY_ROLES if group == "early" else ORIGINAL_ROLES
    headers = prepared["target_headers"]
    prices = decode_selected(inputs[price_role], headers[price_role], tuple(price.PRICE_FACT_ARRAY_DTYPES))
    states = decode_selected(inputs[state_role], headers[state_role], support.MEMBERS)
    _need(all(np.array_equal(prices[key], states[key]) for key in visits.AXES)
          and np.array_equal(states["state__issue_ns"], prices["issue_ns"]), "EXACT_JOINED_TARGET_ARCHIVE_AXES")
    original_labels = prepared["labels"] if group == "original" else None
    packets = {key: _target_packet(prices, states, prepared["selection"][key], original_labels=original_labels)
               for key in selected}
    del prices, states
    provider = cache.load_snapshot(prepared["snapshots"][group])
    _need(provider.source_axes_sha256 == prepared["source_axes"][group], "EXACT_RUNTIME_PROVIDER_SOURCE_AXES")
    norm, binding = (prepared["docs"][key] for key in ("normalization", "input_binding"))
    if group == "original":
        _need(provider.input_binding(norm) == binding, "EXACT_RUNTIME_ORIGINAL_INPUT_BINDING")
    proofs = {}
    for key, packet in packets.items():
        target = packet["price_truth"]
        qualified = _qualify_provider_windows(provider, target["issue_ns"], target["source_rows"], norm)
        features = provider.gather(target["source_rows"], max_rows=len(target["source_rows"]))
        _need(set(features) == FEATURE_KEYS and qualified["input_ready_all"] is True, "NINE_ORIGINAL_FEATURE_PACKETS")
        raw_headers = _headers(features)
        if group == "early":
            _need(raw_headers == prepared["early_feature_headers"][EARLY_HEADER_NAMES[key]]["inputs"],
                  "EXACT_DATA003_BOUNDARY_FEATURE_BITS")
        packet["features"] = features
        proofs[key] = {"visit": packet["visit"], "features": raw_headers, "price_truth": _headers(target),
                       "causal_windows": qualified["causal_windows"], "provider_source_axes_sha256": provider.source_axes_sha256}
    return packets, proofs, (feature_role, price_role, state_role)


def load(inputs, prepared, *, selected=PACKETS):
    """Load named CPU packets after claim. Selection never opens an unused segment."""
    _need(inputs == prepared["inputs"] and isinstance(selected, (list, tuple)) and selected
          and tuple(selected) == tuple(key for key in PACKETS if key in selected), "EXACT_INPUTS_AND_PACKET_SELECTION")
    packets, measured, roles = {}, {}, []
    for group, choices in (("early", PACKETS[:2]), ("original", PACKETS[2:])):
        active = tuple(key for key in choices if key in selected)
        if active:
            gathered, proof, opened = _load_segment(inputs, prepared, group, active)
            packets.update(gathered)
            measured.update(proof)
            roles.extend(opened)
    return packets, {"packets": measured, "selected": list(selected), "archive_roles": roles,
                     "initial_identity": prepared["initial_identity"], "fit_calls": 0, "model_forwards": 0,
                     "normalization_fits": 0, "test_data_used": False}


def validate_visit(ctx, visit):
    """Check the scheduled local rows and target support before forwarding the visit."""
    start, stop, rows = (visit[key] for key in ("source_offset_start", "source_offset_stop_exclusive", "rows"))
    _need(type(start) is type(stop) is type(rows) is int and 0 <= start < stop <= ctx["rows"]
          and start == visit["segment_batch"] * visits.BATCH_ROWS and stop - start == rows <= visits.BATCH_ROWS,
          "EXACT_SCIENTIFIC_VISIT_OFFSETS")
    take = slice(start, stop)
    truth = ctx["price_truth"]
    _need(all(visits._digest(truth[key][take]) == visit[key + "_sha256"] for key in visits.AXES),
          "EXACT_NATIVE_VISIT_AXES")
    _verify_visit_support(truth["net_price_known"][take], ctx["h1_known"][take], ctx["h1_up"][take], visit)
    return np.arange(start, stop, dtype=np.int64)


def _planned_visits(census, arm):
    prefix, suffix = census["prefixes"][arm], census["shared_original_suffix"]
    _need(prefix["rows"] == visits.EARLY_ROWS and suffix["rows"] == visits.ORIGINAL_ROWS
          and prefix["visit_count"] == len(prefix["visits"]) == 1477 and prefix["tail_rows"] == 29
          and suffix["visit_count"] == len(suffix["visits"]) == 3694 and suffix["tail_rows"] == 22
          and prefix["price_updates"] == 1477 and suffix["price_updates"] == 3694
          and prefix["h1_updates"] == (1474 if arm == ARMS[0] else 1470) and suffix["h1_updates"] == 3680,
          "EXACT_SCIENTIFIC_ARM_SUPPORT")
    result = []
    for segment in (prefix, suffix):
        for local, visit in enumerate(segment["visits"]):
            start = local * visits.BATCH_ROWS
            stop = min(start + visits.BATCH_ROWS, segment["rows"])
            _need(visit["global_visit"] == len(result) and visit["segment_batch"] == local
                  and visit["source_offset_start"] == start and visit["source_offset_stop_exclusive"] == stop
                  and visit["rows"] == stop - start and visit["price_update"] is True
                  and visit["h1_update"] is (visit["h1_known"] > 0), "EXACT_SIGNED_SCIENTIFIC_VISIT_ORDER")
            result.append(visit)
    return result


def _read_early_train(inputs, prepared, *, retain_state=False):
    headers = prepared["target_headers"]
    prices = decode_selected(inputs["earlier_price"], headers["earlier_price"], tuple(price.PRICE_FACT_ARRAY_DTYPES))
    earlier_members = ("issue_ns", "target_start_ns", "validity_ns", "target_present", "mature", "activity_known",
                       "activity", "side_known", "side_up", "provider_hlc_observed", "state_hlc_observed")
    if retain_state:
        earlier_members += ("state_window_complete",)
    states = decode_selected(inputs["earlier_state"], headers["earlier_state"],
                             (*visits.AXES, *("state__" + key for key in earlier_members)))
    _need(all(np.array_equal(prices[key], states[key]) for key in visits.AXES)
          and np.array_equal(states["state__issue_ns"], prices["issue_ns"]), "EXACT_JOINED_EARLY_TRAIN_AXES")
    state = {key: states["state__" + key] for key in earlier_members}
    known, up = _early_h1_masks(state, prices["issue_ns"])
    target = {key: states[key] for key in visits.AXES}
    if retain_state:
        target["state_truth"] = state
    return target, prices, known, up


def _scientific_context(inputs, prepared, *, early, retain_early_state=False):
    group = "early" if early else "original"
    rows, axes = (visits.EARLY_ROWS, visits.EARLY_AXES) if early else (visits.ORIGINAL_ROWS, visits.ORIGINAL_AXES)
    if early:
        target, truth, known, up = _read_early_train(inputs, prepared, retain_state=retain_early_state)
    else:
        target, truth, known, up = science._load_train(inputs, prepared)
    issue, source = (truth[key] for key in visits.AXES)
    _need(all(truth[key].shape == (rows,) and visits._digest(truth[key]) == axes[key]
              and np.array_equal(truth[key], target[key]) for key in visits.AXES)
          and known.shape == up.shape == (rows,) and known.dtype == up.dtype == np.bool_
          and not np.any(up & ~known), "EXACT_SCIENTIFIC_TRAIN_TARGET_AXES")
    provider = cache.load_snapshot(prepared["snapshots"][group])
    _need(provider.source_axes_sha256 == prepared["source_axes"][group]
          and 0 <= source[0] <= source[-1] < len(provider.issue_ns)
          and np.array_equal(provider.source_row[source], source) and np.array_equal(provider.issue_ns[source], issue)
          and bool(provider.input_ready[source].all()), "EXACT_SCIENTIFIC_PROVIDER_AXES_AND_READINESS")
    docs = prepared["docs"]
    norm, binding = docs["normalization"], docs["input_binding"]
    qualify = _qualify_provider_windows if early else science.frozen._qualify_provider
    args = (norm,) if early else (norm, binding)
    # The full source proofs live in DATA003 and SCI002. Recheck the physical boundary packets.
    tail_start = rows - (rows % visits.BATCH_ROWS or visits.BATCH_ROWS)
    for take in (slice(0, visits.BATCH_ROWS), slice(tail_start, rows)):
        qualify(provider, issue[take], source[take], *args)
    known, up = np.ascontiguousarray(known), np.ascontiguousarray(up)
    known.flags.writeable = up.flags.writeable = False
    return {"rows": rows, "provider": provider, "target": target, "price_truth": truth, "h1_known": known, "h1_up": up,
            "input_binding": binding, "task": docs["task_contract"], "statistics": docs["fit_statistics"],
            "price_task": docs["price_fact_task_contract"], "price_statistics": docs["price_fact_fit_statistics"]}


def load_scientific(inputs, prepared, *, arm, retain_early_state=False):
    """Load one arm's segment contexts and signed visits for the frozen objective."""
    _need(inputs == prepared["inputs"] and arm in ARMS, "EXACT_SCIENTIFIC_INPUTS_AND_ARM")
    visit_bytes = prepared["visit_bytes"]
    _need(hashlib.sha256(visit_bytes).hexdigest() == VISITS["sha256"], "EXACT_VISITS_BYTES")
    census = json.loads(visit_bytes)["census"]
    all_visits = _planned_visits(census, arm)
    original = _scientific_context(inputs, prepared, early=False)
    earlier = arm == ARMS[0]
    prefix = _scientific_context(inputs, prepared, early=True, retain_early_state=retain_early_state) if earlier else original
    proof = {"arm": arm, "visit_schedule": VISITS, "visit_bytes": visit_bytes,
             "prefix_visits": census["prefix_visits"], "suffix_visits": census["suffix_visits"],
             "archive_roles": list(ARCHIVE_ROLES if earlier else ORIGINAL_ROLES),
             "source_axes_sha256": {"prefix": prefix["provider"].source_axes_sha256,
                                    "original": original["provider"].source_axes_sha256},
             "primary_score_support": census["primary_score_support"], "frozen_global_TRAIN_M": FROZEN_M,
             "frozen_original_rows_divisor": visits.ORIGINAL_ROWS, "fit_calls": 0, "model_forwards": 0,
             "normalization_fits": 0, "test_data_used": False}
    return prefix, original, all_visits, proof
