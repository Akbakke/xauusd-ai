"""Read-only source and transfer evidence for the two unresolved upper timeframes."""

from gx1.audit import native_m5_d1_provider_support_v1 as provider
from gx1.audit import native_m5_five_tf_direction_links_v1 as links
from gx1.audit import native_m5_five_tf_probability_model_v1 as model
from gx1.audit import native_m5_h4_transfer_review_v1 as h4

SOURCES = (
    "gx1/audit/native_m5_d1_h4_observability_v1.py",
    "gx1/audit/native_m5_d1_provider_support_v1.py",
    "gx1/audit/native_m5_h4_transfer_review_v1.py",
    "gx1/contracts/native_future_state_provider_hlc_v1.py",
)


def train_target_inputs():
    return links.data.input_refs()


def provider_d1_inputs():
    return provider.provider_d1_inputs()


def validate_diagnostic_inputs(plan, fit_result, later_result):
    require_inputs = (plan["train_target_inputs"] == train_target_inputs()
                      and plan["provider_d1_inputs"] == provider_d1_inputs())
    if not require_inputs or later_result["test_data_used"] is not False:
        raise ValueError("D1_H4_OBSERVABILITY_INPUTS")
    model.frozen_later_tables(fit_result)
    cert, _ = links.data.validate_input_metadata(plan["train_target_inputs"])
    provider_meta = {role: provider.validate_provider_d1_inputs(refs, role)
                     for role, refs in plan["provider_d1_inputs"].items()}
    return cert, provider_meta


def diagnostic_payloads(plan):
    refs = {"train_targets": plan["train_target_inputs"]["direction_path_target_arrays"]}
    refs.update({"provider_" + role: values["arrays"] for role, values in plan["provider_d1_inputs"].items()})
    return refs


def evaluate(plan, metadata, later_arrays, fit_result, later_result):
    cert, provider_meta = metadata
    earlier = links.load_five_tf_data(plan["train_target_inputs"], cert)
    h4_result = h4.review_h4(earlier, later_arrays, fit_result, later_result)
    paired_providers = {}
    for role, arrays in (("TRAIN", earlier), ("DEV", later_arrays)):
        provider_truth = provider.load_provider_d1(plan["provider_d1_inputs"][role], role, provider_meta[role])
        paired_providers[role] = provider.compare_provider_d1(role, arrays, provider_truth)
    return {
        "schema_version": "gx1_d1_h4_observability_review_v1",
        "H4_transfer": h4_result,
        "paired_D1_truth": paired_providers,
        "calendar_historical_daily_closure_authorized": False,
        "fit_calls": 0,
        "test_data_used": False,
    }
