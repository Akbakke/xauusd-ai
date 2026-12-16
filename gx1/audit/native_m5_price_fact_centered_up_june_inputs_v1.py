"""Prebound archives for the completed centered-UP contrast on reused June DEV."""

from pathlib import Path

from gx1.audit import native_m5_price_fact_order_host_v1 as host

SCI = "M5_PRICE_FACT_AUX0_CENTERED_UP_SCI_20261215_001"
ORIGINAL = "M5_PRICE_FACT_AUX0_MATCHED_DEV_20261212_002"
PERSISTENCE = "M5_PRICE_FACT_AUX0_PERSISTENCE_JUNE_DEV_20261215_001"
CAPTURE = "M5_PRICE_FACT_AUX0_CENTERED_UP_JUNE_CAPTURE_20261216_001"
SCORE = "M5_PRICE_FACT_AUX0_CENTERED_UP_JUNE_SCORE_20261216_001"
ROWS, BATCH = 6024, 96
LEADS = (5, 15, 60, 240, 1440)


def pin(name, digest):
    return {"path": str(host.EVIDENCE / name), "sha256": digest}


SCIENCE = {
    "plan": pin(SCI + "_PLAN.json", "33aed80f1add01c4613d2d50063cb0d3c4be53e8a3cc0842bd8dca3832626537"),
    "terminal": pin(SCI + "/TERMINAL.json", "af6a9977670b89fcc5032dc6f1b01b7b49d48066254d63901223b551199ae16c"),
    "final": pin(SCI + "_FINAL.receipt.json", "4980d3a5de2029827b40d1013038a981621520599fa7164a536a67f85dfa83a2"),
}
MATCHED = {
    "terminal": pin(ORIGINAL + "/TERMINAL.json", "1f8cee2ec2479689aa7afdf460d3faddb3235838cdc083d78949201d363fab42"),
    "result": pin(ORIGINAL + "/RESULT.json", "477d6baa1bfe5e31956aeb2aa00bba574b4c87a7eb942bbe0805390b1a8d2278"),
    "final": pin(ORIGINAL + "_FINAL_RECEIPT.json", "325cf54a7cf029b756778d562a3cc929e9181ad480196658f0100b1b9a3c71a5"),
    "manifest": pin(ORIGINAL + "_FINAL_MANIFEST.json", "84f4c214ffe14ebbf89d48814c497244221df77bcb8f846473c5bc61aae24b5f"),
}
PERSISTENCE_REFS = {
    "terminal": pin(PERSISTENCE + "/TERMINAL.json", "9817508233139cb749a40e0674ff95de06bf176c5d1ab2e023ff0189c01e52c8"),
    "final": pin(PERSISTENCE + "_FINAL.receipt.json", "581d29e195baa8bf95fbb9e99b2f2ce190e249b9b0e0d607ee617e28d3d73665"),
    "forecast": pin(PERSISTENCE + "/FORECAST.json", "7b10086e10c3b1c071f45efabf5c7acf922601a6f6e02c778f8de150df788d0a"),
}


def need(condition, why):
    if not condition:
        raise ValueError("CENTERED_UP_JUNE_" + why)


def manifest_members(packet, key):
    rows = packet[key]
    members = {row["path"]: row["sha256"] for row in rows}
    need(len(members) == len(rows), "UNIQUE_ARCHIVE_MEMBER")
    return members


def members_include(members, *refs):
    need(all(members.get(ref["path"]) == ref["sha256"] for ref in refs), "AUTHENTIC_ARCHIVED_MEMBERS")


def complete_archive(term_ref, final_ref, name):
    terminal = host.read(term_ref, host.EVIDENCE / name / "TERMINAL.json")
    final = host.read(final_ref, host.EVIDENCE / (name + "_FINAL.receipt.json"))
    manifest = host.read(final["manifest"], host.EVIDENCE / (name + "_FINAL.manifest.json"))
    members = manifest_members(manifest, "members")
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0 and terminal["source_unchanged"] is True
         and terminal["test_data_used"] is False and final["plan"] == manifest["plan"] == terminal["plan"]
         and final["name"] == manifest["name"] == name and final["label"] == manifest["label"] == "FINAL"
         and final["independent_member_readback"] is final["fsync_file_and_parent"] is True
         and final["storage_scope"] == "local_3090" and final["members_verified"] == len(members),
         "SEALED_COMPLETE_PARENT")
    members_include(members, term_ref, terminal["plan"], terminal["claim"], terminal["result"])
    return terminal, members, final["manifest"]


def original():
    term = host.read(MATCHED["terminal"])
    result = host.read(MATCHED["result"])
    final = host.read(MATCHED["final"])
    manifest = host.read(MATCHED["manifest"])
    members = manifest_members(manifest, "files")
    need(term["status"] == "COMPLETE" and term["exit_code"] == 0 and term["source_unchanged"] is True
         and term["test_data_used"] is result["test_data_used"] is False and term["result"] == MATCHED["result"]
         and result["rows"] == ROWS and result["plan"] == term["plan"] and result["claim"] == term["claim"]
         and final["plan"] == manifest["plan"] and final["manifest_sha256"] == MATCHED["manifest"]["sha256"]
         and final["run_id"] == manifest["run_id"] == ORIGINAL
         and final["label"] == manifest["label"] == "FINAL" and final["storage_scope"] == "local_3090"
         and final["independent_member_readback"] is final["fsync"] is True
         and final["members_verified"] == len(members), "EXACT_REUSED_JUNE_REFERENCE")
    pred = result["matched_ablation"]["prediction"]
    members_include(members, MATCHED["terminal"], MATCHED["result"], result["claim"], pred["arrays"], result["target_arrays"],
                    result["target_certificate"])
    return result, pred


def capture_inputs():
    parent = host.read(SCIENCE["plan"])
    term, members, manifest_ref = complete_archive(SCIENCE["terminal"], SCIENCE["final"], SCI)
    ref = pin(SCI + "/FINAL003694_RECEIPT.json", "7af0b44a63bb8f538ea6f288198ae36834e550c265d628bf68fd4039a91383d1")
    receipt = host.read(ref)
    previous, pred = original()
    reference_plan = host.read(previous["plan"])
    need(term["plan"] == receipt["plan"] == SCIENCE["plan"] and receipt["cursor"] == 3694
         and parent["name"] == SCI and parent["limits"]["optimizer_updates"] == 3694
         and parent["inputs"]["feature_archive"] == reference_plan["inputs"]["feature_archive"]
         and parent["inputs"]["normalization"] == reference_plan["inputs"]["normalization"],
         "SCIENTIFIC_PARENT_AND_MATCHED_FEATURES")
    members_include(members, receipt["checkpoint"], ref)
    inputs = {"scientific_plan": SCIENCE["plan"], "scientific_terminal": SCIENCE["terminal"],
              "scientific_result": term["result"], "checkpoint_receipt": ref, "checkpoint": receipt["checkpoint"],
              "feature_archive": parent["inputs"]["feature_archive"],
              "reference_june_result": MATCHED["result"], "june_axis": pred["arrays"]}
    parents = [*SCIENCE.values(), manifest_ref, ref, *MATCHED.values(), previous["plan"]]
    return inputs, list({ref["path"]: ref for ref in parents}.values()), parent["metadata"]["runtime"]




def score_bindings(capture_terminal, capture_final):
    terminal, members, manifest = complete_archive(capture_terminal, capture_final, CAPTURE)
    produced = host.read(terminal["result"])
    capture = produced["capture"]
    need(produced["plan"] == terminal["plan"] and produced["claim"] == terminal["claim"]
         and produced["test_data_used"] is False and produced["measured"]["rows"] == ROWS
         and produced["measured"]["june_outcome_arrays_decoded"] == 0, "FROZEN_BEFORE_OUTCOME")
    members_include(members, capture["arrays"])
    previous, prediction = original()
    certificate = host.read(previous["target_certificate"])
    pterm, pmembers, pmanifest = complete_archive(PERSISTENCE_REFS["terminal"], PERSISTENCE_REFS["final"], PERSISTENCE)
    pplan = host.read(pterm["plan"])
    presult = host.read(pterm["result"])
    forecast = host.read(PERSISTENCE_REFS["forecast"])
    members_include(pmembers, PERSISTENCE_REFS["forecast"])
    plan = host.read(previous["plan"])
    need(certificate["rows"] == ROWS and certificate["population_role"] == "DEV_JUNE2026"
         and certificate["TEST_rows"] == 0 and certificate["UNKNOWN_preserved"] is True
         and certificate["target_arrays"] == previous["target_arrays"]
         and presult["plan"] == forecast["plan"] == pterm["plan"] and presult["forecast"] == PERSISTENCE_REFS["forecast"]
         and forecast["june_outcome_rows_read"] == 0 and tuple(forecast["lead_minutes"]) == LEADS
         and pplan["inputs"]["june_original"] == prediction["arrays"]
         and pplan["inputs"]["june_truth"] == previous["target_arrays"], "EXACT_PAIRED_FROZEN_REFERENCES")
    metadata = {
        "candidate_headers": capture["array_headers"], "reference_headers": prediction["array_headers"],
        "truth_headers": certificate["array_headers"], "candidate_capture": terminal["result"],
        "price_statistics": plan["inputs"]["price_fact_fit_statistics"],
        "direction_statistics": plan["inputs"]["direction_path_fit_statistics"],
        "persistence_forecast": PERSISTENCE_REFS["forecast"], "persistence_result": pterm["result"],
        "persistence_plan": pterm["plan"],
    }
    parents = [capture_terminal, capture_final, manifest, terminal["result"], previous["target_certificate"],
               *MATCHED.values(), previous["plan"], *PERSISTENCE_REFS.values(), pmanifest, pterm["result"], pterm["plan"],
               metadata["price_statistics"], metadata["direction_statistics"]]
    return {"candidate": capture["arrays"], "sci005": prediction["arrays"], "truth": previous["target_arrays"]}, metadata, parents


def score_work(inputs, metadata, guard):
    import numpy as np

    from gx1.audit import native_m5_full_direction_study_v1 as npz
    from gx1.audit import native_m5_price_fact_centered_up_june_scores_v1 as scores
    from gx1.audit import native_m5_price_fact_frozen_eval_v1 as frozen

    forecast_keys = ("candidate", "sci005")
    allowed = {inputs[key]["path"] for key in forecast_keys}
    guard["active_inputs"] = sorted(allowed)
    candidate, original = (npz.decode_npz(inputs[key], metadata[header_key])
                           for key, header_key in zip(forecast_keys, ("candidate_headers", "reference_headers"), strict=True))
    need(set(guard["physical_payload_opens"]) == allowed and not guard["denied_attempts"]
         and all(np.array_equal(candidate[k], original[k]) for k in ("issue_ns", "source_rows")), "FORECAST_BITS_BEFORE_TRUTH")
    causal = host.read(metadata["persistence_forecast"])
    persistence = np.asarray(causal["up_logit_float32"], dtype=np.float32)
    need(persistence.shape == (ROWS, len(LEADS)) and frozen.digest(persistence) == causal["up_logit_sha256"],
         "SEALED_CAUSAL_PERSISTENCE_VALUES")
    guard["active_inputs"] = [inputs["truth"]["path"]]
    truth = npz.decode_npz(inputs["truth"], metadata["truth_headers"])
    report = scores.score(candidate, original, truth, fit_statistics=host.read(metadata["price_statistics"]),
                          direction_fit_statistics=host.read(metadata["direction_statistics"]),
                          persistence_up_logit=persistence)
    replay = report["price_ternary"]["five_lead_reference_replay"]
    old = host.read(metadata["persistence_plan"])["metadata"]["reference_readout"]["arms"]
    old_result = host.read(metadata["persistence_result"])
    need(replay["sci005"] == old["original"] and replay["train_prior"] == old["full_train_prior"]
         and replay["persistence_same_sci005_nonzero"] == old_result["persistence"], "EXACT_ARCHIVED_BASELINES")
    return {**report, "historical_reference_replay_exact": True}
