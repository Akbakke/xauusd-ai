"""Ten complete TRAIN calendar years, native technical inputs only. No forecast or fit."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import hashlib
import sys
import zipfile
from pathlib import Path
import numpy as np
from gx1.audit import native_m5_frozen_raw_input_prefix_v1 as raw
from gx1.audit import native_m5_early_train_axis_qualification_v1 as parity
from gx1.audit import native_m5_historical_path_gradient_v1 as diag
from gx1.audit import native_m5_h1_linear_host_v1 as boot
from gx1.contracts.immutable_event_authority_v1 import _publish_bytes

h, ref, read, need = diag.host, diag.ref, diag.read, diag.need
features, owner, source = raw.features, raw.cache_owner, raw.raw_owner
NAME = "M5_FIRST_PASSAGE_POST_HIT_DECADE_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT_NAME = "M5_FIRST_PASSAGE_POST_HIT_SHIFT_20261221_001"
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="32c311241afc04ea857476a57011d775ff8509981cbcb9cae543a849365b92b6",
)
ARCHIVE = "FEATURE_INPUTS.npz"
SNAPSHOT = "FEATURE_INPUTS.json"
YEARS = tuple(range(2015, 2025))
START = source.ns("2015-01-01T00:00:00+00:00")
END = source.ns("2025-01-01T00:00:00+00:00")
DAY = 288 * features.BAR_NS
ISSUE_END = END - DAY
ROWS = 708466
FIRST = 400926
PRIOR = 826029
STOP = FIRST + ROWS
EARLY = PRIOR - FIRST


def protocol():
    return dict(
        years=list(YEARS),
        schedule=[1, 3, 5, 10, 30],
        max_epochs=30,
        scope="Create a native M5 feature archive only. Earlier 2009-14 raw bars for history. 2015-24 TRAIN. Require full 24-hour maturity strictly before 2025. No decoded 2025 or later raw data. No external macro, GC, M1, new data, normalization, model, labels, or trades.",
        reference="The active immutable archive is a parity witness only. Read only overlapping decoded prefixes through the final eligible 2024 issue. Check every stored field, owner row and native window, including technical D1.",
        comparison="Keep the original +5 to +60 post-hit objective and all genuine inputs. Test additional years against a recent-only control on the same later issues, holding preprocessing scope causal, seed, architecture, optimizer, effective batch, scoring and checkpoint schedule fixed. Report both data passes and optimizer updates. No tuning on the 48 diagnostic pairs.",
        eligibility="Qualify labels, starting states and earlier-only normalization independently before training. Validate in order on 2022, 2023, 2024 with fresh prefix statistics. Reused DEV 2025 and H1 2026 remain outside TRAIN. First epoch before any escalation. Freeze score and overfit gates before each separately qualified stage. Never infer edge from TRAIN.",
        limitation="Input coverage and bit parity cannot establish target support, learned skill, current edge or scale authorization.",
    )


def source_prefix(raw_plan, manifest):
    spec = raw_plan["source_spec"]
    parts = spec["parts"][: YEARS[-1] - 2009 + 1]
    need(
        spec["cutoff_ns"] == source.SEALED_TEST_START_NS
        and END < spec["cutoff_ns"]
        and [Path(x["path"]).parent.name for x in parts]
        == [f"year={i}" for i in range(2009, 2025)],
        "DECADE_SOURCE_YEARS",
    )
    groups = {}
    offset = 0
    annual = {}
    for year, part in enumerate(parts, 2009):
        key = f"year={year}"
        metadata = raw_plan["source_metadata"][part["path"]]
        census = metadata["selected_groups"]
        count = manifest["year_rows"][key]
        bounds = manifest["year_time_bounds"][key]
        need(
            part["sha256"] == manifest["year_sha256"][key]
            and part["row_groups"]
            == list(range(metadata["total_row_groups"]))
            == [z["index"] for z in census]
            and sum(z["rows"] for z in census) == metadata["total_rows"] == count
            and source.ns(bounds["time_min_utc"]) == census[0]["first_bar_ns"]
            and source.ns(bounds["time_max_utc"]) == census[-1]["last_bar_ns"]
            and all(
                z["first_bar_ns"] <= z["last_bar_ns"] < END - features.BAR_NS
                for z in census
            )
            and source.stamp(part["path"]) == metadata["stat"],
            "DECADE_SOURCE_METADATA",
        )
        if year in YEARS:
            annual[str(year)] = dict(
                first=offset, stop=min(STOP, offset + count), raw=count
            )
        groups[part["path"]] = metadata
        offset += count
    need(
        offset == 1109657
        and annual["2015"]["first"] == FIRST
        and annual["2021"]["first"] == PRIOR
        and sum(v["stop"] - v["first"] for v in annual.values()) == ROWS,
        "DECADE_ROWS",
    )
    return dict(manifest=spec["manifest"], parts=parts, cutoff_ns=END), groups, annual


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_shift"]
    t = read(PARENT)
    prev = read(t["plan"])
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
        and not goal["direction_program"]["launch_authority"]
        and not goal["direction_program"]["regime_robustness"]["scale_authority"],
        "DECADE_QUALIFICATION",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == ev["terminal"] == PARENT
        and t["plan"] == ev["plan"] == lane["plan"]
        and t["result"] == lane["result"] == ev["result"]
        and t["result"]["sha256"]
        == "d589926eb9720460d27d6d1c9f7b8080d999060d412c7ca3162fd9aa87efc1ed"
        and lane["final_archive"] == ev["final_archive"]
        and lane["final_archive"]["sha256"]
        == "3c906bbe1b40ee0d48fe8eaccacb02e0f912424aa8bbcbe5db040d8dd99d0d36"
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
        "DECADE_PARENT",
    )
    diag.context.archive_verified(
        lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME
    )
    rawplan, raw_result, rt = raw._completed(
        raw.RAW_PLAN, raw.RAW_RESULT, raw.RAW_TERMINAL
    )
    cache, cache_result, ct = raw._completed(
        raw.CACHE_PLAN, raw.CACHE_RESULT, raw.CACHE_TERMINAL
    )
    overlay, projected, ot = raw._completed(
        raw.OVERLAY_PLAN, raw.OVERLAY_RESULT, raw.OVERLAY_TERMINAL
    )
    meta = cache["metadata"]
    witness = read(raw.FEATURE_SNAPSHOT)
    sm = witness["surfaces_metadata"]
    reuse = meta["parameter_reuse"]
    components = meta["parameter_inputs"]
    need(
        raw_result["source_spec"] == rawplan["source_spec"]
        and all(
            x["source_unchanged"] and not x["test_data_used"]
            for x in (raw_result, rt, cache_result, ct)
        )
        and not overlay["TEST_used"]
        and not projected["TEST_used"]
        and ot["exit_code"] == 0
        and prefix_identity(sm, rawplan, meta)
        and sm["source_binding"] == cache_result["report"]["source_binding"]
        and prev["snapshot"] == raw.FEATURE_SNAPSHOT == projected["report"]["snapshot"]
        and witness["archive"] == raw.FEATURE_ARCHIVE == projected["report"]["archive"]
        and components["native_source_plan"] == raw.RAW_PLAN
        and reuse["parameter_fits"] == 0
        and sm["provider_contract"]
        == features.native_m5_feature_provider_contract(technical_only=True),
        "DECADE_TECHNICAL",
    )
    manifest = source.source_manifest(rawplan["source_spec"]["manifest"])
    spec, metadata, annual = source_prefix(rawplan, manifest)
    for year, x in prev["axes"].items():
        need(
            (x["first_source_row"], x["last_source_row"] + 1)
            == (annual[year]["first"], annual[year]["stop"]),
            "DECADE_PRIOR_AXIS",
        )
    refs = [
        raw.RAW_PLAN,
        raw.RAW_RESULT,
        raw.RAW_TERMINAL,
        raw.CACHE_PLAN,
        raw.CACHE_RESULT,
        raw.CACHE_TERMINAL,
        raw.OVERLAY_PLAN,
        raw.OVERLAY_RESULT,
        raw.OVERLAY_TERMINAL,
        raw.FEATURE_SNAPSHOT,
        spec["manifest"],
        *components.values(),
        *reuse["parameter_dependencies"].values(),
    ]
    need(
        all(h.typed(z).suffix == ".json" and ref(h.typed(z)) == z for z in refs),
        "DECADE_REFERENCES",
    )
    inputs = {
        Path(x["path"]).parent.name: dict(path=x["path"], sha256=x["sha256"])
        for x in spec["parts"]
    }
    inputs["witness"] = raw.FEATURE_ARCHIVE
    need(
        len(inputs) == 17 and all(h.typed(x).is_file() for x in inputs.values()),
        "DECADE_INPUTS",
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
        evidence=list({v["path"]: v for v in refs}.values()),
        expected_boot=read(q["host_observation"])["boot"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[ARCHIVE],
        years=list(YEARS),
        feature_source_spec=spec,
        feature_source_metadata=metadata,
        annual=annual,
        prior_axes=prev["axes"],
        parameter_inputs=components,
        parameter_reuse=reuse,
        geometry=meta["geometry"],
        issue_start_ns=START,
        issue_end_ns=ISSUE_END,
        maximum_invocations=1,
        training_authorized=False,
        TEST_authorized=False,
        dev_scored=False,
        optimizer_updates=0,
        model_forwards=0,
        selection=False,
    )


def prefix_identity(sm, rawplan, meta):
    s = rawplan["source_spec"]
    return (
        sm["source_binding"]["source_spec"]
        == {k: s[k] for k in ("manifest", "parts", "cutoff_ns")}
        and sm["parameter_available_ns"] < START
        and sm["registry_contract_sha256"]
        == meta["parameter_reuse"]["registry_contract_sha256"]
        and sm["squeeze_binding"] == meta["parameter_reuse"]["squeeze_binding"]
        and sm["axes"]["issue_end_ns"] == s["cutoff_ns"]
    )


def overlap(provider, saved):
    """Compare decoded TRAIN prefixes only. Reconstruct the witness's own retained windows."""
    s = provider.surfaces
    need(
        all(
            s[k] == saved["surfaces_metadata"][k]
            for k in ("provider_contract", "field_lineage")
        ),
        "DECADE_LINEAGE",
    )
    issues = s["retained_issue_rows"][EARLY:]
    loc = provider.retained_source_rows
    pos = np.flatnonzero(loc >= PRIOR - features.MODEL_NATIVE_SEQ_LEN + 1)
    need(
        len(issues) == STOP - PRIOR
        and len(pos) == len(issues) + features.MODEL_NATIVE_SEQ_LEN - 1,
        "DECADE_OVERLAP_AXIS",
    )
    path = raw.FEATURE_ARCHIVE["path"]
    before = source.stamp(path)
    compared = {}
    with open(path, "rb") as stream, zipfile.ZipFile(stream) as archive:
        need(
            parity._archive_sha(stream) == raw.FEATURE_ARCHIVE["sha256"]
            and len(archive.namelist()) == 27
            and set(archive.namelist()) == {k + ".npy" for k in parity.ARRAYS},
            "DECADE_ARCHIVE",
        )

        def compare(key, value, take=None):
            count = len(value) if take is None else len(take)
            compared[key] = parity._compare_prefix(
                archive, saved["arrays"][key], key, count, value, take
            )

        compare("bar_start_ns", provider.bar_start_ns)
        compare("retained_source_rows", loc, pos)
        compare("retained_issue_rows", issues)
        for key in parity.LOCAL_ARRAYS:
            compare(key, s[key], pos)
        for tf in features.TIMEFRAMES:
            attrs = s["multi_tf_sources"][tf].attrs
            tails = provider.tf_tails[tf][issues]
            first = min(
                int(tails[0]) - features.WINDOWS[tf] + 1,
                int(provider.tf_tails[tf][loc[pos[0]]]),
            )
            need(
                0 <= first <= tails[0] and tails[-1] < len(attrs["ts_int64"]),
                "DECADE_TF_RANGE",
            )
            take = np.arange(first, tails[-1] + 1, dtype=np.int64)
            for key in parity.TF_ARRAYS:
                compare(f"tf_{tf}_{key}", attrs[key], take)
            recovered = (
                np.searchsorted(
                    attrs["ts_int64"][take],
                    provider.issue_ns[issues]
                    - int(features.htf.MULTI_TF_SHIFT[tf].value),
                    side="right",
                )
                - 1
            )
            need(np.array_equal(recovered + first, tails), "DECADE_CLOSED_TAILS:" + tf)
        need(
            parity._archive_sha(stream) == raw.FEATURE_ARCHIVE["sha256"]
            and source.stamp(path) == before,
            "DECADE_WITNESS_BOOKEND",
        )
    need(set(compared) == set(parity.ARRAYS), "DECADE_INVENTORY")
    return compared


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def year_axis(year, rows, issues):
    need(
        rows.dtype == issues.dtype == np.int64
        and rows.ndim == 1
        and len(rows) > 0
        and rows.shape == issues.shape
        and np.all(np.diff(rows) == 1)
        and np.all(np.diff(issues) > 0)
        and source.ns(f"{year}-01-01T00:00:00+00:00")
        <= issues[0]
        <= issues[-1]
        < source.ns(f"{int(year) + 1}-01-01T00:00:00+00:00")
        and issues[-1] + DAY < END,
        "DECADE_YEAR:" + year,
    )
    return dict(
        first_issue_ns=int(issues[0]),
        last_issue_ns=int(issues[-1]),
        last_target_maturity_ns=int(issues[-1]) + DAY,
        rows=len(rows),
        first_source_row=int(rows[0]),
        last_source_row=int(rows[-1]),
        issue_ns_sha256=digest(issues),
        source_rows_sha256=digest(rows),
    )


def validate(provider, p):
    s = provider.surfaces
    rows = np.arange(FIRST, STOP, dtype=np.int64)
    need(
        np.array_equal(s["retained_issue_rows"], rows)
        and np.all(provider.input_ready[rows])
        and provider.issue_ns[STOP - 1] < ISSUE_END <= provider.issue_ns[STOP]
        and s["parameter_available_ns"] < START
        and len(provider.profile["local_specialists"]) == 8
        and len(provider.profile["native_xau_d1_context_fields"]) == 4
        and s["d1_technical_binding"]["all4_observed_rows"]
        == len(provider.retained_source_rows),
        "DECADE_READINESS",
    )
    axes = {}
    sample = []
    for year, a in sorted(p["annual"].items()):
        ids = np.arange(a["first"], a["stop"], dtype=np.int64)
        axes[year] = year_axis(year, ids, provider.issue_ns[ids])
        sample.extend([ids[0], ids[len(ids) // 2], ids[-1]])
    need(
        {k: axes[k] for k in p["prior_axes"]} == p["prior_axes"]
        and sum(x["rows"] for x in axes.values()) == ROWS,
        "DECADE_PRIOR_ISSUES",
    )
    ids = np.array(sample, dtype=np.int64)
    batch = provider.gather(ids, max_rows=30)
    need(np.array_equal(batch["seq_x"][:, -1], batch["snap_x"]), "DECADE_LAST_LOCAL")
    for tf in features.TIMEFRAMES:
        tails = provider.tf_tails[tf][rows]
        closed = provider.tf_times[tf] + int(features.htf.MULTI_TF_SHIFT[tf].value)
        need(
            np.all(tails >= features.WINDOWS[tf] - 1)
            and np.array_equal(
                np.searchsorted(closed, provider.issue_ns[rows], side="right") - 1,
                tails,
            )
            and np.array_equal(
                batch["seq_" + tf.lower()][:, -1],
                provider.tf_values[tf][provider.tf_tails[tf][ids]],
            ),
            "DECADE_CLOCK:" + tf,
        )
    return axes


def publish(name, value):
    if name == ARCHIVE:
        need(type(value) is bytes, "DECADE_ARCHIVE_TYPE")
        _publish_bytes(ROOT / name, value)
        return dict(path=str(ROOT / name), sha256=hashlib.sha256(value).hexdigest())
    need(name == SNAPSHOT, "DECADE_OUTPUT")
    return h.publish(ROOT / name, value)


def check_result(r, p):
    h.typed(r["snapshot"], ROOT / SNAPSHOT)
    snap = read(r["snapshot"])
    h.typed(snap["archive"], ROOT / ARCHIVE)
    need(
        snap["archive"] == r["archive"]
        and snap["reload_all_arrays_dtype_shape_equal_nan_and_bytes_sha256"]
        and set(snap["arrays"]) == set(r["overlap"]) == set(parity.ARRAYS)
        and snap["arrays"]["retained_issue_rows"]["shape"] == [ROWS]
        and r["overlap"]["retained_issue_rows"]["rows"] == STOP - PRIOR
        and snap["surfaces_metadata"]["source_binding"]["source_spec"]
        == p["feature_source_spec"]
        and snap["surfaces_metadata"]["provider_contract"]
        == features.native_m5_feature_provider_contract(technical_only=True)
        and snap["optimizer_steps"]
        == snap["model_forwards"]
        == r["optimizer_updates"]
        == r["model_forwards"]
        == 0
        and not any(
            (
                snap["raw_history_prices_stored"],
                r["training_authorized"],
                r["test_data_used"],
                r["dev_scored"],
                r["selection"],
                r["scaling_authorized"],
            )
        )
        and r["rows"] == ROWS
        and set(r["axes"]) == set(p["annual"])
        and all(r["axes"][yr] == a for yr, a in p["prior_axes"].items())
        and all(
            r["axes"][yr]["rows"] == a["stop"] - a["first"]
            for yr, a in p["annual"].items()
        ),
        "DECADE_RESULT",
    )


def measure(p, guard):
    spec = p["feature_source_spec"]
    guard["active_inputs"] = [q["path"] for q in spec["parts"]]
    check = dict(source_spec=spec, source_metadata=p["feature_source_metadata"])
    source.checked_inputs(check)
    need(
        all(
            source.part_metadata(q) == check["source_metadata"][q["path"]]
            for q in spec["parts"]
        ),
        "DECADE_PARQUET",
    )
    params, registry = owner.parameter_artifact_metadata(
        p["parameter_inputs"], p["geometry"]
    )
    need(params == p["parameter_reuse"], "DECADE_PARAMS")
    sq = params["squeeze_manifest"]
    squeeze = raw.load_volatility_squeeze_artifact_manifest(
        Path(sq["path"]), expected_sha256=sq["sha256"], clocks=features.TIMEFRAMES
    )
    native = owner.read_feature_source(p)
    source.checked_inputs(check)
    guard["active_inputs"] = []
    need(
        tuple(native.columns) == features.RAW_COLUMNS
        and len(native) == 1109657
        and native.index.asi8[0] == source.ISSUE_START_NS
        and native.index.asi8[-1] < END - features.BAR_NS,
        "DECADE_NATIVE",
    )
    binding = features.bind_native_m5_feature_source(
        native, native_m5_manifest=spec["manifest"], source_spec=spec
    )
    print("DECADE_RAW_CHECKED", len(native), flush=True)
    surfaces = features.build_native_m5_feature_surfaces(
        native,
        source_binding=binding,
        v29_registry_constants=registry,
        volatility_squeeze_artifacts=squeeze,
        issue_start_ns=START,
        issue_end_ns=ISSUE_END,
        technical_only=True,
    )
    del native, registry, squeeze
    provider = features.NativeM5FeatureProvider(surfaces)
    axes = validate(provider, p)
    print("DECADE_INPUTS_READY", ROWS, flush=True)
    guard["active_inputs"] = [raw.FEATURE_ARCHIVE["path"]]
    witness = overlap(provider, read(raw.FEATURE_SNAPSHOT))
    guard["active_inputs"] = []
    print("DECADE_OVERLAP_EXACT", STOP - PRIOR, len(witness), flush=True)
    snap = owner.publish_feature_snapshot(provider, publish_artifact=publish)
    r = dict(
        rows=ROWS,
        axes=axes,
        overlap=witness,
        windows=dict(features.WINDOWS),
        specialist_families=list(provider.profile["local_specialists"]),
        d1_context=surfaces["d1_technical_binding"],
        snapshot=snap,
        archive=read(snap)["archive"],
        gather_checks=30,
        training_authorized=False,
        test_data_used=False,
        dev_scored=False,
        selection=False,
        scaling_authorized=False,
        optimizer_updates=0,
        model_forwards=0,
    )
    check_result(r, p)
    need(
        set(guard["physical_payload_opens"])
        == {x["path"] for x in p["inputs"].values()} | {str(ROOT / ARCHIVE)}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "DECADE_BOOKEND",
    )
    return r


def main():
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "DECADE_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "DECADE_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)


if __name__ == "__main__":
    main()
