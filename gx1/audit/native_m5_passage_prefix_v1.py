"""Freeze pre-2024 TRAIN input moments and observed risk counts without opening any model."""

import hashlib
import json

from gx1.contracts.native_m5_direction_io_firewall_v1 import (
    install_native_m5_direction_io_firewall,
)

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import numpy as np
import torch

from gx1.audit import native_m5_first_passage_sequence_v1 as seq
from gx1.audit import native_m5_passage_prehistory_v1 as previous

a, base, session = seq.audit, seq.base, previous.session
need, read, host = a.need, a.read, a.host
NAME = "M5_FIRST_PASSAGE_PREFIX_20261220_001"
PARENT = dict(
    path=str(host.EVIDENCE / previous.NAME / "TERMINAL.json"),
    sha256="a020afa4007b8b22ffb89ef16ae00e9ab94001df0a60b9caf74897a29fa79706",
)
CHRONO = "M5_HISTORICAL_PATH_CHRONO_CALIBRATION_20261218_002"
YEARS = (2021, 2022, 2023)
CUTOFF = base.year_bounds(2024)[0]
OUTPUT = "PREFIX_NORMALIZATION.npz"


def digest(values):
    return hashlib.sha256(memoryview(values).cast("B")).hexdigest()


def axis_rows(axis, year):
    """Only this archive has consecutive source rows. Never infer uninterrupted time."""
    lo, hi, _ = base.year_bounds(year)
    need(
        year in YEARS
        and 0 < axis["rows"] == axis["last_source_row"] - axis["first_source_row"] + 1
        and axis["first_source_row"] >= 0
        and lo <= axis["first_issue_ns"] <= axis["last_issue_ns"] < hi
        and axis["last_issue_ns"] + base.H * base.BAR
        == axis["last_target_maturity_ns"]
        < CUTOFF,
        "MATURE_PREFIX",
    )
    rows = np.arange(
        axis["first_source_row"], axis["last_source_row"] + 1, dtype=np.int64
    )
    need(digest(rows) == axis["source_rows_sha256"], "PREFIX_SOURCE_ROWS")
    return rows


def population(data, original, control):
    axes, ledger = {}, torch.zeros((base.H - 1, 4), dtype=torch.int64)
    for year in YEARS:
        k = str(year)
        cohort = data["years"][k]
        axis = axes[k] = cohort["axis"]
        axis_rows(axis, year)
        source = original["train"][k]["source"]
        header = cohort["archive"]["array_headers"]
        labels = original["outputs"][f"PASSAGE_{k}.npz"]["array_headers"]
        frozen = original["initial"]["years"][k]
        reported = control["years"][k]["control"]
        need(
            cohort["bounds"] == list(base.year_bounds(year))
            and source["compact_bit_exact"]
            and source["shared_axis"] == axis
            and all(
                header[f]
                == labels[f]
                == dict(dtype="<i8", shape=[axis["rows"]], sha256=axis[f + "_sha256"])
                for f in ("issue_ns", "source_rows")
            )
            and frozen["rows"] == reported["rows"] == axis["rows"]
            and frozen["by_lead"] == reported["by_lead"],
            "PREFIX_EVIDENCE",
        )
        block = torch.tensor(frozen["by_lead"])
        need(
            block.shape == ledger.shape
            and block.dtype == ledger.dtype
            and bool((block >= 0).all())
            and block.sum(0).tolist() == frozen["counts"]
            and frozen["counts"][1:]
            == [reported[f] for f in ("up", "down", "same_bar")],
            "PREFIX_RISK",
        )
        ledger += block
    support = a.risk.shared_time_support(ledger)
    return dict(
        rows=sum(x["rows"] for x in axes.values()),
        axes=axes,
        counts=ledger.sum(0).tolist(),
        by_lead_sha256=digest(ledger.numpy()),
        leads_per_class=support["leads_per_class"],
    )


def plan():
    p = session.admission(NAME, PARENT, previous.NAME)
    policy = read(host.file_ref(host.POLICY))
    evidence = [p["snapshot"]]

    def receipt(name):
        lane = policy[name.lower()]
        t = read(lane["terminal"])
        plan, result = read(lane["plan"]), read(lane["result"])
        need(
            t["status"] == "COMPLETE"
            and t["exit_code"] == 0
            and t["source_unchanged"]
            and not t["test_data_used"]
            and not result["test_data_used"]
            and not lane["execution_authorized"]
            and lane["remaining_invocations"] == 0
            and t["plan"] == result["plan"] == lane["plan"]
            and t["result"] == lane["result"]
            and plan["name"] == name
            and plan["data_result"] == p["data_result"],
            "PREFIX_LINEAGE",
        )
        evidence.extend(lane[k] for k in ("terminal", "plan", "result"))
        return plan, result

    original, ir = receipt(a.INITIAL)
    scale, control = receipt(a.SCALE)
    chrono, result = receipt(CHRONO)
    (freeze,) = (
        r for r in result["members"] if r["path"].endswith("/PREFIX_FREEZE.json")
    )
    frozen = read(freeze)
    snapshot = read(p["snapshot"])
    metadata = snapshot["surfaces_metadata"]
    data = read(p["data_result"])
    cohort = population(data, ir, control)
    need(
        chrono["prefix_fit_years"] == list(YEARS)
        and frozen["frozen_before_2024"]
        and frozen["purged_2023_rows"] == 0
        and frozen["fit_rows"] == cohort["rows"] == 212420
        and frozen["last_prefix_maturity_ns"]
        == cohort["axes"]["2023"]["last_target_maturity_ns"]
        and frozen["statistics"] in result["members"]
        and not frozen["test_data_used"]
        and all(
            original["inputs"][k]
            == scale["inputs"][k]
            == chrono["inputs"][k]
            == data["years"][k]["archive"]["arrays"]
            and scale["inputs"][f"PASSAGE_{k}.npz"]
            == ir["outputs"][f"PASSAGE_{k}.npz"]["arrays"]
            for k in cohort["axes"]
        )
        and p["snapshot"] == original["snapshot"]
        and snapshot["archive"] == original["inputs"]["feature_archive"]
        and metadata["axes"]["issue_end_ns"]
        == metadata["source_binding"]["source_spec"]["cutoff_ns"]
        == base.TEST_START
        and metadata["parameter_available_ns"]
        <= cohort["axes"]["2021"]["first_issue_ns"]
        and p["timeframes"] == data["timeframes"] == list(base.TIMEFRAMES)
        and p["horizons"] == list(base.HORIZONS),
        "PREFIX_SCOPE",
    )
    p.update(
        statistics=frozen["statistics"],
        evidence=[*evidence, freeze],
        inputs=dict(feature_archive=snapshot["archive"]),
        years=list(YEARS),
        fit_cutoff_ns=CUTOFF,
        cohort=cohort,
        output_names=[OUTPUT],
        dev_scored=False,
        model_forwards=0,
        question="Can the two first-passage initializers share a strictly mature pre-2024 population?",
        design="Rebuild three compact matrices from the existing pre-TEST cache. Check exact bytes, scaler, observed ranges and all five native window unions. Only earlier archived risk counts. No weights, forecasts or later rows in statistics.",
        resources="CPU producer 12G/512M, one numerical thread. One immutable normalization archive.",
    )
    return p


def compact(provider, data, cohort, stats):
    genuine = base.previous.genuine
    layout = genuine._layout(provider.surfaces)
    need(layout["names"] == data["columns"], "PREFIX_LAYOUT")
    groups, _ = a.gates.frozen.prior.feature_map(layout)
    rows, blocks = [], []
    scaler = base.StandardScaler()
    for y in YEARS:
        k = str(y)
        axis = cohort["axes"][k]
        ids = axis_rows(axis, y)
        times = provider.issue_ns[ids]
        need(
            base.previous.model._axis_report(times, ids) == axis
            and np.all(np.diff(times) > 0),
            "PREFIX_CLOCK",
        )
        x = genuine._project(provider, layout, times, ids)
        header = data["years"][k]["archive"]["array_headers"]["values"]
        need(
            x.shape == (len(ids), base.WIDTH)
            and x.dtype == np.float32
            and header
            == dict(shape=list(x.shape), dtype=x.dtype.str, sha256=digest(x)),
            "PREFIX_VALUES",
        )
        rows.append(ids)
        blocks.append(x)
        for start in range(0, len(ids), 2048):
            scaler.partial_fit(x[start : start + 2048])
        print("PREFIX", y, len(ids), flush=True)
    need(
        scaler.n_samples_seen_ == stats["fit_rows"] == cohort["rows"]
        and np.array_equal(
            scaler.mean_.astype(np.float32),
            np.asarray(stats["input_mean"], dtype=np.float32),
        )
        and np.array_equal(
            scaler.scale_.astype(np.float32),
            np.asarray(stats["input_scale"], dtype=np.float32),
        ),
        "PREFIX_MOMENTS",
    )
    norm, support = a.compact_moments(stats, data["columns"], blocks)
    return np.concatenate(rows), norm, support, {k: len(v) for k, v in groups.items()}


def verify_population(pop, rows, issue):
    need(
        pop["cutoff_ns"] == CUTOFF
        and len(issue) == len(rows) == pop["issue_rows"] == pop["context_rows"]
        and np.all(np.diff(rows) > 0)
        and np.all(np.diff(issue) > 0)
        and pop["first_issue_ns"] == int(issue[0])
        and pop["last_issue_ns"] == int(issue[-1])
        and int(issue[-1]) + base.H * base.BAR < CUTOFF
        and pop["selected_issue_ns_sha256"] == digest(issue)
        and pop["selected_source_rows_sha256"] == digest(rows)
        and set(pop["per_tf"]) == set(base.TIMEFRAMES),
        "PREFIX_NORMALIZATION",
    )


def measure(p, guard):
    a.reset()
    guard["active_inputs"] = [p["inputs"]["feature_archive"]["path"]]
    provider = base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    rows, norm, support, groups = compact(
        provider, read(p["data_result"]), p["cohort"], read(p["statistics"])
    )
    seqnorm = seq.inputs.fit_native_m5_feature_normalization(
        provider, fit_source_rows=rows, cutoff_ns=CUTOFF
    )
    binding = provider.input_binding(seqnorm)
    pop = seqnorm["fit_population"]
    verify_population(pop, rows, provider.issue_ns[rows])
    counts = torch.tensor(p["cohort"]["counts"], dtype=torch.int64)
    prior = a.risk.pooled_prior(counts)
    arrays = dict(
        **norm,
        counts=counts.numpy(),
        base_logits=prior.log().float().numpy(),
        normalization=np.frombuffer(host.encoded(seqnorm), dtype=np.uint8),
    )
    saved = a.save(p, OUTPUT, arrays)
    restored = base.previous.prior.load(saved["arrays"], tuple(arrays))
    need(
        all(digest(restored[k]) == digest(v) for k, v in arrays.items())
        and provider.input_binding(json.loads(restored["normalization"].tobytes()))
        == binding,
        "PREFIX_READBACK",
    )
    return dict(
        outputs={OUTPUT: saved},
        input_binding=binding,
        population=pop,
        corrected_support=support,
        counts=counts.tolist(),
        groups=groups,
        prior_f64=prior.tolist(),
        compact_bit_exact=True,
        immutable_readback=True,
        optimizer_updates=0,
        model_forwards=0,
        dev_scored=False,
        training_authorized=False,
        test_data_used=False,
        economic_edge_proven=False,
    )


if __name__ == "__main__":
    session.diag.execute(NAME, PARENT, plan, measure, FIREWALL)
