"""Frozen 2015 vs 2021 sequence endpoints on the same TRAIN windows, without refitting."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
import torch

from gx1.audit import native_m5_post_hit_ten_clock_v1 as clock
from gx1.audit import native_m5_post_hit_score_v1 as score

audit, h, diag, boot, need, ref, read = (
    clock.audit,
    clock.h,
    clock.diag,
    clock.boot,
    clock.need,
    clock.ref,
    clock.read,
)
ten, decade, init, w, a = audit.ten, audit.decade, audit.init, audit.w, audit.a
f = decade.features
NAME = "M5_FIRST_PASSAGE_POST_HIT_TEN_PROVIDER_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT_NAME = clock.NAME
PARENT = dict(
    path=str(clock.ROOT / "TERMINAL.json"),
    sha256="1587056908d24460e0e1e6ab489f8c1ca8482459d7a40e8681f82eccc2902cbe",
)
SCORED = dict(
    path=str(score.ROOT / "TERMINAL.json"),
    sha256="0a5cc87aef9c81095ae301f72464e0693c33724f143afbf195ca9beaca69bb0a",
)


def protocol():
    return dict(
        scope="Two authenticated input archives including the existing pre-TEST technical overlay. Only clock and readiness on later axes. No outcome files or DEV model calls.",
        fit="Restore 2772 using only the ten-year normalization and 1109 using only its original four-year normalization. Exact CPU checkpoint and stored CUDA RNG bytes. No optimization.",
        checks="Check all 283363 common TRAIN issue clocks and last closed bar times on five timeframes, plus the 1109 visits and recipe. First, middle and last per TRAIN year 2021-24. Compare nine gathered inputs, hidden, three logit arrays and issued distributions for each frozen sequence model on both providers.",
        limitation="This tests provider interchangeability for inference. It does not replay training, validate future outcomes, replace time-purged pairs, or authorize scaling.",
    )


def closed(policy, name, terminal):
    node = policy["current_work"]["direction_low_adverse_work"]
    lane = policy[name.lower()]
    t = read(terminal, h.EVIDENCE / name / "TERMINAL.json")
    need(
        lane == node[name.lower()]
        and lane["terminal"] == terminal
        and lane["state"] == "COMPLETE_CONSUMED"
        and t["status"] == "COMPLETE"
        and t["source_unchanged"]
        and lane["remaining_invocations"] == t["remaining_invocations"] == t["exit_code"] == 0
        and not any(lane[k] for k in ("training_authorized", "execution_authorized", "relaunch_allowed"))
        and not t["test_data_used"]
        and t["plan"] == lane["plan"]
        and t["result"] == lane["result"],
        "PROVIDER_TERMINAL:" + name,
    )
    return lane


def recipes(history, recent, steps):
    x, y = history["post_hit_recipe"], recent["post_hit_recipe"]
    skip = {"order", "arms", "versions", "role", "updates_per_arm", "checkpoint_after", "checkpoint_unit"}
    need(
        x == ten.recipe(True)
        and y == score.ep.recipe()
        and {k: v for k, v in x.items() if k not in skip} == {k: v for k, v in y.items() if k not in skip}
        and history["evaluation"] == ten.evaluation(),
        "PROVIDER_RECIPE",
    )
    visits = recent["visits"]
    suffix = history["visits"][ten.TOTAL - score.ep.STEPS :]
    need(
        len(history["visits"]) == ten.TOTAL
        and len(visits) == len(suffix) == len(steps) == score.ep.STEPS
        and visits == score.ep.visits(recent["basis"])
        and [z["visit"] for z in steps] == visits
        and all(
            z["cursor"] == v[0] == i and u[0] == i + ten.TOTAL - score.ep.STEPS and u[1:] == v[1:]
            for i, (z, v, u) in enumerate(zip(steps, visits, suffix, strict=True), 1)
        ),
        "PROVIDER_VISITS",
    )


def lineage(train, later):
    left, right = train["surfaces_metadata"], later["surfaces_metadata"]
    need(
        all(
            left[k] == right[k]
            for k in (
                "field_lineage",
                "provider_contract",
                "registry_contract_sha256",
                "parameter_available_ns",
                "squeeze_binding",
                "schema_version",
            )
        )
        and all(
            left["source_binding"][k] == right["source_binding"][k]
            for k in ("native_m5_manifest", "source_clock_contract", "raw_columns")
        )
        and left["parameter_available_ns"] < decade.START
        and left["axes"]["issue_end_ns"] == decade.ISSUE_END
        and right["axes"]["issue_end_ns"] == init.base.TEST_START
        and left["provider_contract"] == f.native_m5_feature_provider_contract(technical_only=True)
        and left["axes"]["contract_sha256"] != right["axes"]["contract_sha256"],
        "PROVIDER_LINEAGE",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    score.recent.require_dev(goal)
    program = goal["direction_program"]
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["one_epoch_gate"] == ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"],
        "PROVIDER_SOURCES",
    )
    parent = closed(policy, PARENT_NAME, PARENT)
    latest = closed(policy, audit.NAME, clock.PARENT)
    scored = closed(policy, score.NAME, SCORED)
    fit = closed(policy, score.TRAIN_NAME, score.TRAIN_PARENT)
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    prev = read(parent["plan"], clock.PLAN)
    origin = read(latest["plan"], audit.PLAN)
    old = read(scored["plan"], score.PLAN)
    trained = read(fit["result"])
    starts = read(origin["starts"])["starts"]
    need(
        prev["parent_terminal"] == clock.PARENT
        and prev["parent_plan"] == latest["plan"]
        and prev["parent_result"] == latest["result"]
        and read(latest["result"])["checkpoint_sha256"] == audit.FINAL
        and origin["parent_terminal"] == audit.PARENT
        and old["parent_terminal"] == score.TRAIN_PARENT
        and old["parent_result"] == fit["result"]
        and old["trajectory"] == trained["trajectory"]
        and old["factory"] == origin["factory"]
        and trained["cursor"] == 1109
        and trained["checkpoint_sha256"] == trained["final_sha256"] == score.FINAL
        and trained["outputs"][w.CHECKPOINT]["arrays"] == old["inputs"][w.CHECKPOINT]
        and origin["inputs"]["archive"] == read(origin["snapshot"])["archive"]
        and old["snapshot"] == decade.raw.FEATURE_SNAPSHOT
        and old["inputs"]["feature_archive"] == read(old["snapshot"])["archive"] == decade.raw.FEATURE_ARCHIVE
        and starts[init.KEY]["parameters_sha256"] == starts["2025_recent"]["parameters_sha256"]
        and starts[init.KEY]["rng_sha256"] == starts["2025_recent"]["rng_sha256"]
        and starts["2025_recent"]["reference_sha256"] == old["trajectory"]["reference_sha256"]
        and old["axes"] == {str(y): origin["axes"][str(y)] for y in a.TRAIN},
        "PROVIDER_BINDINGS",
    )
    lineage(read(origin["snapshot"]), read(old["snapshot"]))
    recipes(origin["trajectory"], old["trajectory"], trained["steps"])
    axes = read(old["data_result"])["years"]
    later_axes = {str(yr): axes[str(yr)]["axis"] for yr in a.DEV}
    files = {k: origin["inputs"][k] for k in ("archive", init.KEY, w.CHECKPOINT)}
    files.update({k: old["inputs"][k] for k in ("feature_archive", a.SHARED_STATE, w.seq.STATE)})
    files["recent"] = old["inputs"][w.CHECKPOINT]
    evidence = [
        clock.PARENT,
        latest["plan"],
        latest["result"],
        origin["starts"],
        origin["snapshot"],
        audit.PARENT,
        origin["parent_result"],
        score.TRAIN_PARENT,
        fit["result"],
        SCORED,
        scored["plan"],
        old["snapshot"],
        old["sequence_result"],
        *old["origins"].values(),
        old["data_result"],
        old["trajectory"]["initial_result"],
    ]
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        train_plan=latest["plan"],
        train_result=latest["result"],
        recent_plan=scored["plan"],
        axes=old["axes"],
        later_axes=later_axes,
        years=list(a.TRAIN),
        inputs=files,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        model_forwards=16,
        maximum_invocations=1,
        optimizer_updates=0,
        dev_scored=False,
        training_authorized=False,
        TEST_authorized=False,
        selection=False,
    )


def load_provider(plan, key, guard):
    guard["active_inputs"] = [plan["inputs"][key]["path"]]
    provider = init.base.previous.cache.load_snapshot(plan["snapshot"])
    guard["active_inputs"] = []
    return provider


def restore_recent(old, guard, provider):
    a.reset()
    verified = read(old["sequence_result"])
    counts = torch.tensor(verified["train_counts"], dtype=torch.int64)
    models = w.restore_initial_models(old, guard, provider, verified, counts)
    pair, opts = score.post.twins(models, score.checked_reference(old))
    item = read(old["parent_result"])["outputs"][w.CHECKPOINT]
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    need(w.digest(arrays) == score.FINAL, "PROVIDER_RECENT_STATE")
    rng = arrays.pop("rng_cuda")
    w.restore(pair, opts, arrays, score.ep.STEPS, old["trajectory"], w.digest(arrays))
    return pair, opts, rng


def axis_rows(axis, year, provider, later):
    rows = np.arange(axis["first_source_row"], axis["last_source_row"] + 1, dtype=np.int64)
    need(
        year in (a.DEV if later else a.TRAIN)
        and len(rows) == axis["rows"]
        and len(rows) > 0
        and 0 <= rows[0] <= rows[-1] < len(provider.issue_ns)
        and decade.digest(rows) == axis["source_rows_sha256"]
        and provider.input_ready[rows].all(),
        "PROVIDER_ROWS",
    )
    issue = provider.issue_ns[rows]
    lo = decade.source.ns(f"{year}-01-01T00:00:00+00:00")
    hi = min(init.base.TEST_START, decade.source.ns(f"{year + 1}-01-01T00:00:00+00:00")) if later else decade.END
    need(
        lo <= issue[0] == axis["first_issue_ns"]
        and issue[-1] == axis["last_issue_ns"]
        and (np.diff(issue) > 0).all()
        and int(issue[-1]) + decade.DAY == axis["last_target_maturity_ns"] < hi
        and decade.digest(issue) == axis["issue_ns_sha256"],
        "PROVIDER_ISSUE",
    )
    return rows, issue


def check_tails(provider, rows, issue):
    tails = {}
    for tf in f.TIMEFRAMES:
        ts = provider.tf_times[tf]
        length = int(f.htf.MULTI_TF_SHIFT[tf].value)
        last = provider.tf_tails[tf][rows]
        first = last - f.WINDOWS[tf] + 1
        need(
            (first >= 0).all()
            and (last < len(ts)).all()
            and np.array_equal(last, np.searchsorted(ts + length, issue, side="right") - 1)
            and (tf != "M5" or np.array_equal(ts[last] + length, issue)),
            "PROVIDER_CLOSED:" + tf,
        )
        tails[tf] = dict(
            first=decade.digest(ts[first]),
            last=decade.digest(ts[last]),
            owners=decade.digest(provider.tf_source_rows[tf][last]),
        )
    return tails


def fingerprints(raw):
    expected = {"seq_x", "snap_x", "ctx_cont", "ctx_cat", *("seq_" + tf.lower() for tf in f.TIMEFRAMES)}
    need(
        set(raw) == expected and all(len(v) == 3 and np.isfinite(v).all() for v in raw.values()),
        "PROVIDER_INPUTS",
    )
    return {k: dict(shape=list(v.shape), dtype=v.dtype.str, sha256=decade.digest(v)) for k, v in raw.items()}


@torch.inference_mode()
def predict(model, raw, issue):
    need(not model.training and issue.shape == (3,) and issue[-1] < decade.ISSUE_END, "PROVIDER_TRAIN_ONLY")
    out, hidden = model(**{k: torch.from_numpy(v) for k, v in raw.items()})
    states, anchor, prob, issued = init.task.path.forecast_at_issue(out, issue)
    opened = a.clock(issue)
    need(
        torch.equal(anchor, opened[:, 0])
        and torch.equal(issued, opened & opened[:, :1])
        and (states.sum(-1) - 1).abs().max() < 1e-12
        and (prob.sum(-1) - 1).abs().max() < 1e-12
        and all(torch.isfinite(z).all() for z in (hidden, *out)),
        "PROVIDER_PREDICTIONS",
    )
    return {
        name: decade.digest(v.numpy())
        for name, v in dict(
            hidden=hidden,
            first=out.first,
            opposite=out.opposite,
            close=out.close,
            states=states,
            prob=prob,
            issued=issued,
        ).items()
    }


def compare_windows(left, right):
    need(left["tails"] == right["tails"] and left["issue"] == right["issue"], "PROVIDER_WINDOW_CLOCK")
    need(fingerprints(left["raw"]) == fingerprints(right["raw"]), "PROVIDER_WINDOW_VALUES")


def batches(provider, axes):
    result = {}
    for year, axis in axes.items():
        rows, issue = axis_rows(axis, int(year), provider, False)
        which = init.cold.seq.select(len(rows))
        result[year] = dict(
            issue=issue[which].tolist(),
            tails=check_tails(provider, rows, issue),
            raw=provider.gather(rows[which], max_rows=a.B),
        )
    return result


def paired_check(model, left, right):
    issue = np.array(left["issue"], dtype=np.int64)
    a1 = predict(model, left["raw"], issue)
    a2 = predict(model, right["raw"], issue)
    need(a1 == a2, "PROVIDER_LOGITS")
    return a1


def intact(state, plan, steps, expected):
    models, opts, rng = state
    need(
        w.digest(dict(w.snapshot(models, opts, steps, plan["trajectory"]), rng_cuda=rng)) == expected
        and all(x.grad is None for m in models.values() for x in m.parameters()),
        "PROVIDER_BOOKEND",
    )


def measure(p, guard):
    origin = read(p["train_plan"])
    old = read(p["recent_plan"])
    expected = read(p["train_result"])["years"]
    a.reset()
    train = load_provider(origin, "archive", guard)
    state = audit.recover(origin, guard, train)
    train_axis = train.source_axes_sha256
    left = batches(train, p["axes"])
    del train
    overlay = load_provider(old, "feature_archive", guard)
    need(train_axis != overlay.source_axes_sha256, "PROVIDER_AXES")
    right = batches(overlay, p["axes"])
    later = {}
    for yr, axis in p["later_axes"].items():
        rows, issue = axis_rows(axis, int(yr), overlay, True)
        later[yr] = dict(rows=len(rows), tails=check_tails(overlay, rows, issue))
    report = {}
    for year, batch in left.items():
        compare_windows(batch, right[year])
        prediction = paired_check(state[0]["sequence"].eval(), batch, right[year])
        need(prediction["close"] == expected[year]["probe_sha256"], "PROVIDER_REPLAY")
        report[year] = dict(
            rows=p["axes"][year]["rows"],
            issue=batch["issue"],
            tails=batch["tails"],
            features=fingerprints(batch["raw"]),
            history=prediction,
        )
    intact(state, origin, ten.TOTAL, audit.FINAL)
    del state
    state = restore_recent(old, guard, overlay)
    for year, batch in left.items():
        report[year]["recent"] = paired_check(state[0]["sequence"].eval(), batch, right[year])
    intact(state, old, score.ep.STEPS, score.FINAL)
    need(
        sum(r["rows"] for r in report.values()) == 283363
        and sum(r["rows"] for r in later.values()) == 105315
        and not torch.cuda.is_initialized()
        and not guard["denied_attempts"]
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and h.current_live_boot() == p["expected_boot"],
        "PROVIDER_COMPLETE",
    )
    return dict(
        years=report,
        later_ready=later,
        common_updates=score.ep.STEPS,
        train_axis=train_axis,
        overlay_axis=overlay.source_axes_sha256,
        history_sha256=audit.FINAL,
        recent_sha256=score.FINAL,
        model_forwards=16,
        model_weights_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        test_data_used=False,
        dev_scored=False,
        selection=False,
        scaling_authorized=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "TEN_PROVIDER_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "TEN_PROVIDER_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
