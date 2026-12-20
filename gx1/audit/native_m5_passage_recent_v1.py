"""Single frozen readout of the original paired step 80 on reused DEV."""

from unittest.mock import patch

import torch

from gx1.audit import native_m5_passage_after_ten_v1 as parent
from gx1.audit import native_m5_passage_momentum_v1 as replay

h, read, ref, need = parent.h, parent.read, parent.ref, parent.need
w, a = replay.w, replay.a
NAME = "M5_FIRST_PASSAGE_RECENT_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = parent.runner.side(NAME, "PLAN")
RUNTIME = parent.runner.side(NAME, "RUNTIME")
QUALIFICATION = parent.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="049fc8283b4fecd08011c0f1313ef1142bf07485c09778295e8415138618fafd",
)
EXTENSION = "M5_FIRST_PASSAGE_EXTEND_20261219_002"
RESTORE = "M5_FIRST_PASSAGE_MONTHLY_SIDE_20261220_001"
MONTHS = {
    str(y): [f"{y}-{m:02}" for m in range(1, n + 1)] for y, n in ((2025, 12), (2026, 6))
}
MINUTES = [10, 15, 20, 25, 30, 45, 60]


def require_dev(goal):
    access = goal["automatic_offline"]
    need(
        access["evaluate_reused_dev"] is True
        and access["integrator_qualifies_each_plan"] is True
        and access["train_on_dev"]
        is access["test_authorized"]
        is access["deploy_or_trade"]
        is False,
        "RECENT_AUTHORITY",
    )


def plan():
    p = parent.parent.session.admission(NAME, PARENT, parent.NAME)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    require_dev(goal)
    s = goal["evidence"]["passage_recent_readout_spec"]
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    prev = read(p["parent_plan"], parent.PLAN)
    original = replay.closed(policy, EXTENSION, s["extension"])
    restored = replay.closed(policy, RESTORE, s["old_restore_check"])
    start = read(original["plan"])
    previous = read(s["old_restore_plan"])
    trajectory = original["trajectory"]
    inputs = s["bindings"]
    meta = s["metadata_bindings"]
    ck = w.CHECKPOINT
    need(
        live["source_commit"] == p["source_commit"]
        and all(
            live[k] == previous["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"] == previous["execution"]
        and prev["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS
        and p["timeframes"]
        == list(a.base.TIMEFRAMES)
        == ["M5", "M15", "H1", "H4", "D1"]
        and p["data_result"] == meta["data_result"]
        and p["snapshot"] == meta["snapshot"]
        and parent.check_result(read(p["parent_result"]), prev)
        and read(s["extension"])["result"] == s["result"] == previous["long_result"]
        and s["result"]["sha256"]
        == "f7eb4fee1377f24263f4525c514a92c6b2afcbd494b1ad7b48c6dd2c97563cbe"
        and restored["plan"] == s["old_restore_plan"]
        and original["cursor"] == 80
        and original["role"] == "extension"
        and original["final_sha256"]
        == original["checkpoint_sha256"]
        == restored["checkpoint_sha256"]
        == s["checkpoint_sha256"]
        and trajectory == start["trajectory"]
        and trajectory["files"] == start["inputs"]
        and trajectory["dev_plan"] == s["later_inputs"]
        and trajectory["dev_result"] == s["later_reference"]
        and start["factory"] == previous["factory"]
        and previous["distance"] == 0.5
        and all(v == start[k] == previous[k] for k, v in meta.items()),
        "RECENT_LINEAGE",
    )
    axes = read(meta["data_result"])["years"]
    years = list(map(str, a.DEV))
    held = read(s["later_inputs"])["inputs"]
    batches = s["batches_per_arm"]
    need(
        years == list(MONTHS)
        and s["desired_horizons_minutes"] == MINUTES == [5 * j for j in w.LEADS]
        and a.B == 256
        and batches == {"2025": 277, "2026": 136}
        and set(inputs)
        == {
            "2021",
            "2025",
            "2026",
            "raw_tape",
            "feature_archive",
            ck,
            a.TARGETS[0],
            a.SHARED_STATE,
            w.seq.STATE,
        }
        and inputs[ck] == original["outputs"][ck]["arrays"] != start["inputs"][ck]
        and all(v == start["inputs"][k] for k, v in inputs.items() if k != ck)
        and all(inputs[k] == held[k] for k in ["raw_tape", *years])
        and all(
            axes[k]["axis"] == s["dev_axes"][k]
            and axes[k]["archive"]["arrays"] == inputs[k]
            and axes[k]["axis"]["rows"] == original["dev"][k]["rows"]
            and len(list(a.batches(axes[k]["axis"]["rows"]))) == batches[k]
            for k in years
        ),
        "RECENT_INPUTS",
    )
    evidence = [
        ref(RUNTIME),
        s["extension"],
        original["plan"],
        s["result"],
        s["old_restore_check"],
        s["old_restore_plan"],
        read(s["old_restore_check"])["result"],
        s["later_inputs"],
        s["later_reference"],
        meta["sequence_result"],
        meta["scale_result"],
        *meta["origins"].values(),
    ]
    need(all(ref(h.typed(v)) == v for v in evidence), "RECENT_METADATA")
    p.update(meta)
    p.update(
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        evidence=evidence,
        execution=prev["execution"],
        role="recent",
        trajectory=trajectory,
        inputs=inputs,
        factory=start["factory"],
        long_result=s["result"],
        years=list(a.DEV),
        months=MONTHS,
        minutes=MINUTES,
        primary_minutes=60,
        distance=0.5,
        axes=s["dev_axes"],
        batches_per_arm=batches,
        maximum_native_forwards=sum(batches.values()),
        maximum_sequence_forwards=sum(batches.values()),
        gradient_calls=0,
        selection=False,
        dev_scored=True,
        question=s["month_contract"],
        resources="One frozen step 80 replay, batches of 256. No fitting, new dataset, TEST or trading.",
    )
    return p


def check_months(view, months, rows):
    for score in view["scores"].values():
        by_month = score["by_issue_month"]
        need(
            sorted(by_month) == months
            and sum(v["rows"] for v in by_month.values()) == rows,
            "RECENT_MONTHS",
        )
        issued = score["issued_side"]
        need(
            all(
                sum(v["issued_side"][key] for v in by_month.values()) == issued[key]
                for key in ("rows", "up", "down", "ties", "ineligible_clock")
            )
            and issued["rows"] + issued["ineligible_clock"] == rows,
            "RECENT_ISSUES",
        )
        expected = dict(
            rows=view["common"],
            actual_up=view["always_up"],
            actual_down=view["always_down"],
            correct_up=score["correct_up"],
            correct_down=score["correct_down"],
            ties=score["ties"],
            up=score["up_calls"],
        )
        need(
            all(
                sum(v["conditional_side"][k] for v in by_month.values()) == value
                for k, value in expected.items()
            ),
            "RECENT_HITS",
        )


def check_result(out, p):
    original = read(p["long_result"])
    need(
        out["optimizer_updates"] == out["gradient_calls"] == 0
        and out["native_forwards"]
        == p["maximum_native_forwards"]
        == p["maximum_sequence_forwards"]
        and out["checkpoint_sha256"] == original["final_sha256"]
        and out["dev_scored"] is out["model_weights_unchanged"] is True
        and out["dev_fit"]
        is out["training_authorized"]
        is out["test_data_used"]
        is out["selection"]
        is out["economic_edge_proven"]
        is False
        and set(out["dev"]) == set(MONTHS),
        "RECENT_FROZEN",
    )
    for y, report in out["dev"].items():
        w._check_original_year(report, original["dev"][y])
        for view in report["by_minute"].values():
            check_months(view, MONTHS[y], report["rows"])
    return True


def measure(p, guard):
    models, provider, *train = w.build(p, guard)
    del train
    original = read(p["long_result"])
    opts = replay.restore(p, guard, models, original, w.CHECKPOINT, 80)
    for model in models.values():
        model.eval()
    forward = w.forward
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        need(
            calls <= p["maximum_native_forwards"] and not torch.is_grad_enabled(),
            "RECENT_FORWARD",
        )
        return forward(*args)

    with patch.object(w, "forward", counted):
        dev = w.later(
            p, guard, models, provider, original_dev=original["dev"], restored_opts=opts
        )
    out = dict(
        dev=dev,
        native_forwards=calls,
        optimizer_updates=0,
        gradient_calls=0,
        model_weights_unchanged=True,
        checkpoint_sha256=original["checkpoint_sha256"],
        dev_scored=True,
        dev_fit=False,
        selection=False,
        training_authorized=False,
        test_data_used=False,
        economic_edge_proven=False,
        limitation="Reused DEV. Conditional direction on unambiguous first hits. No independent confirmation or executable return.",
    )
    check_result(out, p)
    return out
