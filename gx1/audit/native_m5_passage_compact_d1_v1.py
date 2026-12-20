"""One frozen D1 input swap matched to COMPACT_M5. No fitting or selection."""

from pathlib import Path
from gx1.audit import native_m5_passage_compact_m5_v1 as m

h, x, g, a, read, ref, need = m.h, m.x, m.g, m.a, m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_COMPACT_D1_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(m.ROOT / "TERMINAL.json"),
    sha256="c3449840b5b0dd2cd407dd997db6c0f489970dc537a477bba14ef79cf192f747",
)
ROUTE = "tf:D1"


def sources():
    return sorted(
        [
            *m.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_compact_d1_v1.py"),
        ],
        key=lambda v: v["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[m.NAME.lower()]
    old = x.m.closed(policy, m.NAME, PARENT)
    prev = read(lane["plan"], m.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_compact_m5"]
    diag = read(prev["diagnosis_result"])
    need(
        q["source_commit"] == live["source_commit"] == head
        and q["name"] == NAME
        and q["sources"] == sources()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["real_models_or_data_loaded"] is False
        and all(
            live[k] == prev["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and prev["execution"]["guard_limits"] == g.cuda.GUARD_LIMITS
        and proof["terminal"] == PARENT
        and proof["result"] == lane["result"]
        and old["plan"] == proof["plan"] == lane["plan"]
        and proof["decision"] == "KEEP_M5_CHECK_D1_DRIFT"
        and m.check_result(old, prev)
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["route"] == m.ROUTE
        and prev["lag"] == m.LAG == 4096
        and prev["distance"] == 0.5
        and prev["minutes"] == [60]
        and prev["parent_terminal"] == m.PARENT
        and prev["maximum_native_forwards"] == 2058
        and prev["maximum_invocations"] == 1
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["gradient_calls"]
        == prev["optimizer_updates"]
        == prev["sequence_forwards"]
        == 0
        and len(old["columns"]["route_indices"]["D1"])
        == diag["columns"][ROUTE]["compact"]
        == 548,
        "DAILY_SCOPE",
    )
    changed = {
        str(h.REPO / name)
        for name in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
            "gx1/audit/native_m5_passage_compact_m5_v1.py",
            "scripts/collect_gx1_handover_readonly.py",
            "scripts/gx1_capped_run.sh",
            "tests/test_gx1_passage_handover_status.py",
            "tests/test_native_m5_passage_diagnosis_v1.py",
        )
    }
    pinned = {v["path"]: v for v in q["sources"]}
    need(
        {
            v["path"]
            for v in read(prev["qualification"])["sources"]
            if pinned[v["path"]] != v
        }
        == changed,
        "DAILY_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=m.NAME
    )
    return dict(
        prev,
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        parent_result=lane["result"],
        blocks_result=prev["parent_result"],
        output_root=str(ROOT),
        route=ROUTE,
        question="How does the full D1 swap change compact probability drift and rank within months when all other clocks stay current?",
        metrics=prev["metrics"].replace("795 M5 projections", "548 D1 projections")
        + " Require exactly the same original outputs and column contributions as COMPACT_M5. Separate within-year and between-year movements. Compare each lag to the same untouched control.",
        estimate="Single frozen D1 control using the matched M5 runner. About 2 to 5 minutes.",
    )


def matched(out, old):
    for field in (
        "checkpoint_sha256",
        "source_rows_sha256",
        "native_forwards",
        "keys",
        "columns",
        "peak_rounding",
    ):
        need(out[field] == old[field], "DAILY_CONSTANT")
    need(
        out["summary"]["level_covariance"] == old["summary"]["level_covariance"]
        and out["summary"]["within_month_separation"]
        == old["summary"]["within_month_separation"],
        "DAILY_PARTS",
    )
    for part in ("months", "years", "all"):
        current, reference = (
            v[part] if part != "all" else {"all": v["all"]} for v in (out, old)
        )
        need(current.keys() == reference.keys(), "DAILY_DATES")
        for key, z in current.items():
            target = reference[key]
            need(
                all(z[f] == target[f] for f in ("rows", "up", "original", "parts"))
                and all(
                    z["issued"][f] == target["issued"][f]
                    for f in ("rows", "original", "parts")
                )
                and z["issued"]["mean_p_up"][0] == target["issued"]["mean_p_up"][0],
                "DAILY_REPLAY",
            )
    return True


def check_result(out, p):
    need(
        p["route"] == ROUTE
        and p["parent_terminal"] == PARENT
        and m.check_result(out, p),
        "DAILY_ONLY",
    )
    return matched(out, read(p["parent_result"]))


def measure(p, guard):
    need(p["route"] == ROUTE and p["lag"] == m.LAG, "DAILY_BINDING")
    out = m.measure(p, guard)
    check_result(out, p)
    return out
