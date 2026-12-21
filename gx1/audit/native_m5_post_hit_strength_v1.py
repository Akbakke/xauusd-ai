"""Fixed confidence and session diagnostics on the same PCONTRAST forecasts."""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from gx1.audit import native_m5_post_hit_contrast_v1 as pc
from gx1.audit import native_m5_post_hit_context_v1 as c

a, w, h, need, read, ref = c.a, c.w, c.h, c.need, c.read, c.ref
base, level = c.base, c.level
NAME = "M5_FIRST_PASSAGE_POST_HIT_STRENGTH_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = base.runner.side(NAME, "PLAN")
RUNTIME = base.runner.side(NAME, "RUNTIME")
QUALIFICATION = base.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = base.runner.ROLES[pc.ROLE]
PARENT = dict(
    path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
    sha256="f645c3ef335dad0d1f2ae5c11212cb81cb08ae726f53e2d3f69689f6458cca8d",
)
LIMITS_FILE = ROOT / "TRAIN_CUTOFFS.json"
PERCENT = (1, 5, 10, 20)
ZONES = ("Asia/Tokyo", "Europe/London", "America/New_York")


def protocol():
    return dict(
        anchor=5,
        horizon=60,
        rank="Absolute distance of conditional PCONTRAST probability from 0.5 on scheduled +5 and +60 issues. No realized outcome used.",
        cuts=list(PERCENT),
        rule="Ceiling of TRAIN issue count times share. Include all ties at boundary. Same cutoffs on later issues and both directions.",
        clocks=list(ZONES),
        sessions="08:00 inclusive to 17:00 exclusive, local issue time. Nonexclusive analytical windows with local DST. Outside all shown separately.",
        comparison="Report every group without selection. Compare raw step 1109 and fixed TRAIN prior on identical issues. Report coverage, unknown, equal, call precision, truth recall, loss, ranking and accuracy against always UP.",
        uncertainty=c.protocol()["uncertainty"],
        spacing="For annual and quarter panels and June, take the earliest selected issue, then the first at least 60 minutes after the last retained issue. Include unknowns before evaluating.",
        support="Unknown for empty support or undefined statistics. No week interval with fewer than two weeks.",
        scope="TRAIN annually, DEV 2025 and 2026 separately and by UTC month, latest quarter. No fitting, threshold selection, scale or TEST.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    goal = node["paired_path_goal"]
    base.recent.require_dev(goal)
    lane = policy[PARENT_NAME.lower()]
    ev = goal["evidence"]["post_hit_pcontrast"]
    prev = read(PARENT)
    fit = read(prev["plan"], base.runner.side(PARENT_NAME, "PLAN"))
    out = read(prev["result"])
    tr = fit["trajectory"]
    earlier = read(tr["evidence"][0], c.PLAN)
    live = read(ref(RUNTIME))
    w.f.cuda.core.future_cuda_require_runtime(live)
    q = read(ref(QUALIFICATION))
    first = goal["direction_program"]["first_comparison"]
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["first_comparison"] == first
        and first["top_percent"] == list(PERCENT)
        and not goal["direction_program"]["launch_authority"]
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["source_commit"] == head == live["source_commit"]
        and all(ref(h.typed(v)) == v for v in q["sources"])
        and all(
            live[k] == fit["metadata"]["runtime"][k]
            for k in ("gpu", "library_versions")
        )
        and earlier["execution"]["guard_limits"] == w.f.cuda.GUARD_LIMITS,
        "STRENGTH_SOURCE",
    )
    need(
        lane == node[PARENT_NAME.lower()]
        and lane["terminal"] == ev["terminal"] == PARENT
        and prev["status"] == "COMPLETE"
        and prev["exit_code"]
        == prev["remaining_invocations"]
        == lane["remaining_invocations"]
        == 0
        and not any(
            (
                prev["test_data_used"],
                lane["execution_authorized"],
                lane["training_authorized"],
                lane["relaunch_allowed"],
            )
        )
        and prev["plan"] == out["plan"] == lane["plan"] == ev["plan"]
        and prev["result"] == lane["result"] == ev["result"]
        and prev["result"]["sha256"]
        == "bab57931f9349c2f3c3776547a1c2226e31937992781fc0050f14607290a89f9"
        and prev["source_unchanged"]
        and out["source_unchanged"]
        and out["trajectory"] == tr
        and tr["recipe"] == pc.recipe()
        and tr["checkpoint"] == base.FINAL == ev["frozen_sequence_sha256"]
        and out["backbone_updates"] == 0
        and out["optimizer_updates"] == pc.STEPS,
        "STRENGTH_PARENT",
    )
    need(
        out["checkpoint_sha256"] == ev["checkpoint_sha256"]
        and ev["coefficients_frozen_before_dev"]
        and not out["dev_fit"]
        and not out["test_data_used"]
        and out["matched_first_and_turn"]
        and earlier["inputs"] == fit["inputs"] == tr["inputs"]
        and earlier["parent_result"] == tr["source"]
        and tr["source"] == goal["evidence"]["post_hit_level"]["result"]
        and tr["baseline"] == earlier["baseline_result"]
        and fit["role"] == pc.ROLE
        and lane["final_archive"] == ev["final_archive"],
        "STRENGTH_BIND",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], prev["plan"], "FINAL", name=PARENT_NAME
    )
    state = out["outputs"][pc.CK]["arrays"]
    inputs = dict(fit["inputs"])
    need(
        state == ev["checkpoint"]
        and h.typed(state, h.EVIDENCE / PARENT_NAME / pc.CK).is_file()
        and set(inputs) == set(c.src.FILES)
        and all(h.typed(v, c.src.ROOT / k).is_file() for k, v in inputs.items()),
        "STRENGTH_FILES",
    )
    inputs[pc.CK] = state
    proof = [ref(RUNTIME), *tr["evidence"]]
    need(
        len({v["path"] for v in proof}) == len(proof)
        and all(ref(h.typed(v)) == v for v in proof),
        "STRENGTH_PROOF",
    )
    return dict(
        name=NAME,
        source_commit=head,
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=prev["plan"],
        parent_result=prev["result"],
        parent_final=lane["final_archive"],
        source=tr["source"],
        baseline=tr["baseline"],
        start_dev=tr["start_dev"],
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        execution=earlier["execution"],
        evidence=proof,
        protocol=protocol(),
        first_comparison=first,
        maximum_invocations=1,
        maximum_native_forwards=0,
        optimizer_updates=0,
        training_authorized=False,
        selection=False,
        TEST_authorized=False,
        dev_scored=True,
        years=list(base.YEARS),
    )


def confidence(gap):
    """Symmetric |sigmoid(gap) - 0.5|, independent of realized side."""
    need(
        gap.ndim == 1 and gap.dtype == np.float64 and np.isfinite(gap).all(),
        "STRENGTH_LOGIT",
    )
    return 0.5 * np.tanh(0.5 * np.abs(gap))


def boundaries(issued_scores):
    need(
        issued_scores.ndim == 1
        and len(issued_scores) > 0
        and np.isfinite(issued_scores).all()
        and (issued_scores >= 0).all()
        and (issued_scores <= 0.5).all(),
        "STRENGTH_DOMAIN",
    )
    ordered = np.sort(issued_scores)
    n = len(ordered)
    result = {}
    for pct in PERCENT:
        target = (pct * n + 99) // 100
        value = float(ordered[-target])
        above = int((issued_scores > value).sum())
        ties = int((issued_scores == value).sum())
        need(above < target <= above + ties, "STRENGTH_TIES")
        result[str(pct)] = dict(
            cut=value, target=target, ties=ties, selected=above + ties
        )
    return result


def sessions(issue):
    covered = np.zeros(len(issue), bool)
    for zone in ZONES:
        tz = ZoneInfo(zone)
        active = np.fromiter(
            (8 <= datetime.fromtimestamp(int(t), tz).hour < 17 for t in issue // 10**9),
            bool,
            count=len(issue),
        )
        covered |= active
        yield zone, active
    yield "outside", ~covered


def spaced(issue):
    """Greedy 60-minute spacing on the selected issue clock, including unknowns."""
    next_issue = 0
    for j, t in enumerate(issue):
        if t >= next_issue:
            yield j
            next_issue = int(t) + 60 * level.MINUTE


def precision(x, up):
    def conditional(k):
        return float(k.mean()) if len(k) else None

    return dict(up=conditional(up[x > 0]), down=conditional(~up[x < 0]))


def scores(t, y, raw, pred, prior):
    keep = y > 0
    pos = y[keep] == 1
    count = np.bincount(y + 1, minlength=4)
    fixed = base.binary(pred[keep], pos)
    control = base.binary(raw[keep], pos)
    refgap = np.full(len(y), prior, dtype=np.float64)
    initial = base.binary(refgap[keep], pos)
    groups = np.unique((t[keep] + 3 * 24 * 60 * level.MINUTE) // level.WEEK)
    report = dict(
        selected=len(t),
        missing=int(count[0]),
        equal=int(count[1]),
        higher=int(count[2]),
        lower=int(count[3]),
        issued_up=int((pred > 0).sum()),
        issued_down=int((pred < 0).sum()),
        issued_ties=int((pred == 0).sum()),
        candidate=fixed,
        raw=control,
        prior=initial,
        weeks=len(groups),
        always_up=float(pos.mean()) if len(pos) else None,
        call_precision=precision(pred[keep], pos),
        vs_raw=None,
        vs_prior=None,
    )
    if len(groups) > 1:
        report.update(
            vs_raw=c.jackknife(t, y, raw, pred),
            vs_prior=c.jackknife(t, y, refgap, pred),
        )
    for k, other in (("vs_prior", initial), ("vs_raw", control)):
        if report[k] is not None:
            for metric in ("accuracy", "brier", "log_loss"):
                need(
                    abs(report[k][metric]["delta"] - (fixed[metric] - other[metric]))
                    < 1e-12,
                    "STRENGTH_PAIRED",
                )
    return report


def bands(data, mask, prior, cuts, *, thin=False):
    issue, side, raw, pred = (data[k][mask] for k in ("issue", "side", "raw", "pred"))
    strength = confidence(pred)
    result = {}
    for key, cut in [("all", 0.0), *((k, v["cut"]) for k, v in cuts.items())]:
        take = strength >= cut
        fields = [x[take] for x in (issue, side, raw, pred)]
        z = scores(*fields, prior)
        z["coverage"] = z["selected"] / len(issue) if len(issue) else None
        if thin:
            chosen = np.fromiter(spaced(fields[0]), dtype=np.int64)
            z["spaced"] = scores(*(x[chosen] for x in fields), prior)
        result[key] = z
    return result


def periods(data, year, prior, cuts, old):
    time = data["issue"]

    def panel(choose, calendar):
        mask = choose & data["issued"]
        full = bands(data, mask, prior, cuts, thin=calendar)
        if calendar:
            full["sessions"] = {
                k: bands(data, mask & active, prior, cuts)
                for k, active in hours.items()
            }
        return full

    hours = dict(sessions(time))
    page = panel(np.ones(len(time), bool), True)
    masks = w._issue_months(time, year)
    page["months"] = {}
    for k, sl in masks.items():
        use = np.zeros(len(time), bool)
        use[sl] = True
        page["months"][k] = panel(use, k == "2026-06")
        need(
            page["months"][k]["all"]["candidate"]["n"]
            == old["months"][k]["fixed"]["n"],
            "STRENGTH_MONTH",
        )
    if "quarter" in old:
        page["quarter"] = panel(
            np.arange(len(time)) >= list(masks.values())[-3].start, True
        )
    return page


def check_result(out, p):
    need(
        p["maximum_invocations"] == 1
        and p["protocol"] == protocol()
        and not out["outputs"]
        and out["model_weights_unchanged"]
        and out["matched_first_and_turn"]
        and out["dev_scored"]
        and out["native_forwards"]
        == out["optimizer_updates"]
        == out["gradient_calls"]
        == 0
        and out["training_authorized"]
        is out["test_data_used"]
        is out["dev_fit"]
        is out["selection"]
        is out["economic_edge_proven"]
        is False,
        "STRENGTH_FROZEN",
    )
    lock = read(out["lock"], LIMITS_FILE)
    old = read(p["parent_result"])
    need(
        lock["plan"] == ref(PLAN)
        and lock["checkpoint"] == out["checkpoint_sha256"] == old["checkpoint_sha256"]
        and set(lock["opened_inputs"]) == train_paths(p)
        and lock["dev_opened"] is False
        and set(out["years"]) == set(old["years"]) == set(map(str, base.YEARS))
        and set(lock["cuts"]) == set(map(str, PERCENT)),
        "STRENGTH_LOCK",
    )
    for key, z in out["years"].items():
        prev = old["years"][key]
        need(
            z["all"]["selected"] == prev["issued"]
            and z["all"]["candidate"]["n"] == prev["fixed"]["n"]
            and all(
                z["all"][k][metric] == prev[arm][metric]
                for k, arm in (("raw", "raw"), ("candidate", "fixed"))
                for metric in ("correct", "up_calls", "brier", "log_loss", "auc")
            ),
            "STRENGTH_REPLAY",
        )
        last = 0
        for band in [*map(str, PERCENT), "all"]:
            x = z[band]
            need(
                last
                <= x["selected"]
                == x["missing"] + x["equal"] + x["higher"] + x["lower"]
                and x["candidate"]["n"]
                == x["raw"]["n"]
                == x["prior"]["n"]
                == x["higher"] + x["lower"]
                and x["selected"]
                == sum(m[band]["selected"] for m in z["months"].values()),
                "STRENGTH_COUNTS",
            )
            last = x["selected"]
    need(
        all(
            sum(out["years"][str(y)][key]["selected"] for y in a.TRAIN) == v["selected"]
            for key, v in lock["cuts"].items()
        ),
        "STRENGTH_SUPPORT",
    )
    return True


def train_paths(p):
    return {p["inputs"][k]["path"] for k in (pc.CK, *c.src.FILES[: len(a.TRAIN)])}


def replay_year(p, guard, year, name, archives, control, out, beta, tail):
    k = str(year)
    prior = archives["prior"]
    data = a.load_named(
        p["inputs"][name], guard, tuple(archives["outputs"][name]["array_headers"])
    )
    t = data["issue"]
    end = t[-1] + 288 * c.src.task.TICK
    need(
        end < a.first.hit.TEST_START_NS
        and (end < p["start_dev"] if year in a.TRAIN else t[0] >= p["start_dev"])
        and t[-1] == control[k]["last_issue_ns"]
        and len(t) == control[k]["rows"]
        and np.all(np.diff(t) > 0)
        and not ((data["side"] >= 0) & ~data["issued"]).any(),
        "STRENGTH_CLOCK",
    )
    opened = a.clock(t)
    need(
        np.array_equal(
            data["issued"], (opened[:, 0] & opened[:, level.AT]).numpy()
        ),
        "STRENGTH_ELIGIBLE",
    )
    x, tail = pc.design(data, prior, tail)
    replay = pc.score(data, x, beta, prior, year, archives["years"][k], control[k])
    need(replay == out["years"][k], "STRENGTH_ORIGINAL")
    pred, _ = level.conditional_close(x, beta, prior, data["probs"])
    return data, pred, x, tail


def measure(p, guard):
    out = read(p["parent_result"])
    archives = read(p["source"])
    control = read(p["baseline"])["years"]
    item = out["outputs"][pc.CK]
    state = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    signature = w.digest(state)
    prior = archives["prior"]
    need(
        signature == out["checkpoint_sha256"] and state["prior"].tolist() == [prior],
        "STRENGTH_CHECKPOINT",
    )
    beta = state["coefficients"]
    beta.setflags(write=False)
    tail = None
    data_by_year = {}
    lock = None
    years = {}
    for year, name in zip(base.YEARS, c.src.FILES, strict=True):
        if year == a.DEV[0]:
            need(
                set(data_by_year) == set(a.TRAIN)
                and set(guard["physical_payload_opens"]) == train_paths(p)
                and not guard["denied_attempts"],
                "STRENGTH_TRAIN_ONLY",
            )
            population = np.concatenate(
                [confidence(d["pred"][d["issued"]]) for d in data_by_year.values()]
            )
            cuts = boundaries(population)
            lock = h.publish(
                LIMITS_FILE,
                dict(
                    plan=ref(PLAN),
                    checkpoint=signature,
                    train_issues=len(population),
                    cuts=cuts,
                    opened_inputs=sorted(guard["physical_payload_opens"]),
                    dev_opened=False,
                ),
            )
            need(read(lock, LIMITS_FILE)["cuts"] == cuts, "STRENGTH_PERSIST")
            print("TRAIN_CUTOFFS_LOCKED", len(population), lock["sha256"], flush=True)
        need(year in a.TRAIN or (year in a.DEV and lock is not None), "STRENGTH_ORDER")
        data, pred, _, tail = replay_year(
            p, guard, year, name, archives, control, out, beta, tail
        )
        data_by_year[year] = dict(
            issue=data["issue"],
            raw=data["raw"],
            side=data["side"],
            issued=data["issued"],
            pred=pred,
        )
        del data
    for year, d in data_by_year.items():
        years[str(year)] = periods(d, year, prior, cuts, out["years"][str(year)])
    need(w.digest(state) == signature, "STRENGTH_STATE")
    result = dict(
        lock=lock,
        checkpoint_sha256=signature,
        years=years,
        outputs={},
        model_weights_unchanged=True,
        matched_first_and_turn=True,
        native_forwards=0,
        optimizer_updates=0,
        gradient_calls=0,
        training_authorized=False,
        dev_scored=True,
        dev_fit=False,
        selection=False,
        test_data_used=False,
        economic_edge_proven=False,
    )
    check_result(result, p)
    return result
