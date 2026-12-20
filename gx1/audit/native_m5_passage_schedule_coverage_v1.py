"""Coverage of the original 80 TRAIN batches under circular placements at INITIAL."""

import math
from pathlib import Path

import numpy as np
import torch

from gx1.audit import native_m5_passage_closed_signs_v1 as signs

m = signs.m
dx = m.dx
h, x, g, a, w = m.h, m.x, m.g, m.a, m.w
read, ref, need = m.read, m.ref, m.need
NAME = "M5_FIRST_PASSAGE_SCHEDULE_COVERAGE_20261220_001"
ROOT = h.EVIDENCE / NAME
PLAN = g.runner.side(NAME, "PLAN")
RUNTIME = g.runner.side(NAME, "RUNTIME")
QUALIFICATION = g.runner.side(NAME, "SOURCE_QUALIFICATION")
PARENT = dict(
    path=str(signs.ROOT / "TERMINAL.json"),
    sha256="4708b710a84e13ef909099b9eb3d30607c18f83f13b186e7d49b7100c0e3d48f",
)
TF = ("M5", "M15", "H1", "H4", "D1")
YEARS = tuple(map(str, a.TRAIN))
PARTS = ("visited", "unvisited")


def sources():
    return sorted(
        [
            *signs.sources(),
            ref(Path(__file__).resolve()),
            ref(h.REPO / "tests/test_native_m5_passage_schedule_coverage_v1.py"),
        ],
        key=lambda row: row["path"],
    )


def plan():
    h.head_clear(head := h.git("rev-parse", "HEAD"))
    runtime, qref = ref(RUNTIME), ref(QUALIFICATION)
    live, q = read(runtime), read(qref)
    g.cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    lane = policy[signs.NAME.lower()]
    old = x.m.closed(policy, signs.NAME, PARENT)
    prev = read(lane["plan"], signs.PLAN)
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    proof = goal["evidence"]["passage_closed_signs"]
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
        and signs.check_result(old, prev)
        and proof["decision"] == "NO_CONSISTENT_CONTINUATION_KEEP_CAUSAL_FACTS"
        and proof["scored"] == 238628
        and tuple(a.base.TIMEFRAMES) == TF
        and goal["bounded_training_control"]["state"] == "CONSUMED"
        and goal["bounded_training_control"]["training_authorized"] is False
        and prev["years"] == list(a.TRAIN)
        and prev["factory"]["prior"]["delay_bars"] == 1
        and prev["distance"] == prev["factory"]["prior"]["threshold"] == 0.5
        and prev["minutes"] == [60]
        and prev["maximum_native_forwards"] == 1029
        and prev["maximum_invocations"] == 1
        and prev["output_names"] == []
        and prev["training_authorized"]
        is prev["TEST_authorized"]
        is prev["selection"]
        is prev["dev_scored"]
        is False
        and prev["gradient_calls"]
        == prev["optimizer_updates"]
        == prev["sequence_forwards"]
        == 0,
        "COVERAGE_SCOPE",
    )
    changed = {
        str(h.REPO / s)
        for s in (
            "gx1/audit/native_m5_first_passage_sequence_forward_run_v1.py",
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
        "COVERAGE_SOURCE",
    )
    a.diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=signs.NAME
    )
    review = proof["initial_response_review"]
    initial = policy[a.INITIAL.lower()]["result"]
    history = read(prev["long_result"])
    continuation = read(history["plan"])
    short = continuation["previous_result"]
    first = read(short)
    start = read(first["plan"])
    inputs = {key: prev["inputs"][key] for key in (*YEARS, *a.TARGETS)}
    need(
        first["role"] == "scientific"
        and first["cursor"] == 32
        and first["rows"] == 8192
        and history["cursor"] == 80
        and history["rows"] == 20480
        and history["final_sha256"] == old["checkpoint_sha256"]
        and all(
            prev[k] == continuation[k] == start[k]
            for k in (
                "sequence_result",
                "scale_result",
                "data_result",
                "basis",
                "factory",
            )
        )
        and all(continuation["inputs"][k] == v for k, v in inputs.items())
        and all(start["inputs"][k] == inputs[k] for k in ("2021", a.TARGETS[0]))
        and all(read(initial)["outputs"][k]["arrays"] == inputs[k] for k in a.TARGETS)
        and review["inputs"]["step80"] == prev["long_result"]
        and review["inputs"]["sequence"] == prev["sequence_result"]
        and review["inputs"]["distance"] == prev["distance_result"]
        and review["train_counts"] == read(prev["sequence_result"])["train_counts"]
        and a.B == 256
        and a.base.H == 288
        and len(inputs) == 8,
        "COVERAGE_ARCHIVES",
    )
    rows = [read(prev["data_result"])["years"][k]["axis"]["rows"] for k in YEARS]
    extra = w.schedule(rows)["extra_batches"]
    need(
        rows == [70855, 70881, 70684, 70943]
        and continuation["trajectory"]["continuation"]["extra_batches"] == extra
        and [s["cursor"] for s in first["steps"] + history["steps"]]
        == list(range(1, 81))
        and [(s["year"], s["batch_index"]) for s in history["steps"]]
        == [(int(k), b) for k in YEARS for b in extra[k]]
        and all(prev["blocks"][k]["visited"] == prefix(k) + extra[k] for k in YEARS),
        "COVERAGE_ORDER",
    )
    controls = {
        part: {k: v["full"] for k, v in review["results"][part].items()}
        for part in PARTS
    }
    base = (
        a.risk.pooled_prior(torch.tensor(review["train_counts"])).log().float().double()
    )
    prior = 1 / (1 + math.exp(-float(base[1] - base[2])))
    need(prior == review["prior"], "COVERAGE_PRIOR")
    keep = (
        "execution",
        "years",
        "basis",
        "factory",
        "data_result",
        "scale_result",
        "sequence_result",
        "distance_result",
        "long_result",
        "blocks",
        "distance",
        "maximum_invocations",
        "output_names",
        "training_authorized",
        "TEST_authorized",
        "selection",
        "dev_scored",
        "gradient_calls",
        "optimizer_updates",
        "sequence_forwards",
    )
    return dict(
        {k: prev[k] for k in keep},
        name=NAME,
        source_commit=head,
        runtime=runtime,
        qualification=qref,
        metadata=dict(runtime=live),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_final=lane["final_archive"],
        parent_result=lane["result"],
        inputs=inputs,
        output_root=str(ROOT),
        initial_result=initial,
        long_plan=history["plan"],
        short_result=short,
        short_plan=first["plan"],
        years_rows=dict(zip(YEARS, rows, strict=True)),
        extra=extra,
        controls=controls,
        prior=prior,
        minutes=[1440],
        maximum_native_forwards=0,
        question="Does the INITIAL adjacent M5 direction score change sign with the coverage of the actual 80 TRAIN batches?",
        metrics="Negative derivative per issued row at the pooled prior through +1440. Contingencies are UP and DOWN after a positive, negative or omitted adjacent move. All other cells contribute zero. Replay each ordered support, all ten archived controls and source order. Freeze the 32 original 2021 batches, exclude each partial tail from rotations, rotate each exact annual 12-batch pattern over all remaining full positions. Count all products of the four shifts with equal weight. Report positive, ties and at least observed for extension and total. Descriptive only, no phase choice or significance test.",
        stop="No model loads or forwards, no optimizer or gradient calls, no DEV or TEST, no selection. Stop on any replay mismatch.",
        estimate="One CPU read of the eight TRAIN archives under the frozen runner. About one minute.",
    )


def prefix(year):
    return list(range(32)) if year == "2021" else []


def cells(sign, outcome):
    """Six counts per original batch, including a possible partial tail."""
    need(
        sign.shape == outcome.shape == (len(sign),)
        and len(sign) > 0
        and np.isin(sign, [0, 1, 2, 3]).all()
        and np.isin(outcome, [-1, 0, 1, 2, 3]).all(),
        "COVERAGE_AXIS",
    )
    sides = (outcome == 1) | (outcome == 2)
    i = np.flatnonzero(sides)
    group = np.where(sign[i] == 2, 0, np.where(sign[i] == 0, 2, 4))
    bins = 6 * (i // a.B) + group + (outcome[i] == 2)
    return np.bincount(bins, minlength=6 * math.ceil(len(sign) / a.B)).reshape(-1, 6)


def rotations(full, skip, chosen):
    """Equal weight on every shift including the original at zero."""
    n = len(full) - skip
    offsets = np.array(chosen, dtype=np.int64) - skip
    need(
        0 <= skip < len(full)
        and len(chosen) > 0
        and 0 <= min(offsets) <= max(offsets) < n
        and len(set(chosen)) == len(chosen),
        "COVERAGE_GRID",
    )
    ids = skip + (offsets + np.arange(n)[:, None]) % n
    need(
        np.array_equal(ids[0], chosen)
        and np.all(np.bincount(ids.ravel() - skip) == len(chosen)),
        "COVERAGE_BALANCE",
    )
    return full[ids].sum(1)


def describe(counts, n, prior):
    a1, b, c, d = map(int, counts[:4])
    need(
        n > 0 and counts.shape == (6,) and (counts >= 0).all() and counts.sum() <= n,
        "COVERAGE_COUNTS",
    )
    return dict(
        total_rows=n,
        counts=counts.tolist(),
        unique=int(counts.sum()),
        valid=a1 + b + c + d,
        descent=((a1 - c) - prior * (a1 + b - c - d)) / n,
    )


def keys(counts, prior):
    # Exact integer numerators for the binary64 prior. Object integers prevent
    # overflow even when comparing different years with cancelling signs.
    num, den = prior.as_integer_ratio()
    pos, neg, down, reverse = counts[..., :4].astype(object).T
    return den * (pos - down) - num * (pos + neg - down - reverse)


def distribution(phases, fixed, rows, prior):
    """Count all combinations exactly by sorting pair sums on one side."""
    ref = describe(fixed + sum(c[0] for c in phases), rows, prior)
    series = [keys(v, prior) for v in phases]
    need(len(series) in (1, 4), "COVERAGE_YEARS")
    if len(series) == 1:
        left, right = series[0], np.array([0], dtype=object)
    else:
        left = np.add.outer(series[0], series[1]).ravel()
        right = np.add.outer(series[2], series[3]).ravel()
    left = left + keys(fixed, prior)
    observed = left[0] + right[0]
    right.sort()
    count = len(left) * len(right)

    def below(value, side):
        return int(np.searchsorted(right, value - left, side=side).sum(dtype=np.int64))

    lo, hi = below(observed, "left"), below(observed, "right")
    negative, nonpositive = below(0, "left"), below(0, "right")
    den = prior.as_integer_ratio()[1]
    scores = [np.array(v, dtype=float) / den for v in series]
    need(
        0 <= lo < hi <= count
        and 0 <= negative <= nonpositive <= count
        and abs(observed / den / rows - ref["descent"]) < 1e-15,
        "COVERAGE_EXACT",
    )
    return dict(
        actual=ref,
        placements=count,
        positive=count - nonpositive,
        zero=nonpositive - negative,
        at_least_actual=count - lo,
        equal_actual=hi - lo,
        mean=(keys(fixed, prior) / den + sum(float(v.mean()) for v in scores)) / rows,
        sd=math.sqrt(sum(float(v.var()) for v in scores)) / rows,
    )


def report(p, ledger):
    prior = p["prior"]
    empty = np.zeros(6, dtype=np.int64)
    total = empty.copy()
    phases = []
    sums = {part: [] for part in PARTS}
    years = {}
    ordered = []
    steps = read(p["short_result"])["steps"] + read(p["long_result"])["steps"]

    def replay(part, k, counts, n):
        actual = describe(counts, n, prior)
        old = p["controls"][part][k]
        need(
            all(
                actual[f] == old[f] for f in ("counts", "valid", "unique", "total_rows")
            )
            and abs(actual["descent"] - old["descent"]) < 1e-15,
            "COVERAGE_REPLAY",
        )
        return actual

    for k in YEARS:
        n = p["years_rows"][k]
        full, tail = divmod(n, a.B)
        c = np.asarray(ledger[k]["cells"], dtype=np.int64)
        use = p["blocks"][k]["visited"]
        skip = len(prefix(k))
        need(
            c.shape == (full + int(tail > 0), 6)
            and (c >= 0).all()
            and (c[:full].sum(1) <= a.B).all()
            and c[full:].sum() <= tail
            and use == prefix(k) + p["extra"][k]
            and len(use) == skip + 12,
            "COVERAGE_FULL",
        )
        for i, support in zip(use, ledger[k]["support"], strict=True):
            actual = steps[len(ordered)]
            need(
                actual["support"] == support > 0
                and actual["cursor"] == len(ordered) + 1,
                "COVERAGE_SUPPORT",
            )
            ordered.append(
                dict(
                    cursor=len(ordered) + 1,
                    year=int(k),
                    batch_index=i,
                    support=support,
                    **describe(c[i], a.B, prior),
                )
            )
        annual = c.sum(0)
        total += annual
        drawn = c[use].sum(0)
        other = annual - drawn
        sums["visited"].append(drawn)
        sums["unvisited"].append(other)
        rot = rotations(c[:full], skip, p["extra"][k])
        phases.append(rot)
        fixed = c[:skip].sum(0)
        if skip:
            initial = fixed
        need(
            np.array_equal(fixed + rot[0], drawn)
            and np.array_equal(rot.sum(0), 12 * c[skip:full].sum(0)),
            "COVERAGE_UNIFORM",
        )
        years[k] = dict(
            full_batches=full,
            tail_rows=tail,
            visited=replay("visited", k, drawn, len(use) * a.B),
            unvisited=replay("unvisited", k, other, n - len(use) * a.B),
            extension=distribution([rot], empty, 12 * a.B, prior),
            with_prefix=distribution([rot], fixed, len(use) * a.B, prior)
            if skip
            else None,
        )
    n = sum(p["years_rows"].values())
    used = replay("visited", "all", sum(sums["visited"]), 80 * a.B)
    rest = replay("unvisited", "all", sum(sums["unvisited"]), n - 80 * a.B)
    both = distribution(phases, initial, 80 * a.B, prior)
    need(
        len(ordered) == 80
        and both["actual"] == used
        and both["placements"] == 244 * 276 * 276 * 277,
        "COVERAGE_PRODUCT",
    )
    return dict(
        years=years,
        ordered=ordered,
        prefix=describe(initial, 32 * a.B, prior),
        extension=distribution(phases, empty, 48 * a.B, prior),
        combined=both,
        unvisited=rest,
        train=describe(total, n, prior),
    )


def check_result(out, p):
    source = read(p["long_result"])
    previous = read(p["distance_result"])
    need(
        p["parent_terminal"] == PARENT
        and p["minutes"] == [1440]
        and set(p["inputs"]) == set((*YEARS, *a.TARGETS))
        and out["checkpoint_sha256"] == source["final_sha256"]
        and out["model_weights_unchanged"] is out["reference_replay"] is True
        and out["checkpoint_loaded"]
        is out["training_authorized"]
        is out["selection"]
        is out["dev_scored"]
        is out["test_data_used"]
        is out["economic_edge_proven"]
        is False
        and out["native_forwards"]
        == p["maximum_native_forwards"]
        == out["sequence_forwards"]
        == out["gradient_calls"]
        == out["optimizer_updates"]
        == 0
        and out["source_sha256"]["visited"] == source["visited_rows_sha256"]
        and all(
            out["source_sha256"][part] == previous[part]["source_rows_sha256"]
            and all(
                out["ledger"][k][part]
                == previous["years"][k][part]["source_rows_sha256"]
                for k in YEARS
            )
            for part in PARTS
        )
        and out["summary"] == report(p, out["ledger"]),
        "COVERAGE_RESULT",
    )
    return True


@torch.no_grad()
def measure(p, guard):
    torch.set_num_threads(1)
    ledger = {}
    axes = {part: [] for part in PARTS}
    for year in a.TRAIN:
        k = str(year)
        pack, z, opened = w.partition(p, guard, year)
        end, outcome = a.tensors(z)
        c = cells(pack["current_sign"], z["outcome"])
        visited = np.zeros(len(end), dtype=bool)
        support = []
        for i in p["blocks"][k]["visited"]:
            sl = slice(i * a.B, (i + 1) * a.B)
            visited[sl] = True
            use, _ = a.risk._observed(end[sl], outcome[sl], opened[sl])
            support.append(int(use.sum()))
        need(
            len(end) == p["years_rows"][k] and visited.sum() == a.B * len(support),
            "COVERAGE_ROWS",
        )
        row = ledger[k] = dict(cells=c.tolist(), support=support)
        for part, mask in zip(PARTS, (visited, ~visited), strict=True):
            rows = pack["source_rows"][mask]
            row[part] = dx.sha(rows)
            axes[part].append(rows)
        del pack, z, opened
    out = dict(
        ledger=ledger,
        summary=report(p, ledger),
        source_sha256={k: dx.sha(np.concatenate(v)) for k, v in axes.items()},
        checkpoint_sha256=read(p["long_result"])["final_sha256"],
        checkpoint_loaded=False,
        model_weights_unchanged=True,
        reference_replay=True,
        training_authorized=False,
        selection=False,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        native_forwards=0,
        sequence_forwards=0,
        gradient_calls=0,
        optimizer_updates=0,
    )
    check_result(out, p)
    return out
