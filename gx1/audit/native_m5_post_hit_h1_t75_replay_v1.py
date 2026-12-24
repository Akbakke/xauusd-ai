"""Check fixed CUDA geometry against the isolated tie and all historical tails."""

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_h1_t75_probe_v1 as parent

base, score = parent.base, parent.base.score
h, diag, ref, read, need = parent.h, parent.diag, parent.ref, parent.read, parent.need
boot, cuda, a = parent.boot, score.cuda, score.a
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_REPLAY_20261224_003"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PREVIOUS = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_REPLAY_20261224_002"
PARENT = dict(
    path=str(h.EVIDENCE / PREVIOUS / "TERMINAL.json"),
    sha256="a59e9e7a88490d2148eed0aae0ea6381f13056d6988aef5807a5662d97a89f52",
)


def protocol():
    return dict(
        scope="Fixed-size inference, 256 slots. No gradients, outcomes or updates.",
        fields=parent.protocol()["fields"],
        max_logit_error=parent.protocol()["max_logit_error"],
        gate={
            "question": "Does fixed 256-row evaluation restore the preissued ranking of the 2024 near-tie and keep a single M5 issue identical to the same row among other inputs?",
            "control": "Keep the six frozen models, ten inputs and prior four probes per model. Fill unused slots with the first available feature row after gather, discard padding and take no gradients. Compare each single forecast exactly with a 256-row batch containing only earlier neighbours. Verify every final partial batch and the original one-row minimum-gap failure per model. Maximum 60 calls, no outcome arrays.",
            "stop": "Require the original isolated mismatch only for the 2024 control at its closest pair. Require exact logits on all 24 fixed versus mixed comparisons and preissued full-size probes, unchanged first-side signs including ties and absolute error at most 1e-5 for all affected tail rows. No changes to old forecasts, threshold, weights, training, scale, DEV, TEST or trading. This is solely a prospective inference check.",
        },
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q, live, policy = read(ref(QUALIFICATION)), read(ref(RUNTIME)), read(ref(h.POLICY))
    host = read(q["host_observation"])
    boot.require_idle_queue(host["observation"], q["queued_maintenance"])
    cuda.core.future_cuda_require_runtime(live)
    work = policy["current_work"]
    goal = work["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    lane = base.check.closed(policy, PREVIOUS, PARENT)
    previous, prior = read(lane["plan"]), read(lane["result"])
    original = read(read(read(previous["parent_plan"])["parent_plan"])["parent_plan"])
    need(
        work["latest_terminal"] == PARENT
        and q["name"] == NAME
        and q["source_commit"] == live["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["protocol"] == protocol()
        and q["cases_passed"] > 0
        and not q["real_models_or_data_loaded"]
        and q["sources"]
        and all(ref(h.typed(s)) == s for s in q["sources"])
        and host["blocker_count"] == 0
        and not host["training_authority"]
        and all(
            host["boot"][k] == live[k]
            for k in ("physical_windows_boot_id", "wsl_boot_id")
        )
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["h1_t75_fixed_gate"] == protocol()["gate"]
        and not program["launch_authority"]
        and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and lane["result"] == program["decade"]["h1_t75_replay_002_evidence"]
        and prior["plan"] == lane["plan"]
        and prior["source_unchanged"]
        and prior["decision"]["stops"] == ["2024_control_single_stress"]
        and prior["decision"]["status"] == "UNRESOLVED"
        and previous["protocol"]["gate"] == program["decade"]["h1_t75_isolation_gate"]
        and previous["parent_terminal"]["sha256"]
        == "75bf0c8fbc468e5dff1dfedc57befea5baaa1c61932ec01f4a0c5bee3f092b70"
        and original["folds"] == previous["folds"]
        and len(previous["inputs"]) == 10
        and original["execution"]["guard_limits"] == cuda.GUARD_LIMITS
        and original["cublas_workspace_config"] == ":4096:8"
        and all(
            original["metadata"]["runtime"][k] == live[k]
            for k in ("gpu", "library_versions")
        ),
        "T75_REPLAY_SCOPE",
    )
    diag.context.archive_verified(
        lane["final_archive"], lane["plan"], "FINAL", name=PREVIOUS
    )
    return dict(
        previous,
        name=NAME,
        output_root=str(ROOT),
        source_commit=head,
        qualification=ref(QUALIFICATION),
        parent_terminal=PARENT,
        parent_plan=lane["plan"],
        parent_result=lane["result"],
        parent_final=lane["final_archive"],
        expected_boot=host["boot"],
        protocol=protocol(),
        evidence=[
            *previous["evidence"],
            previous["parent_plan"],
            previous["parent_terminal"],
            previous["parent_result"],
            q["host_observation"],
            ref(RUNTIME),
        ],
        execution=original["execution"],
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        cublas_workspace_config=":4096:8",
        maximum_native_forwards=60,
    )


def compare(actual, expected):
    need(
        actual.shape == expected.shape == (len(expected), 2)
        and np.isfinite(actual).all()
        and np.isfinite(expected).all(),
        "T75_REPLAY_LOGITS",
    )
    gap = actual[:, 0] - actual[:, 1]
    ref_gap = expected[:, 0] - expected[:, 1]
    prob = score.blocks.prob
    return dict(
        rows=len(gap),
        logit_error=float(np.max(np.abs(actual - expected))),
        probability_error=float(np.max(np.abs(prob(actual) - prob(expected)))),
        changed=int(np.sum(np.sign(gap) != np.sign(ref_gap))),
        ties=int(np.sum(gap == 0)),
        original_ties=int(np.sum(ref_gap == 0)),
    )


def decision(pages):
    stops = []
    for year, items in pages.items():
        for arm, tests in items.items():
            for name, item in tests.items():
                if name == "original_single":
                    tie = int((year, arm) == ("2024", "control"))
                    ok = (
                        item["changed"] == item["ties"] == tie
                        and item["original_ties"] == 0
                        and item["logit_error"] <= protocol()["max_logit_error"]
                    )
                else:
                    limit = protocol()["max_logit_error"] if name == "tail" else 0.0
                    ok = (
                        item["logit_error"] <= limit
                        and not item["changed"]
                        and item["ties"] == item["original_ties"]
                    )
                if not ok:
                    stops.append(f"{year}_{arm}_{name}")
    return dict(status="UNRESOLVED" if stops else "FIXED_GEOMETRY_ONLY", stops=stops)


def check_result(out, p):
    need(
        p["protocol"] == protocol()
        and p["output_names"] == []
        and out["native_forwards"] == p["maximum_native_forwards"] == 60
        and out["gradient_calls"] == 0
        and out["model_weights_unchanged"]
        and out["rng_unchanged"]
        and out["decision"] == decision(out["pages"])
        and 0 < out["cuda_peak_reserved_bytes"] <= cuda.core.LARGER_VRAM_MAX
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "training_authorized",
                "test_data_used",
                "dev_scored",
                "selection",
                "scaling_authorized",
                "independent_confirmation",
                "economic_edge_proven",
            )
        ),
        "T75_REPLAY_RESULT",
    )
    need(set(out["pages"]) == set(score.metrics.YEARS), "T75_REPLAY_YEARS")
    for y, items in out["pages"].items():
        sizes = dict(
            original_single=1,
            neighbours=4,
            original_full=2,
            stress=1,
            tail_single=1,
            tail=p["folds"][y]["axis"]["rows"] % a.B,
        )
        need(
            set(items) == set(score.metrics.ARMS)
            and all(
                {k: v["rows"] for k, v in tests.items()} == sizes
                for tests in items.values()
            ),
            "T75_REPLAY_MATCH",
        )
    return True


@torch.no_grad()
def isolate(model, provider, rows, history, expected, shared):
    n = len(rows)
    tail = n % a.B
    stress = int(np.argmin(np.abs(expected[:, 0] - expected[:, 1])))
    ids = [0, n // 2, stress, n - 1]
    need(tail and ids[1] < n - tail, "T75_REPLAY_STRESS_POSITION")
    raw = provider.gather(rows[stress : stress + 1], max_rows=a.B)
    device = next(model.parameters()).device
    _, hidden = model(**{k: torch.from_numpy(v).to(device) for k, v in raw.items()})
    old = model.readout.fresh(hidden[:, 0], shared=shared).double().cpu().numpy()
    calls = 1

    def fixed(indices):
        nonlocal calls
        calls += 1
        return score.fixed_touches(model, provider, indices, shared=shared)

    singles, neighbours = [], []
    for i in ids:
        index = i % a.B
        batch = history.copy()
        batch[index] = rows[i]
        singles.append(fixed(rows[i : i + 1])[0])
        neighbours.append(fixed(batch)[index])
    singles = np.stack(singles)
    end = fixed(rows[-tail:])
    return dict(
        original_single=compare(old, expected[stress : stress + 1]),
        neighbours=compare(singles, np.stack(neighbours)),
        original_full=compare(singles[:2], expected[ids[:2]]),
        stress=compare(
            singles[2:3],
            expected[stress : stress + 1]
            if stress < n - tail
            else end[[stress - (n - tail)]],
        ),
        tail_single=compare(singles[-1:], end[-1:]),
        tail=compare(end, expected[-tail:]),
    ), calls


def measure(p, guard, *, job=None):
    source = parent.parent if job is None else job.parent
    inspect = isolate if job is None else job.isolate
    a.reset()
    provider = base.check.load_provider(p, "archive", guard)
    pairs = {y: score.restore(p, guard, provider, y)[0] for y in score.metrics.YEARS}
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=score.pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    pages, calls = {}, 0
    for y, file in zip(score.metrics.YEARS, source.FILES, strict=True):
        rows, issue = base.check.axis_rows(
            p["folds"][y]["axis"], int(y), provider, False
        )
        saved = base.forecasts(p["inputs"][file], guard)
        need(
            np.array_equal(rows, saved["rows"])
            and np.array_equal(issue, saved["issue"]),
            "T75_REPLAY_TIME",
        )
        history = np.flatnonzero(provider.input_ready[: rows[0]])[-a.B :]
        need(
            len(history) == a.B and (provider.issue_ns[history] < issue[0]).all(),
            "T75_REPLAY_HISTORY",
        )
        pages[y] = {}
        for arm, key in zip(score.metrics.ARMS, score.train.KEYS, strict=True):
            model = pairs[y].pop(key).to(device).eval()
            before = a.state_arrays(model)
            expected = saved[arm + "_fresh"]
            pages[y][arm], n = inspect(
                model, provider, rows, history, expected, key == "sequence"
            )
            calls += n
            a.bookend(model, before)
            del model, before
    need(
        torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and h.current_live_boot() == p["expected_boot"],
        "T75_REPLAY_BOOKEND",
    )
    out = dict(
        pages=pages,
        decision=decision(pages) if job is None else job.decision(pages),
        native_forwards=calls,
        gradient_calls=sum(
            len(item.get("paths", {})) for arms in pages.values() for item in arms.values()
        ),
        model_weights_unchanged=True,
        rng_unchanged=True,
        optimizer_updates=0,
        training_authorized=False,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        test_data_used=False,
        dev_scored=False,
        selection=False,
        scaling_authorized=False,
        independent_confirmation=False,
        economic_edge_proven=False,
    )
    (check_result if job is None else job.check_result)(out, p)
    return out
