"""Check a single M5 forecast and isolate its neighbours at the original CUDA size."""

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_h1_t75_probe_v1 as parent

base, score = parent.base, parent.base.score
h, diag, ref, read, need = parent.h, parent.diag, parent.ref, parent.read, parent.need
boot, cuda, a = parent.boot, score.cuda, score.a
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_REPLAY_20261224_002"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PREVIOUS = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_REPLAY_20261224_001"
PARENT = dict(
    path=str(h.EVIDENCE / PREVIOUS / "TERMINAL.json"),
    sha256="75bf0c8fbc468e5dff1dfedc57befea5baaa1c61932ec01f4a0c5bee3f092b70",
)


def protocol():
    return dict(
        scope="Frozen CUDA inference by row and geometry. No gradients, outcomes or updates.",
        fields=parent.protocol()["fields"],
        max_logit_error=parent.protocol()["max_logit_error"],
        gate={
            "question": "Is there a change in either frozen logit when all neighbouring issues are replaced by real earlier inputs at fixed original size and position? Does a single M5 issue keep its side?",
            "control": "Only the ten previously bound inputs. No outcomes. Same CUDA device and weights as 001. Use the original first, middle and last issues, plus the first minimum absolute preissued UP minus DOWN logit per year and arm as an unlabeled stress check, never as a rule. Check exact input equality. At each of four positions per model use only the queried input alone, then keep its original slot and batch size with every other row from the last ready issues before this year. Also compare the same three-row probes with gradients off. Maximum 54 forwards, no derivatives.",
            "stop": "Require exact reproduction of both logits after replacing neighbours. Record single and three-row differences separately against the unchanged 1e-5 limit, including maximum probability errors, changed directions and ties. Any failed check remains unresolved. No changes to outputs or model, selection, trading, DEV, TEST, or scale.",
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
    original = read(read(previous["parent_plan"])["parent_plan"])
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
        and program["decade"]["h1_t75_isolation_gate"] == protocol()["gate"]
        and not program["launch_authority"]
        and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and lane["result"] == program["decade"]["h1_t75_replay_evidence"]
        and prior["plan"] == lane["plan"]
        and prior["source_unchanged"]
        and all(
            v["exact"]
            and v["native_error"] == 0
            and v["same_calls"]
            and v["same_paths"]
            for pair in prior["pages"].values()
            for v in pair.values()
        )
        and prior["decision"]["status"] == "UNRESOLVED"
        and previous["protocol"]["gate"] == program["decade"]["h1_t75_replay_gate"]
        and previous["parent_terminal"]["sha256"]
        == "bdedcfa07a18dc408365af21700ee1c55c37ad70d3a783a8289990dc1807c5fc"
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
        maximum_native_forwards=54,
    )


def slot(n, i):
    start = (i // a.B) * a.B
    return min(a.B, n - start), i - start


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
                limit = (
                    0.0
                    if name.startswith("neighbours")
                    else protocol()["max_logit_error"]
                )
                if (
                    item["logit_error"] > limit
                    or item["changed"]
                    or item["ties"]
                    or item["original_ties"]
                ):
                    stops.append(f"{year}_{arm}_{name}")
    return dict(status="UNRESOLVED" if stops else "SAMPLE_ONLY", stops=stops)


def check_result(out, p):
    need(
        p["protocol"] == protocol()
        and p["output_names"] == []
        and out["native_forwards"] == p["maximum_native_forwards"] == 54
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
    sizes = dict(triple=3, single=3, single_stress=1, neighbours=3, neighbours_stress=1)
    need(
        set(out["pages"]) == set(score.metrics.YEARS)
        and all(
            set(items) == set(score.metrics.ARMS)
            and all(
                {k: v["rows"] for k, v in tests.items()} == sizes
                for tests in items.values()
            )
            for items in out["pages"].values()
        ),
        "T75_REPLAY_MATCH",
    )
    return True


@torch.no_grad()
def isolate(model, provider, rows, history, expected, shared):
    calls = 0

    def predict(raw):
        nonlocal calls
        calls += 1
        device = next(model.parameters()).device
        _, hidden = model(**{k: torch.from_numpy(v).to(device) for k, v in raw.items()})
        return model.readout.fresh(hidden[:, 0], shared=shared).double().cpu().numpy()

    n = len(rows)
    stress = int(np.argmin(np.abs(expected[:, 0] - expected[:, 1])))
    ids = [0, n // 2, n - 1, stress]
    triple = provider.gather(rows[ids[:3]], max_rows=a.B)
    result = dict(triple=compare(predict(triple), expected[ids[:3]]))
    single, neighbours = [], []
    for j, i in enumerate(ids):
        size, index = slot(n, i)
        batch = history[-size:].copy()
        batch[index] = rows[i]
        alone = provider.gather(rows[i : i + 1], max_rows=a.B)
        mixed = provider.gather(batch, max_rows=a.B)
        need(
            all(
                np.array_equal(v[0], mixed[k][index])
                and (j == 3 or np.array_equal(v[0], triple[k][j]))
                for k, v in alone.items()
            ),
            "T75_REPLAY_INPUT",
        )
        single.append(predict(alone)[0])
        neighbours.append(predict(mixed)[index])
    for name, values in (("single", single), ("neighbours", neighbours)):
        result[name] = compare(np.stack(values[:3]), expected[ids[:3]])
        result[name + "_stress"] = compare(np.stack(values[3:]), expected[ids[3:]])
    return result, calls


def measure(p, guard):
    a.reset()
    provider = base.check.load_provider(p, "archive", guard)
    pairs = {y: score.restore(p, guard, provider, y)[0] for y in score.metrics.YEARS}
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=score.pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    pages, calls = {}, 0
    for y, file in zip(score.metrics.YEARS, parent.parent.FILES, strict=True):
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
            pages[y][arm], n = isolate(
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
        decision=decision(pages),
        native_forwards=calls,
        gradient_calls=0,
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
    check_result(out, p)
    return out
