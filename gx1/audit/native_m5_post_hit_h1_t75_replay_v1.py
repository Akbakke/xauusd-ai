"""Replay the preissued touch logits at their original CUDA geometry and probe size."""

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_h1_t75_probe_v1 as parent

base, score = parent.base, parent.base.score
h, diag, ref, read, need = parent.h, parent.diag, parent.ref, parent.read, parent.need
boot, cuda, a = parent.boot, score.cuda, score.a
NAME = "M5_FIRST_PASSAGE_POST_HIT_H1_T75_REPLAY_20261224_001"
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (
    score.fit.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME")
)
PARENT = dict(
    path=str(parent.ROOT / "TERMINAL.json"),
    sha256="bdedcfa07a18dc408365af21700ee1c55c37ad70d3a783a8289990dc1807c5fc",
)


def protocol():
    return dict(
        scope="Frozen CUDA replay against H1_T75_SCORE 002 and the CPU probe. No outcomes or updates.",
        fields=parent.protocol()["fields"],
        max_logit_error=parent.protocol()["max_logit_error"],
        gate={
            "question": "Does the failed three-row CPU replay recur on the original CUDA device, and do original-size CUDA batches reproduce the preissued forecasts exactly?",
            "control": "Use the same six final models, ten input files and nine fixed times as H1_T75_PROBE 002. No labels. Require exact score logits throughout each original batch containing the first, middle and last issue. Separately run the same three-row gradient probes on CUDA with the unchanged tolerance, both logit paths and signed difference. Compare the observed features and gap split with CPU. Maximum 24 forwards and 18 input derivative calls. The original CPU finding stands.",
            "stop": "Stop on nonfinite values, changed state, missing paths, changed signs, gradient probe errors above 1e-5 or any deviation on the original CUDA inference slices. Report native versus three-row replay separately. No altered probabilities, outcome access, training, selection, DEV, TEST, trading or scale.",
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
    lane = base.check.closed(policy, parent.NAME, PARENT)
    previous, cpu = read(lane["plan"]), read(lane["result"])
    original = read(previous["parent_plan"])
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
        and program["decade"]["h1_t75_replay_gate"] == protocol()["gate"]
        and not program["launch_authority"]
        and not program["decade"]["scaling_authorized"]
        and not program["regime_robustness"]["scale_authority"]
        and lane["result"] == program["decade"]["h1_t75_probe_evidence"]
        and cpu["plan"] == lane["plan"]
        and cpu["source_unchanged"]
        and cpu["decision"] == parent.verdict(cpu["pages"])
        and cpu["decision"]["status"] == "UNRESOLVED"
        and previous["protocol"] == parent.protocol()
        and previous["parent_terminal"] == parent.PARENT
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
        lane["final_archive"], lane["plan"], "FINAL", name=parent.NAME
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
        maximum_native_forwards=24,
    )


def windows(n):
    ids = np.array([0, n // 2, n - 1])
    parts = [s for s in a.batches(n) if ((ids >= s.start) & (ids < s.stop)).any()]
    need(len(parts) == 3, "T75_REPLAY_BATCHES")
    return ids, parts


def decision(pages):
    checked = parent.verdict(pages)
    stops = list(checked["stops"])
    for year, items in pages.items():
        for arm, item in items.items():
            if not item["exact"]:
                stops.append(year + "_" + arm + "_native")
            if not item["same_paths"]:
                stops.append(year + "_" + arm + "_contact")
    return dict(status="UNRESOLVED" if stops else "CONTACT_ONLY", stops=stops)


def check_result(out, p):
    cpu = read(p["parent_result"])
    need(
        p["protocol"] == protocol()
        and p["output_names"] == []
        and out["native_forwards"] == p["maximum_native_forwards"] == 24
        and out["gradient_calls"] == 18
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
    for year, items in out["pages"].items():
        _, parts = windows(p["folds"][year]["axis"]["rows"])
        for arm, v in items.items():
            ref_cpu = cpu["pages"][year][arm]
            need(
                v["split"] == ref_cpu["split"]
                and v["same_paths"] == (v["paths"] == ref_cpu["paths"])
                and v["native_rows"] == sum(s.stop - s.start for s in parts)
                and v["exact"] == (v["native_error"] == 0.0),
                "T75_REPLAY_MATCH",
            )
    return True


def measure(p, guard):
    a.reset()
    cpu = read(p["parent_result"])["pages"]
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
        ids, parts = windows(len(rows))
        raw = provider.gather(rows[ids], max_rows=a.B)
        pages[y] = {}
        for arm, key in zip(score.metrics.ARMS, score.train.KEYS, strict=True):
            model = pairs[y].pop(key).to(device).eval()
            before = a.state_arrays(model)
            expected = saved[arm + "_fresh"]
            errors = []
            with torch.no_grad():
                for sl in parts:
                    result, n = score.forecast(
                        model,
                        provider,
                        rows[sl],
                        a.clock(issue[sl]),
                        shared=key == "sequence",
                    )
                    calls += n
                    errors.append(float(np.max(np.abs(result["fresh"] - expected[sl]))))
            item = parent.probe(model, raw, provider, expected, ids)
            calls += 1
            a.bookend(model, before)
            item.update(
                exact=max(errors) == 0.0,
                native_error=max(errors),
                native_rows=sum(s.stop - s.start for s in parts),
                same_paths=item["paths"] == cpu[y][arm]["paths"],
            )
            pages[y][arm] = item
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
        gradient_calls=18,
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
