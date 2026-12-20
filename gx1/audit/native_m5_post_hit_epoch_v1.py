"""One paired post-hit TRAIN epoch. Every scheduled issue exactly once per variant."""

from pathlib import Path
import time

import numpy as np
import torch

from gx1.audit import native_m5_post_hit_training_v1 as post

w, a, h, task, need, read = post.w, post.a, post.h, post.task, post.need, post.read
ROLE = "pepoch"
STEPS = 1109
TAILS = {2021: (277, 199), 2022: (554, 225), 2023: (831, 28), 2024: (1109, 31)}
COLD = "57b6d9f40d8df34f1604b65cb07de686106dccc3ab73a8a65dd924b553ff7b1b"


def checkpoint(year):
    return w.CHECKPOINT if year == 2024 else f"PAIRED_STATE_{year}.npz"


def recipe():
    cfg = post.recipe()
    cfg.update(
        order="Exactly one chronological TRAIN epoch, 2021 through 2024. No padding.",
        full_epoch=True,
        checkpoint_after=[v[0] for v in TAILS.values()],
        updates_per_arm=STEPS,
    )
    return cfg


def visits(basis):
    seq = list(w.epoch_visits(basis, completed=0, stop=STEPS))
    need(
        basis["fit_rows"] == 283363
        and list(a.TRAIN) == list(TAILS)
        and all(epoch == 1 for _, epoch, *_ in seq)
        and [(yr, cursor, size) for cursor, _, yr, _, size in seq if size < a.B]
        == [(yr, *tail) for yr, tail in TAILS.items()]
        and sum(r[-1] for r in seq) == basis["fit_rows"],
        "ONE_EPOCH",
    )
    return [list(v) for v in seq]


def evaluation():
    # All forecasts use the issue clock alone. Future subsets describe errors only.
    return dict(
        fit="One final checkpoint only. No selection or refitting.",
        train="All matched TRAIN rows by year. Report 2024 and Q4 separately.",
        later="Reused DEV by month, 2025, 2026 H1, Q2 and June 2026. Latest first.",
        primary="Sequence +60 close vs +5 on all known unequal pairs. Conditional up Brier, log loss, AUC, balanced accuracy, up and down recall, call bias and separation.",
        comparison="Direct vs full TRAIN prior. Always UP and last known sign for accuracy. First hit is a proxy only for close. Also report compact.",
        first="Compare unchanged control and candidate on unique first hits at +60. Include first competing NLL, ambiguity, unresolved and missing counts.",
        reversal="Both ordered opposite boundary events at +60. Compare issued probabilities with INITIAL. Also score terminal direction on observed reversals and after unique or simultaneous first hit.",
        other="Issue to +5, then +5 to each M5 through +60. Exact equality uses three-way scoring. No local FLAT from equality. No guessing across gaps. All 288 leads trained.",
        decision="No scaling. Require lower direct Brier and log loss than TRAIN prior, AUC and balanced accuracy above 0.5, both recalls positive and lower reversal Brier vs INITIAL in both DEV years and latest quarter for encouraging evidence. Report first-hit deterioration and bias explicitly. No independent evidence or economic claim.",
        TEST=False,
    )


def sources(policy):
    return post.sources(policy) + [
        h.file_ref(Path(__file__).resolve()),
        h.file_ref(h.REPO / "tests/test_native_m5_post_hit_epoch_v1.py"),
    ]


def bind(policy, lane, tr, original):
    cold = read(lane["result"])
    cold_plan = read(lane["plan"])
    warm = read(cold_plan["previous_result"])
    post.require_replay(cold, warm)
    need(
        lane["result"]["sha256"] == COLD
        and cold["role"] == "pcold"
        and cold["exact_replay"]
        and cold["rows"] == 455
        and warm["rows"] == 967
        and cold["trajectory"] == tr
        and warm["role"] == "pwarm"
        and post.CK not in original["inputs"],
        "EPOCH_REHEARSAL",
    )
    files = original["inputs"].copy()
    need(
        set(files)
        == {
            *map(str, a.TRAIN),
            *a.TARGETS,
            "raw_tape",
            "feature_archive",
            a.SHARED_STATE,
            w.seq.STATE,
        }
        and all(files[k] == v for k, v in tr["inputs"].items()),
        "EPOCH_FRESH_START",
    )
    dev = policy[a.RESTORE.lower()]
    later = read(dev["plan"])
    need(
        later["name"] == a.RESTORE
        and later["years"] == list(a.DEV) == [2025, 2026]
        and later["data_result"] == original["data_result"]
        and later["snapshot"] == original["snapshot"]
        and later["inputs"]["raw_tape"] == files["raw_tape"]
        and not set(map(str, a.DEV)).intersection(files),
        "EPOCH_DEV_BOUNDARY",
    )
    tr.update(
        post_hit_recipe=recipe(),
        inputs=files.copy(),
        visits=visits(tr["basis"]),
        evaluation=evaluation(),
        dev_plan=dev["plan"],
        dev_result=dev["result"],
        rehearsal=cold_plan["previous_result"],
    )
    return tr, files


def complete_plan(plan):
    need(
        plan["trajectory"]["post_hit_recipe"] == recipe()
        and plan["updates_per_arm"] == STEPS,
        "EPOCH_PLAN",
    )
    plan.update(
        full_epoch=True,
        output_names=[checkpoint(yr) for yr in a.TRAIN],
        question="Does adding ordered reversal and closing direction supervision improve direction at the one-epoch checkpoint?",
        estimate="1109 paired steps at 12.0 to 13.5 seconds measured, about 4 hours before overhead. 6 hours internal. Frozen scoring separate.",
        stop="One visit per TRAIN row per version. Stop on drift, missing support, divergent paired masks, nonfinite state, guard failure or checkpoint mismatch. No DEV or TEST in this run.",
    )


def support(y, clock, index, size):
    start = index * a.B
    take = slice(start, start + size)
    end, outcome, present, crossed, side = (v[take] for v in y)
    opened = clock[take]
    need(len(end) == size and size == min(a.B, len(clock) - start), "EPOCH_BATCH_SIZE")
    first = post.path.risk._observed(end, outcome, opened)[0]
    second, _ = post.path.ordered.observed(
        end, outcome, opened, present, crossed.long()
    )
    counts = [int(first.sum()), int(second.sum()), int((side >= 0).sum())]
    need(min(counts) > 0, "EPOCH_EMPTY_COMPONENT")
    return counts


def prepare(p, guard, provider, initial):
    tape = task.native_train_tape(p, guard)
    retained = task.retained_rows(p, tape)
    data = {}
    checks = []
    previous = None
    for year in a.TRAIN:
        y, report = task.prepare_year(p, guard, year, tape, retained[year])
        need(report == initial["labels"][str(year)], "EPOCH_LABEL_REPLAY")
        pack, z, clock = w.partition(p, guard, year)
        rows = pack["source_rows"]
        issue = pack["issue_ns"]
        need(
            (
                previous is None
                or (int(rows[0]) > previous[0] and int(issue[0]) > previous[1])
            )
            and np.array_equal(provider.issue_ns[rows], issue)
            and task.target_digest(pack, clock, y) == report["label_sha256"]
            and all(
                torch.equal(u, v) for u, v in zip(a.tensors(z), y[:2], strict=True)
            ),
            "EPOCH_AXIS",
        )
        del z
        previous = int(rows[-1]), int(issue[-1])
        used = 0
        for no, _, yr, idx, size in p["trajectory"]["visits"]:
            if yr != year:
                continue
            need(no == len(checks) + 1 and idx * a.B == used, "EPOCH_VISIT")
            checks.append(support(y, clock, idx, size))
            used += size
        need(used == len(rows) == report["rows"], "EPOCH_COVERAGE")
        data[year] = (provider, pack, y, clock)
        print("EPOCH_VERIFIED", year, used, len(checks), flush=True)
    need(len(checks) == STEPS, "EPOCH_ALL_BATCHES")
    return data, checks


def save(p, guard, models, opts, cursor, year):
    name = checkpoint(year)
    tr = p["trajectory"]
    saved = w.snapshot(models, opts, cursor, tr)
    expected = w.digest(saved)
    output = a.save(p, name, saved)
    back = a.load_named(output["arrays"], guard, tuple(saved))
    del saved
    need(w.digest(back) == expected, "EPOCH_CHECKPOINT")
    w.restore(models, opts, back, cursor, tr, expected)
    return name, output, expected


def measure(p, guard):
    tr = p["trajectory"]
    need(
        p["role"] == ROLE
        and p["full_epoch"]
        and tr["visits"] == visits(p["basis"])
        and p["inputs"] == tr["inputs"]
        and post.CK not in p["inputs"],
        "EPOCH_ONLY",
    )
    initial = read(tr["initial_result"])
    reference, _, _ = task.year_reference(p, initial["labels"])
    need(
        w.digest({k: v.numpy() for k, v in reference.items()})
        == tr["reference_sha256"],
        "EPOCH_REFERENCE",
    )
    loaded, provider, old, _, _ = w.build(p, guard)
    del old
    models, opts = post.twins(loaded, reference)
    need(
        {k: w.digest(a.state_arrays(v)) for k, v in loaded.items()}
        == tr["initial_sha256"]
        and all(not opt.state for opt in opts.values()),
        "EPOCH_INITIAL",
    )
    data, checks = prepare(p, guard, provider, initial)
    outputs, states, steps, times = {}, {}, [], []
    for position in tr["visits"]:
        cursor, _, year, _, size = position
        start = time.monotonic()
        step = post.step(models, opts, data[year], cursor, position, full_epoch=True)
        need(
            step["control"]["support"] == checks[cursor - 1][0]
            and cursor == len(steps) + 1,
            "EPOCH_STEP",
        )
        steps.append(step)
        times.append(time.monotonic() - start)
        if size < a.B:
            need((cursor, size) == TAILS[year], "EPOCH_TAIL")
            name, outputs_record, state = save(p, guard, models, opts, cursor, year)
            outputs[name] = outputs_record
            states[str(year)] = state
            del data[year]
            print("EPOCH_CHECKPOINT", cursor, year, size, state, flush=True)
        if cursor <= 3 or cursor % 25 == 0:
            print(
                "EPOCH_TRAIN",
                cursor,
                year,
                size,
                round(times[-1], 3),
                round(sum(times), 2),
                flush=True,
            )
    rows = sum(v["visit"][-1] for v in steps)
    need(
        rows == p["basis"]["fit_rows"] == 283363
        and not data
        and len(steps) == p["updates_per_arm"] == STEPS
        and len(set(states.values())) == 4
        and torch.cuda.max_memory_reserved() <= w.f.cuda.core.LARGER_VRAM_MAX,
        "EPOCH_COMPLETE",
    )
    return dict(
        role=ROLE,
        trajectory=tr,
        steps=steps,
        cursor=STEPS,
        updates_per_arm=STEPS,
        optimizer_updates=4 * STEPS,
        checkpoint_sha256=states["2024"],
        checkpoint_cursor=STEPS,
        year_checkpoints=states,
        final_sha256=states["2024"],
        outputs=outputs,
        step_seconds=times,
        rows=rows,
        support_per_visit=checks,
        full_epoch=True,
        dev_scored=False,
        test_data_used=False,
        economic_edge_proven=False,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        scaling_authorized=False,
    )
