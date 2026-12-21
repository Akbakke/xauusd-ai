"""Read-only checks of the frozen 2015-24 sequence model and TRAIN coverage."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
import pandas as pd
import torch

from gx1.audit import native_m5_post_hit_ten_training_v1 as ten
from gx1.audit import native_m5_post_hit_strength_v1 as strength
from gx1.features import micro_structure_v1 as micro

init, a, w, h, read, ref, need = ten.init, ten.a, ten.w, ten.h, ten.read, ten.ref, ten.need
diag, boot, decade = init.diag, ten.boot, init.decade
NAME = "M5_FIRST_PASSAGE_POST_HIT_TEN_AUDIT_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = ten.run.side(NAME, "PLAN")
QUALIFICATION = ten.run.side(NAME, "SOURCE_QUALIFICATION")
PARENT_NAME = boot.TEN_RESUME
PARENT = dict(path=str(h.EVIDENCE / PARENT_NAME / "TERMINAL.json"),
              sha256="3d6a92e6b429d4045fe74a3e0315090edad8aee4822dec1f80f3c8194dc00573")
FINAL = "4e92b6b6ce46c0b56d25e12eb0cf9009753bd7a3062eb778399058b592117fb0"
STEP = decade.features.BAR_NS


def protocol():
    return dict(
        scope="CPU, final weights only. Restore model and AdamW slots. Preserve and rehash CUDA RNG bytes on CPU. No refit or updates.",
        coverage="All 708466 TRAIN issues. Current closed bar per timeframe, including declared weekly closure, other absent M5 slots and stale tails. Finite and observed range fields separately. Explain unknown +5 to +60 outcomes by year and local session.",
        checks="First, middle and final issue of each year. Validate issued probabilities, clock and direct direction against both encodings. No score-based selection.",
        limitation="TRAIN diagnostics only. Unaccounted intervals may be regular breaks or holidays. They do not prove a vendor error. No DEV, TEST, economic claim or scaling.")


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    p = read(ref(h.POLICY))
    node = p["current_work"]["direction_low_adverse_work"]
    lane = p[PARENT_NAME.lower()]
    t = read(PARENT)
    prev = read(t["plan"], ten.run.side(PARENT_NAME, "PLAN"))
    r = read(t["result"], h.EVIDENCE / PARENT_NAME / "RESULT.json")
    tr = prev["trajectory"]
    origin = read(tr["initial_plan"], init.PLAN)
    need(q["name"] == NAME and q["protocol"] == protocol() and q["source_commit"] == head
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and not q["real_models_or_data_loaded"] and q["sources"]
         and all(ref(h.typed(x)) == x for x in q["sources"]), "TEN_AUDIT_SOURCES")
    need(lane == node[PARENT_NAME.lower()] and lane["terminal"] == PARENT
         and t["status"] == "COMPLETE" and lane["state"] == "COMPLETE_CONSUMED"
         and t["exit_code"] == t["remaining_invocations"] == lane["remaining_invocations"] == 0
         and t["plan"] == lane["plan"] == r["plan"] and t["result"] == lane["result"]
         and t["claim"] == r["claim"] and t["source_unchanged"]
         and not any(lane[k] for k in ("training_authorized", "execution_authorized", "relaunch_allowed"))
         and not (t["test_data_used"] or r["dev_scored"] or r["test_data_used"])
         and r["resumed_from"] == boot.TEN_STOP and r["trajectory"] == tr
         and r["trajectory_updates"] == r["cursor"] == 2772
         and r["trajectory_rows"] == decade.ROWS and tr["evaluation"] == ten.evaluation()
         and tr["post_hit_recipe"] == ten.recipe(True)
         and r["annual_sha256"]["2023"] == ten.LAST_STATE
         and r["annual_sha256"]["2024"] == r["final_sha256"] == r["checkpoint_sha256"] == FINAL,
         "TEN_AUDIT_PARENT")
    diag.context.archive_verified(lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME)
    item = r["outputs"][w.CHECKPOINT]
    h.typed(item["arrays"], h.EVIDENCE / PARENT_NAME / w.CHECKPOINT)
    files = dict(origin["inputs"])
    files[w.CHECKPOINT] = item["arrays"]
    need(len(files) == 13 and origin["snapshot"] == prev["snapshot"]
         and origin["label_result"] == prev["label_result"], "TEN_AUDIT_INPUTS")
    return dict({k: origin[k] for k in ("axes", "chronology", "factory", "starts", "years",
                                         "snapshot", "label_result", "initial_sha256")},
                name=NAME, source_commit=head, qualification=ref(QUALIFICATION), protocol=protocol(),
                parent_plan=t["plan"], parent_terminal=PARENT, parent_result=t["result"],
                parent_final=lane["final_archive"], trajectory=tr,
                evidence=[tr["initial_plan"], tr["initial_result"], origin["starts"],
                          origin["snapshot"], origin["label_result"], boot.TEN_STOP, boot.TEN_STOP_FINAL],
                inputs=files, output_root=str(ROOT), output_names=[],
                expected_boot=read(q["host_observation"])["boot"], maximum_invocations=1,
                model_forwards=10, optimizer_updates=0, dev_scored=False, training_authorized=False,
                TEST_authorized=False, selection=False)


def slot_counts(starts, minutes, timeline, cumulative):
    width = (minutes // 5) * STEP
    ends = starts + width
    have = np.searchsorted(timeline, ends) - np.searchsorted(timeline, starts)
    lo = (starts - timeline[0]) // STEP
    span = minutes // 5
    need((lo >= 0).all() and (lo + span < len(cumulative)).all(), "TEN_SLOT_RANGE")
    closed = cumulative[lo + span] - cumulative[lo]
    missing = span - have - closed
    need((have > 0).all() and (missing >= 0).all(), "TEN_SLOT_COUNTS")
    return have, closed, missing


def fields(matrix, names, ids):
    out = {}
    for val, mask in micro.range_observation_masking_pairs(names):
        v, m = matrix[ids, val], matrix[ids, mask]
        need(np.isfinite(v).all() and np.isin(m, [0., 1.]).all()
             and (v[m == 0] == 0.).all(), "TEN_RANGE_STORAGE")
        out[names[val]] = dict(finite=len(v), observed=int(m.sum()), masked=int((m == 0).sum()))
    return out


def coverage(provider):
    f = decade.features
    starts = provider.bar_start_ns
    rows = np.arange(decade.FIRST, decade.STOP, dtype=np.int64)
    issue = provider.issue_ns[rows]
    grid = np.arange(starts[0], issue[-1], STEP, dtype=np.int64)
    closed = a.first.hit.scheduled_weekly_closure_mask(pd.to_datetime(grid, utc=True))
    present = starts[starts < issue[-1]]
    need(np.array_equal(grid[(present-grid[0]) // STEP], present)
         and not closed[(present-grid[0]) // STEP].any(), "TEN_SOURCE_SCHEDULE")
    cumulative = np.r_[0, np.cumsum(closed, dtype=np.int64)]
    report = {}
    names = provider.profile["physical_field_names"]
    for tf in f.TIMEFRAMES:
        length = int(f.htf.MULTI_TF_SHIFT[tf].value)
        tails = provider.tf_tails[tf][rows]
        ts = provider.tf_times[tf]
        unique, index = np.unique(tails, return_inverse=True)
        have, weekly, missing = slot_counts(ts[unique], length // 60_000_000_000, starts, cumulative)
        age = issue - (ts[tails] + length)
        need((age >= 0).all() and (tf != "M5" or not age.any()), "TEN_ASOF")
        used = f._window_union(tails, f.WINDOWS[tf], len(ts))
        z = provider.tf_values[tf]
        report[tf] = dict(distinct_tails=len(unique), partial=int((missing > 0).sum()),
                          includes_closed=int((weekly > 0).sum()), missing_slots=int(missing.sum()),
                          issues_partial=int((missing[index] > 0).sum()), older_than_one_bar=int((age >= length).sum()),
                          minimum_m5_count=int(have.min()), range_fields=fields(z, names["mtf"], used))
        if tf == "D1":
            col = list(names["mtf"]).index("session_change_flag")
            report[tf]["session_change_nonzero"] = int(np.count_nonzero(z[used, col]))
    local = f._window_union(rows, f.MODEL_NATIVE_SEQ_LEN, len(provider.issue_ns))
    return dict(timeframes=report,
                signal=fields(provider.surfaces["signal"], names["signal"], provider._feature_positions(local)),
                context=fields(provider.surfaces["ctx_cont"], names["ctx_cont"], provider._feature_positions(rows)))


def causes(opened, seen, side):
    issued = opened[:, 0] & opened[:, 11]
    anchor, close = seen[:, 0], seen[:, 11]
    y = side[:, 11]
    need(not (seen & ~opened).any() and np.array_equal(y >= 0, anchor & close), "TEN_ENDPOINTS")
    return np.select([~issued, ~anchor & ~close, ~anchor, ~close, y == 0, y == 1, y == 2],
                     np.arange(7), default=-1)


def summary(codes):
    n = np.bincount(codes, minlength=7).tolist()
    need(sum(n) == len(codes) and len(n) == 7, "TEN_CLASSES")
    return dict(zip(("weekly", "both_absent", "anchor_absent", "close_absent", "equal", "up", "down"),
                    n, strict=True))


def recover(p, guard, provider):
    record = read(p["starts"])["starts"][init.KEY]
    model, _ = init.cold.restore(p, init.KEY, record, guard, provider)
    models = {"sequence": model}
    opts = {"sequence": w.optimizer(model)}
    item = read(p["parent_result"])["outputs"][w.CHECKPOINT]
    arrays = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    need(w.digest(arrays) == FINAL, "TEN_FILE")
    rng = arrays.pop("rng_cuda")
    w.restore(models, opts, arrays, ten.TOTAL, p["trajectory"], w.digest(arrays))
    return models, opts, rng


def measure(p, guard):
    a.reset()
    guard["active_inputs"] = [p["inputs"]["archive"]["path"]]
    provider = init.base.previous.cache.load_snapshot(p["snapshot"])
    guard["active_inputs"] = []
    models, opts, rng = recover(p, guard, provider)
    model = models["sequence"].eval()
    support = coverage(provider)
    years, total = {}, []
    records = read(p["label_result"])["years"]
    for year in ten.YEARS:
        key = str(year)
        rows, target, clock = init.partition(p, guard, year, records[key], provider)
        issue = provider.issue_ns[rows]
        codes = causes(clock.numpy(), target[2].numpy(), target[4].numpy())
        total.append(codes)
        years[key] = dict(all=summary(codes), sessions={k: summary(codes[m]) for k, m in strength.sessions(issue)})
        sample = init.cold.seq.select(len(rows))
        raw = provider.gather(rows[sample], max_rows=a.B)
        with torch.inference_mode():
            out, hidden = model(**{k: torch.from_numpy(v) for k, v in raw.items()})
            states, anchor, prob, issued = init.task.path.forecast_at_issue(out, issue[sample])
            expected = clock[sample]
            gap = out.close[:, :, 1].double() - out.close[:, :, 2].double()
            need(torch.equal(anchor, expected[:, 0])
                 and torch.equal(issued, expected & expected[:, :1])
                 and torch.isfinite(hidden).all() and (states >= 0).all()
                 and (states.sum(-1) - 1).abs().max() < 1e-12
                 and (prob.sum(-1) - 1).abs().max() < 1e-12
                 and (prob[:, :, 1] / prob[:, :, 1:].sum(-1) - gap.sigmoid()).abs().max() < 1e-12,
                 "TEN_FORECAST")
            years[key]["probe_sha256"] = decade.digest(out.close.numpy())
        del target, rows, clock
    result = summary(np.concatenate(total))
    need([result[k] for k in ("equal", "up", "down")] == [369, 340903, 336142]
         and sum(result.values()) == decade.ROWS
         and w.digest(dict(w.snapshot(models, opts, ten.TOTAL, p["trajectory"]), rng_cuda=rng)) == FINAL
         and not torch.cuda.is_initialized() and set(guard["physical_payload_opens"]) ==
         {x["path"] for x in p["inputs"].values()} and not guard["denied_attempts"]
         and h.current_live_boot() == p["expected_boot"], "TEN_AUDIT_COMPLETE")
    return dict(model_weights_unchanged=True, checkpoint_sha256=FINAL, model_forwards=10, years=years,
                support=support, coverage=result, test_data_used=False, optimizer_updates=0, selection=False,
                training_authorized=False, scaling_authorized=False, dev_scored=False)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "TEN_AUDIT_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "TEN_AUDIT_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
