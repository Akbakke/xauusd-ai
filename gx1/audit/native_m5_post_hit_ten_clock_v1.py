"""Retrospective TRAIN-only time geometry. Does not change the issue clock."""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import numpy as np
from gx1.audit import native_m5_post_hit_ten_audit_v1 as audit
from gx1.audit import native_m5_historical_path_session_v1 as session

h, diag, boot, need, ref, read = audit.h, audit.diag, audit.boot, audit.need, audit.ref, audit.read
decade, STEP = audit.decade, audit.STEP
NAME = "M5_FIRST_PASSAGE_POST_HIT_TEN_CLOCK_20261221_001"
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
PARENT_NAME = audit.NAME
PARENT = dict(path=str(audit.ROOT / "TERMINAL.json"), sha256="715a38219eb14bc5cbaaf595d228b920f88ce307e2bc89e87f96b7b99d1d0fcb")


def protocol():
    return dict(
        scope="Read bar_start_ns only from the bound TRAIN feature archive. Rebuild every endpoint and every distinct most recent closed bar. No market values, labels, model or later period.",
        hypothesis="Outside weekly closure, absent +5 and +60 endpoints and partial bars may align with the existing historical 17-18 New York Monday-Thursday interval. Count any observed slots there too.",
        clock=session.DAILY_SCOPE,
        limitation="Descriptive overlap only. No evidence of a universally scheduled pause. Never modify the calendar or exclude rows based on observed gaps.")


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    node = policy["current_work"]["direction_low_adverse_work"]
    lane = policy[PARENT_NAME.lower()]
    t = read(PARENT)
    prev = read(t["plan"], audit.PLAN)
    src = read(t["result"], audit.ROOT / "RESULT.json")
    need(q["name"] == NAME and q["protocol"] == protocol() and q["source_commit"] == head
         and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS" and q["cases_passed"] > 0
         and not q["real_models_or_data_loaded"] and q["sources"]
         and all(ref(h.typed(x)) == x for x in q["sources"]), "TEN_CLOCK_SOURCE")
    need(lane == node[PARENT_NAME.lower()] and lane["terminal"] == PARENT
         and t["status"] == "COMPLETE" and lane["state"] == "COMPLETE_CONSUMED"
         and t["exit_code"] == t["remaining_invocations"] == lane["remaining_invocations"] == 0
         and t["plan"] == lane["plan"] == src["plan"] and t["result"] == lane["result"]
         and src["checkpoint_sha256"] == audit.FINAL and t["source_unchanged"]
         and not any(lane[k] for k in ("training_authorized", "execution_authorized", "relaunch_allowed"))
         and not (t["test_data_used"] or src["dev_scored"] or src["test_data_used"])
         and prev["inputs"]["archive"] == read(prev["snapshot"])["archive"], "TEN_CLOCK_PARENT")
    diag.context.archive_verified(lane["final_archive"], t["plan"], "FINAL", name=PARENT_NAME)
    return dict(name=NAME, source_commit=head, qualification=ref(QUALIFICATION), protocol=protocol(),
                parent_plan=t["plan"], parent_terminal=PARENT, parent_result=t["result"],
                parent_final=lane["final_archive"], evidence=[prev["snapshot"]],
                axes=prev["axes"], years=prev["years"], chronology=prev["chronology"],
                inputs={"archive": prev["inputs"]["archive"]}, output_root=str(ROOT), output_names=[],
                expected_boot=read(q["host_observation"])["boot"], maximum_invocations=1,
                model_forwards=0, optimizer_updates=0, dev_scored=False, training_authorized=False,
                TEST_authorized=False, selection=False)


def classify(found, weekly, pause, idx):
    # Issue t uses [t, t+5) as anchor and [t+55, t+60) as the other endpoint.
    at = idx[:, None] + np.array([0, 11])
    need(idx.min() >= 0 and at.max() < len(found), "TEN_CLOCK_BOUNDS")
    absent = ~found[at]
    eligible = ~weekly[at].any(1)
    p = eligible & (absent & pause[at]).any(1)
    other = eligible & (absent & ~pause[at]).any(1)
    return dict(rows=len(idx), weekly=int((~eligible).sum()),
                both_absent=int((eligible & absent.all(1)).sum()),
                anchor_absent=int((eligible & absent[:, 0] & ~absent[:, 1]).sum()),
                close_absent=int((eligible & ~absent[:, 0] & absent[:, 1]).sum()),
                pause_only=int((p & ~other).sum()), mixed=int((p & other).sum()),
                outside=int((other & ~p).sum()),
                observed_endpoint_in_pause=int((found[at] & pause[at]).any(1).sum()))


def partitions(ts, starts, weekly, daily, issue):
    result = {}
    for tf, delta in decade.features.htf.MULTI_TF_SHIFT.items():
        width = int(delta.value)
        origin = int(decade.features.htf.MULTI_TF_RESAMPLE_ORIGIN_OFFSET[tf].value)
        # Use the source owner's exact alignment, including 22 UTC.
        buckets = np.unique((starts - origin) // width * width + origin)
        tail = np.searchsorted(buckets + width, issue, side="right") - 1
        need(tail.min() >= 0, "TEN_CLOCK_HISTORY")
        use = buckets[np.unique(tail)]
        _, _, missing = audit.slot_counts(use, width // 60_000_000_000, starts, weekly)
        at = (use - ts[0]) // STEP
        in_pause = daily[at + width // STEP] - daily[at]
        need((in_pause <= missing).all(), "TEN_CLOCK_PAUSE")
        result[tf] = dict(distinct_tails=len(use), partial=int((missing > 0).sum()),
                          missing_slots=int(missing.sum()), pause_slots=int(in_pause.sum()),
                          partial_only_pause=int(((missing > 0) & (missing == in_pause)).sum()),
                          partial_other=int((missing > in_pause).sum()))
    return result


def measure(p, guard):
    binding = p["inputs"]["archive"]
    guard["active_inputs"] = [binding["path"]]
    path = h.typed(binding)
    need(ref(path) == binding, "TEN_CLOCK_BYTES")
    with np.load(path, allow_pickle=False) as archive:
        starts = archive["bar_start_ns"]
    need(ref(path) == binding, "TEN_CLOCK_BOOKEND")
    guard["active_inputs"] = []
    need(starts.dtype == np.int64 and (np.diff(starts) > 0).all()
         and (starts % STEP == 0).all() and starts[-1] + STEP < decade.END, "TEN_CLOCK_TRAIN")
    issue = starts[decade.FIRST:decade.STOP] + STEP
    grid = np.arange(starts[0], decade.END, STEP, dtype=np.int64)
    found = np.zeros(len(grid), bool)
    found[(starts - grid[0]) // STEP] = True
    weekly, pause, _, _ = session.calendar(grid)
    need(not (found & weekly).any() and not (weekly & pause).any(), "TEN_CLOCK_CALENDAR")
    idx = (issue - grid[0]) // STEP
    old = read(p["parent_result"])
    years = {}
    for key, axis in p["axes"].items():
        take = slice(axis["first_source_row"] - decade.FIRST, axis["last_source_row"] + 1 - decade.FIRST)
        row = years[key] = classify(found, weekly, pause, idx[take])
        expected = old["years"][key]["all"]
        need(decade.digest(issue[take]) == axis["issue_ns_sha256"]
             and row["rows"] == sum(expected.values())
             and all(row[k] == expected[k] for k in ("weekly", "anchor_absent", "both_absent", "close_absent"))
             and sum(row[k] for k in ("pause_only", "mixed", "outside")) ==
             sum(expected[k] for k in ("anchor_absent", "both_absent", "close_absent")), "TEN_CLOCK_COUNTS")
    total = classify(found, weekly, pause, idx)
    frames = partitions(grid, starts, np.r_[0, weekly.cumsum()],
                        np.r_[0, (pause & ~found).cumsum()], issue)
    for tf, expected in old["support"]["timeframes"].items():
        need(all(frames[tf][k] == expected[k] for k in ("distinct_tails", "partial", "missing_slots")),
             "TEN_CLOCK_FRAMES:" + tf)
    region = (grid >= decade.START) & (grid < decade.END)
    need(all(total[k] == sum(y[k] for y in years.values()) for k in total)
         and set(guard["physical_payload_opens"]) == {binding["path"]} and not guard["denied_attempts"]
         and h.current_live_boot() == p["expected_boot"], "TEN_CLOCK_COMPLETE")
    return dict(years=years, total=total, frames=frames, pause_slots=int((region & pause).sum()),
                observed_pause_slots=int((region & pause & found).sum()), calendar_changed=False,
                test_data_used=False, optimizer_updates=0, training_authorized=False, dev_scored=False,
                selection=False, scaling_authorized=False, model_forwards=0)


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "TEN_CLOCK_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "TEN_CLOCK_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
