"""Does the latest marginal gradient transfer better than an older one?"""

from gx1.contracts.native_m5_direction_io_firewall_v1 import install_native_m5_direction_io_firewall

if __name__ == "__main__":
    FIREWALL = install_native_m5_direction_io_firewall()

import sys
import torch
import numpy as np
from gx1.audit import native_m5_post_hit_clock_moments_v1 as prior

pool = prior.pool

h, diag, need, read, ref = pool.h, pool.diag, pool.need, pool.read, pool.ref
boot, a, blocks, scored = pool.boot, pool.a, pool.blocks, pool.scored
NAME = "M5_FIRST_PASSAGE_POST_HIT_CLOCK_LAG_20261222_001"
PARENT_NAME = prior.NAME
PARENT = dict(
    path=str(prior.ROOT / "TERMINAL.json"),
    sha256="11c47e15e43281c310b391e57f13fd79d4477a367194c45acb8e75d9ef529f63",
)
ROOT = h.EVIDENCE / NAME
PLAN = h.EVIDENCE / (NAME + "_PLAN.json")
QUALIFICATION = h.EVIDENCE / (NAME + "_SOURCE_QUALIFICATION.json")
SCOPE = "One prespecified comparison of the preceding and third preceding source weeks on identical later TRAIN probes. Match both source panels to the same available UTC slots and schedule. No fitting, changes to the model, DEV, TEST, selection, trade or scaling."
grad = prior.prior
N = grad.CYCLES - 1


def protocol():
    return dict(
        scope=SCOPE,
        seed=blocks.SEED,
        draws=blocks.DRAWS,
        optimizer=grad.w.OPT,
        hypothesis="The gain over zero gradient depends on recent information and improves with the latest week versus an older source.",
        setup=grad.protocol()["split"],
        match="Discard the first probe of each validation year. Use the two consecutive source weeks one and three weeks before each remaining probe. Take all common UTC issue slots exactly 14 days apart with matching schedule flag. No label matching or changes to the probe. Require the same number of source rows and same denominator. Never reuse probe outcomes for source gradients.",
        controls="Trial is one week before the probe. Control is three weeks before. Original is unchanged. Use the ordinary three-way gradient, same frozen checkpoint, moments, normalizer and hidden vectors. Reuse the matched panel and ordered-event definitions.",
        gate=grad.protocol()["gate"],
        uncertainty=grad.protocol()["uncertainty"],
        limitation="Local paired TRAIN diagnostic only. The schedule match uses only pre-probe timestamps. Reused source weeks, 25 later probes per year. Not a continuous optimizer trajectory, independent evidence or net performance.",
    )


def frozen(policy):
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    lane = scored.check.closed(policy, PARENT_NAME, PARENT)
    plan = read(lane["plan"], prior.PLAN)
    out = read(lane["result"], prior.ROOT / "RESULT.json")
    folds, inputs, evidence = prior.frozen(policy)
    need(
        lane["result"]
        == goal["evidence"]["post_hit_clock_moments"]["result"]
        == goal["direction_program"]["decade"]["clock_moments_evidence"]
        and plan["folds"] == folds
        and plan["inputs"] == inputs
        and plan["evidence"] == evidence
        and out["plan"] == lane["plan"]
        and out["source_unchanged"]
        and plan["protocol"] == prior.protocol()
        and out["decision"] == prior.decision(out["pages"])
        and out["decision"]["status"] == "FAIL"
        and out["pages"]["pooled"]["changes"]["current"]["correct"] == 51
        and not any(
            out[k] for k in ("optimizer_updates", "dev_scored", "test_data_used", "scaling_authorized")
        ),
        "LAG_SOURCE",
    )
    diag.context.archive_verified(lane["final_archive"], lane["plan"], "FINAL", name=PARENT_NAME)
    evidence.extend([plan["parent_plan"], plan["parent_result"], plan["parent_final"]])
    return folds, inputs, evidence


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    program = goal["direction_program"]
    parent = scored.check.closed(policy, PARENT_NAME, PARENT)
    need(
        q["name"] == NAME
        and q["source_commit"] == head
        and q["protocol"] == protocol()
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["one_epoch_gate"] == scored.ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and not program["decade"]["scaling_authorized"],
        "LAG_SCOPE",
    )
    results, inputs, evidence = frozen(policy)
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        protocol=protocol(),
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        folds=results,
        years=[job.YEAR for job in pool.FOLDS],
        axes={k: v["axis"] for k, v in results.items()},
        inputs=inputs,
        output_root=str(ROOT),
        output_names=[],
        expected_boot=read(q["host_observation"])["boot"],
        maximum_invocations=1,
        model_forwards=0,
        optimizer_updates=0,
        selection=False,
        training_authorized=False,
        dev_scored=False,
        TEST_authorized=False,
    )


def matched(issue, issued, older, newer, probe):
    lag = 14 * grad.DAY
    _, i, k = np.intersect1d(issue[older] + lag, issue[newer], assume_unique=True, return_indices=True)
    i, k = i + older.start, k + newer.start
    keep = issued[i] == issued[k]
    a, b = i[keep], k[keep]
    need(
        len(a) == len(b) > 0
        and (issue[b] - issue[a] == lag).all()
        and issue[a[-1]] + grad.DAY < issue[b[0]]
        and issue[b[-1]] + grad.DAY < issue[probe.start]
        and np.array_equal(issued[a], issued[b]),
        "LAG_MATCH",
    )
    return a, b


def evaluate(d, data, params, year, reference):
    x = torch.from_numpy(np.column_stack([data["hidden"], np.ones(len(d["issue"]))]))
    t = params[0].double()
    gap = (x @ (t[1] - t[2])).numpy() + d["recent_prior"]
    prob = data["probs"]
    need(
        np.max(abs(gap - d["recent"])) < 1e-5
        and np.max(abs(np.log(prob[:, 1]) - np.log(prob[:, 2]) - d["recent"])) < 1e-12,
        "LAG_LOGITS",
    )
    plan = list(grad.schedule(d["issue"], year))
    pieces, records = [], []
    for idx, ((older, _), (newer, dst)) in enumerate(zip(plan[:-1], plan[1:], strict=True)):
        r = reference[idx + 1]
        need(
            d["issue"][dst.start] == r["first_probe_ns"]
            and d["issue"][dst.stop - 1] == r["last_probe_ns"]
            and dst.stop - dst.start == r["probe_rows"],
            "LAG_PROBE",
        )
        left, right = matched(d["issue"], d["issued"], older, newer, dst)
        original = d["recent"][dst]
        scores = {}
        report = dict(
            paired=len(left),
            older=int(older.stop - older.start),
            newer=int(newer.stop - newer.start),
            scheduled=int(d["issued"][left].sum()),
            probe_rows=len(original),
        )
        for arm, rows in (("control", left), ("trial", right)):
            g = prior.marginal(x[rows], prob[rows], d["side"][rows])
            scores[arm] = original + prior.proposal(params, g, x[dst])
            report[arm] = dict(
                known=int((d["side"][rows] >= 0).sum()),
                source_sha256=scored.check.decade.digest(d["issue"][rows]),
                embargo_ns=int(d["issue"][dst.start] - d["issue"][rows[-1]] - grad.DAY),
            )
        pieces.append(
            dict(
                scores,
                original=original,
                week=np.full(len(original), idx, dtype=np.int64),
                **{
                    k: d[k][dst]
                    for k in ("issue", "side", "issued", "state", "history", "pcontrast", "recent_prior")
                },
            )
        )
        records.append(report)
    return {k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]}, records


@torch.no_grad()
def measure(p, guard):
    torch.set_num_threads(1)
    refdata = read(read(p["parent_plan"])["parent_result"])
    pages, months, history = {}, {}, {}
    rows, draws = [], []
    rng = np.random.default_rng(blocks.SEED)
    for year, file in zip(grad.YEARS, grad.FILES, strict=True):
        key = str(year)
        entry = p["folds"][key]
        fold = read(entry["plan"])
        d = a.load_named(p["inputs"][entry["file"]], guard, pool.first.KEYS)
        data = a.load_named(p["inputs"][file], guard, grad.KEYS)
        need(
            all(np.array_equal(d[k], data[k]) for k in ("issue", "rows"))
            and scored.check.decade.digest(d["issue"]) == entry["axis"]["issue_ns_sha256"]
            and scored.check.decade.digest(d["rows"]) == entry["axis"]["source_rows_sha256"]
            and scored.tables(d, year) == read(entry["result"])["table"],
            "LAG_AXIS",
        )
        sample, history[key] = evaluate(
            d, data, prior.readout(p, guard, fold, year), year, refdata["cycles"][key]
        )
        wt = blocks.draws(N, rng)
        pages[key] = grad.summary(sample, wt)
        for m, sl in grad.w._issue_months(sample["issue"], year).items():
            mask = sample["side"][sl] > 0
            months[m] = {
                k: scored.score.binary(sample[k][sl][mask], sample["side"][sl][mask] == 1)
                for k in ("original", "control", "trial")
            }
        rows.append(dict(sample, week=sample["week"] + len(draws) * N))
        draws.append(wt)
    joint = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    pages["pooled"] = grad.summary(joint, np.column_stack(draws))
    need(
        len(months) == 36
        and all(len(v) == N for v in history.values())
        and set(guard["physical_payload_opens"]) == {v["path"] for v in p["inputs"].values()}
        and not guard["denied_attempts"]
        and h.current_live_boot() == p["expected_boot"],
        "LAG_COMPLETE",
    )
    return dict(
        pages=pages,
        history=history,
        months=months,
        decision=grad.verdict(pages),
        model_forwards=0,
        optimizer_updates=0,
        gradient_calls=0,
        analytic_gradients=6 * N,
        dev_scored=False,
        dev_fit=False,
        test_data_used=False,
        selection=False,
        training_authorized=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )


if __name__ == "__main__":
    need(sys.argv[1:] == ["run"] and sys.dont_write_bytecode, "CLOCK_LAG_ENTRY")
    q = read(ref(QUALIFICATION))
    observation = read(q["host_observation"])
    ob = observation["observation"]
    h.fresh(ob["completed_utc"])
    boot.require_idle_queue(ob, q["queued_maintenance"])
    need(observation["boot"] == h.current_live_boot(), "CLOCK_LAG_BOOT")
    diag.execute(NAME, PARENT, plan, measure, FIREWALL)
