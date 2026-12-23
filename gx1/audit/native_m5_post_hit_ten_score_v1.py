"""One evaluation of the frozen 2015-24 sequence on the reused 2025 and 2026 development rows."""

import numpy as np
import torch
from gx1.audit import native_m5_post_hit_ten_provider_v1 as check
from gx1.audit import native_m5_post_hit_regime_v1 as regimes

score, audit, init, ten = check.score, check.audit, check.init, check.ten
diag, h, need, ref, read = check.diag, check.h, check.need, check.ref, check.read
s, w, a, pc, cuda = regimes.s, check.w, check.a, regimes.pc, init.cuda
NAME = "M5_FIRST_PASSAGE_POST_HIT_TEN_SCORE_20261221_001"
PARENT_NAME = check.NAME
PARENT = dict(
    path=str(check.ROOT / "TERMINAL.json"),
    sha256="e604f926db727cdfcf7fde0c9030ba4e275412674cade82558bda9dcd78c65bc",
)
STRENGTH = dict(
    path=str(s.ROOT / "TERMINAL.json"), sha256="9e526aed94e8de8f363ee1b3e3d3a2d7378632c009f53e4f226ccb88a9b63cc3"
)
REGIME = dict(
    path=str(regimes.ROOT / "TERMINAL.json"),
    sha256="54ede3fc1c0d7134a2b4fca23ff556b6e177067daca0b69b3a5f6e35410afddf",
)
ROOT = h.EVIDENCE / NAME
PLAN, QUALIFICATION, RUNTIME = (ten.run.side(NAME, k) for k in ("PLAN", "SOURCE_QUALIFICATION", "RUNTIME"))
FILES = tuple(f"TEN_SCORE_{k}.npz" for k in a.DEV)
AT = score.HOUR - 1
OWNERS = ("history", "recent", "pcontrast", "history_prior", "recent_prior")


def protocol():
    return dict(
        gate=ten.evaluation(),
        scope="All 105315 reused DEV issues, once, frozen history endpoint 2772, authenticated step 1109 forecasts and PCONTRAST replay. No selection or fit.",
        primary="Known unequal +5 vs +60. Strict gap > 0 for UP and < 0 for DOWN. Exact ties count separately and never as hits. Compare both conditional scores with 1109 and own prior. Report PCONTRAST and recent prior separately.",
        preserve="First passage cumulative through lead 12, no event, up, down or simultaneous. Include established first hits even if later censored. Ordered reversal Brier separately on states 0,1,2,3,5,6. PCONTRAST only changes direction. No endpoint conditioning for path scores.",
        groups="Apply already locked PCONTRAST TRAIN confidence thresholds and regime definitions. Retain all rows for paired week-block analysis. Assess 2025, H1 and Q2 2026 separately. Report monthly, including June.",
        limitation="Reused DEV can refute the ten-year hypothesis. No independent confirmation, regime guarantee, trading economics, tuning, TEST or scaling.",
    )


def plan():
    head = h.git("rev-parse", "HEAD")
    h.head_clear(head)
    q = read(ref(QUALIFICATION))
    live = read(ref(RUNTIME))
    cuda.core.future_cuda_require_runtime(live)
    policy = read(ref(h.POLICY))
    goal = policy["current_work"]["direction_low_adverse_work"]["paired_path_goal"]
    score.recent.require_dev(goal)
    ev, program = goal["evidence"], goal["direction_program"]
    parent = check.closed(policy, PARENT_NAME, PARENT)
    st = check.closed(policy, s.NAME, STRENGTH)
    reg = check.closed(policy, regimes.NAME, REGIME)
    prev = read(parent["plan"], check.PLAN)
    out = read(parent["result"], check.ROOT / "RESULT.json")
    origin = read(prev["train_plan"], audit.PLAN)
    old = read(prev["recent_plan"], score.PLAN)
    strength = read(st["plan"], s.PLAN)
    frozen = read(st["result"])
    cuts = frozen["lock"]
    limits = read(reg["result"])["lock"]
    bound = read(cuts, s.LIMITS_FILE)
    rule = read(limits, regimes.LIMITS_FILE)
    need(
        q["name"] == NAME
        and q["protocol"] == protocol()
        and q["source_commit"] == live["source_commit"] == head
        and q["status"] == "PASS_SCOPED_SOURCE_AND_FOCUSED_TESTS"
        and q["cases_passed"] > 0
        and q["sources"]
        and not q["real_models_or_data_loaded"]
        and all(ref(h.typed(x)) == x for x in q["sources"])
        and q["first_comparison"] == program["first_comparison"]
        and program["decade"]["one_epoch_gate"] == ten.evaluation()
        and not program["launch_authority"]
        and not program["regime_robustness"]["scale_authority"]
        and all(live[k] == old["metadata"]["runtime"][k] for k in ("gpu", "library_versions"))
        and old["execution"]["guard_limits"] == cuda.GUARD_LIMITS,
        "TEN_SCORE_SOURCES",
    )
    need(
        parent["result"] == ev["post_hit_ten_provider"]["result"] == program["decade"]["ten_provider_evidence"]
        and out["plan"] == parent["plan"]
        and out["model_weights_unchanged"]
        and not out["dev_scored"]
        and out["history_sha256"] == audit.FINAL
        and out["recent_sha256"] == score.FINAL
        and out["common_updates"] == 1109
        and prev["protocol"] == check.protocol()
        and origin["trajectory"]["evaluation"] == ten.evaluation()
        and prev["inputs"]["feature_archive"] == old["inputs"]["feature_archive"]
        and old["snapshot"] == rule["snapshot"] == check.decade.raw.FEATURE_SNAPSHOT
        and strength["baseline"] == ev["post_hit_score_002"]["result"]
        and strength["source"] == ev["post_hit_level"]["result"]
        and strength["parent_result"] == ev["post_hit_pcontrast"]["result"]
        and bound["plan"] == st["plan"]
        and rule["plan"] == reg["plan"]
        and rule["cutoffs"] == cuts
        and bound["checkpoint"] == frozen["checkpoint_sha256"] == ev["post_hit_pcontrast"]["checkpoint_sha256"]
        and bound["train_issues"] == rule["train_issues"] == 280975
        and not (bound["dev_opened"] or rule["dev_forecasts_opened"])
        and old["first_later_issue_ns"] == strength["start_dev"] == prev["later_axes"]["2025"]["first_issue_ns"]
        and origin["chronology"]["2025"]["history"]["last_target_maturity_ns"] < check.decade.END
        and prev["later_axes"]["2026"]["last_target_maturity_ns"] < init.base.TEST_START,
        "TEN_SCORE_BOUND",
    )
    diag.context.archive_verified(parent["final_archive"], parent["plan"], "FINAL", name=PARENT_NAME)
    files = {k: prev["inputs"][k] for k in ("archive", init.KEY, w.CHECKPOINT, "feature_archive")}
    files.update({k: old["inputs"][k] for k in ("raw_tape", "2025", "2026")})
    files.update(strength["inputs"])
    need(len(files) == 14 and len(set(x["path"] for x in files.values())) == 14, "TEN_SCORE_INPUTS")
    evidence = [
        ref(RUNTIME),
        *prev["evidence"],
        STRENGTH,
        st["plan"],
        st["result"],
        REGIME,
        reg["plan"],
        reg["result"],
        cuts,
        limits,
        strength["parent_result"],
        strength["source"],
        strength["baseline"],
        old["trajectory"]["dev_result"],
        old["raw"]["raw_plan"],
        old["raw"]["raw_result"],
    ]
    return dict(
        name=NAME,
        source_commit=head,
        qualification=ref(QUALIFICATION),
        runtime=ref(RUNTIME),
        metadata=dict(runtime=live),
        execution=old["execution"],
        cublas_workspace_config=":4096:8",
        parent_terminal=PARENT,
        parent_plan=parent["plan"],
        parent_result=parent["result"],
        parent_final=parent["final_archive"],
        evidence=evidence,
        strength_plan=st["plan"],
        strength=st["result"],
        cutoffs=cuts,
        regimes=limits,
        train_plan=prev["train_plan"],
        recent_plan=prev["recent_plan"],
        axes=prev["later_axes"],
        protocol=protocol(),
        years=list(a.DEV),
        inputs=files,
        output_root=str(ROOT),
        output_names=list(FILES),
        maximum_native_forwards=413,
        maximum_invocations=1,
        optimizer_updates=0,
        dev_scored=True,
        training_authorized=False,
        selection=False,
        TEST_authorized=False,
    )


def first_labels(end, code, states):
    """A known first hit survives censoring of the opposite side."""
    need(
        end.shape == code.shape == states.shape
        and end.ndim == 1
        and np.isin(states, np.arange(9)).all()
        and np.isin(code, [-1, 0, 1, 2, 3]).all()
        and ((end >= 0) & (end <= 288)).all()
        and np.where(code > 0, end >= 2, np.where(code == 0, end == 288, end < 288)).all(),
        "TEN_SCORE_LABEL",
    )
    known_hit = (code > 0) & (end <= score.HOUR)
    first = np.where(known_hit, code, np.where(end >= score.HOUR, 0, -1))
    independently = np.array([0, 1, 2, 3, -1, 1, 2, 1, 2])[states]
    need(np.array_equal(first, independently), "TEN_SCORE_FIRST")
    return first.astype(np.int8)


def path_scores(first, turn, events, state):
    n = len(state)
    need(
        first.shape == (n, 4)
        and turn.shape == (n, 2)
        and events.shape == (n,)
        and np.isfinite(first).all()
        and (first >= 0).all()
        and np.allclose(first.sum(1), 1, rtol=0, atol=1e-12)
        and (turn >= 0).all()
        and (turn <= first[:, 1:3] + 1e-12).all()
        and np.isin(state, np.arange(9)).all()
        and np.array_equal(events, np.array([0, 1, 2, 3, -1, 1, 2, 1, 2])[state]),
        "TEN_SCORE_PROB",
    )
    seen = events >= 0
    prob = first[seen, events[seen]]
    need((prob > 0).all(), "TEN_SCORE_ZERO_PROB")
    ordered = np.isin(state, [0, 1, 2, 3, 5, 6])
    y = state[ordered, None] == np.array([5, 6])
    losses = (turn[ordered] - y) ** 2
    return dict(
        first_n=int(seen.sum()),
        competing_nll=float(-np.log(prob).mean()) if len(prob) else None,
        ordered_n=len(y),
        opposite_brier=losses.mean(0).tolist() if len(y) else [None, None],
    )


def panel(d, choose):
    side = d["side"][choose]
    known = side > 0
    issued = d["issued"][choose]
    target = side[known] == 1
    need(not ((side >= 0) & ~issued).any() and np.isin(side, [-1, 0, 1, 2]).all(), "TEN_SCORE_DIRECTION")
    result = dict(
        rows=len(side),
        issued=int(issued.sum()),
        missing=int((side < 0).sum()),
        equal=int((side == 0).sum()),
        up=int(target.sum()),
        down=int((~target).sum()),
        direction={},
        path={},
    )
    for key in OWNERS:
        gap = d[key][choose][known]
        result["direction"][key] = score.binary(gap, target)
    for key in ("history", "recent"):
        result["path"][key] = path_scores(
            d[key + "_first"][choose], d[key + "_turn"][choose], d["event"][choose], d["state"][choose]
        )
    return result


def verdict(report, months):
    def monthly(k):
        values = [v["direction"][k].get("up_bias") for v in months]
        return float(np.mean(np.abs(values))) if values and None not in values else None

    left, right = report["direction"], report["path"]
    x, y = left["history"], left["recent"]
    p, q = right["history"], right["recent"]
    gaps = {k: monthly(k) for k in ("history", "recent")}
    if not x["n"] or x["balanced"] is None or None in gaps.values() or not p["first_n"] or not p["ordered_n"]:
        return dict(status="UNRESOLVED", monthly_bias=gaps)
    gates = dict(
        conditional_brier=x["brier"] < min(y["brier"], left["history_prior"]["brier"]),
        log_loss=x["log_loss"] < min(y["log_loss"], left["history_prior"]["log_loss"]),
        ranking=x["auc"] > 0.5,
        balanced=x["balanced"] > 0.5,
        both=min(x["recall_up"], x["recall_down"]) > 0,
        first=p["competing_nll"] <= q["competing_nll"],
        up_down=p["opposite_brier"][0] <= q["opposite_brier"][0],
        down_up=p["opposite_brier"][1] <= q["opposite_brier"][1],
        pooled_bias=abs(x["up_bias"]) <= abs(y["up_bias"]),
        monthly_bias=gaps["history"] <= gaps["recent"],
    )
    return dict(status="POINT_CHECKS_ONLY" if all(gates.values()) else "FAIL", checks=gates, monthly_bias=gaps)


def tables(d, year):
    slices = w._issue_months(d["issue"], year)
    months = {k: panel(d, v) for k, v in slices.items()}
    annual = panel(d, slice(None))
    result = dict(overall=annual, months=months, decision=verdict(annual, list(months.values())))
    if year == 2026:
        quarter = panel(d, slice(slices["2026-04"].start, None))
        result.update(
            quarter=quarter, quarter_decision=verdict(quarter, [months["2026-" + k] for k in ("04", "05", "06")])
        )
    return result


def restore(p, guard, train):
    a.reset()
    provider = check.load_provider(train, "archive", guard)
    state = audit.recover(train, guard, provider)
    check.intact(state, train, ten.TOTAL, audit.FINAL)
    model = state[0]["sequence"].eval()
    before = a.state_arrays(model)
    prior = model.readout.close_base[AT].double()
    prior = float(prior[1] - prior[2])
    need(not torch.cuda.is_initialized(), "TEN_SCORE_CPU_RESTORE")
    device = cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=init.base.SEED), metadata=p["metadata"])
    )["device"]
    model.to(device)
    a.bookend(model, before)
    return model, prior, before


def forecast(model, provider, rows, clock, *, short=False):
    """Predictions depend on the technical inputs and scheduled clock alone."""
    need(not model.training and not torch.is_grad_enabled(), "TEN_SCORE_FROZEN")
    chunks = []
    device = next(model.parameters()).device
    for sl in a.batches(len(rows)):
        raw = provider.gather(rows[sl], max_rows=a.B)
        out, hidden = model(**{k: torch.from_numpy(v).to(device) for k, v in raw.items()})
        curve = score.issue_values({"sequence": out}, clock[sl])
        gap = curve["sequence_gap"][:, AT]
        prob = curve["sequence_close"][:, AT]
        need(
            torch.isfinite(hidden).all()
            and np.isfinite(gap).all()
            and np.allclose(gap, np.log(prob[:, 1]) - np.log(prob[:, 2]), rtol=0, atol=1e-12),
            "TEN_SCORE_GAP",
        )
        chunks.append(
            dict(history=gap, history_first=curve["sequence_first"], history_turn=curve["sequence_turn"])
        )
        if short:
            chunks[-1]["short"] = curve["sequence_gap"][:, :2].copy()
    data = {k: np.ascontiguousarray(np.concatenate([b[k] for b in chunks])) for k in chunks[0]}
    return data, len(chunks)


def combine(p, old, guard, year, tape, model, provider, control, contrast, hprior, rprior):
    pack, y, clock, state = score.truth(old, guard, year, tape)
    end, code = (x.numpy() for x in y[:2])
    side = y[-1][:, AT].numpy()
    issue, rows = pack["issue_ns"], pack["source_rows"]
    opened = (clock[:, 0] & clock[:, AT]).numpy()
    expected, _ = check.axis_rows(p["axes"][str(year)], year, provider, True)
    need(
        np.array_equal(rows, expected)
        and np.array_equal(issue, provider.issue_ns[rows])
        and all(
            np.array_equal(control[k], v)
            for k, v in dict(
                issue=issue, rows=rows, side=side, state=state, issued=opened, last=pack["current_sign"] - 1
            ).items()
        ),
        "TEN_SCORE_PAIR",
    )
    event = first_labels(end, code, state)
    ctx, _ = regimes.closed_context(provider, issue, year)
    new, calls = forecast(model, provider, rows, clock)
    n = len(rows)
    data = dict(
        new,
        issue=issue,
        rows=rows,
        side=side,
        issued=opened,
        state=state,
        event=event,
        last=control["last"],
        context=ctx,
        recent=control["raw"],
        pcontrast=contrast,
        recent_first=control["first"],
        recent_turn=control["turn"],
        history_prior=np.full(n, hprior),
        recent_prior=np.full(n, rprior),
    )
    return data, calls


def check_result(out, p):
    need(
        out["model_weights_unchanged"]
        and out["checkpoint_sha256"] == audit.FINAL
        and out["recent_sha256"] == score.FINAL
        and out["native_forwards"] == p["maximum_native_forwards"] == 413
        and set(out["outputs"]) == set(p["output_names"]) == set(FILES)
        and out["dev_scored"]
        and not any(
            out[k]
            for k in (
                "optimizer_updates",
                "gradient_calls",
                "training_authorized",
                "test_data_used",
                "dev_fit",
                "selection",
                "scaling_authorized",
                "economic_edge_proven",
                "independent_confirmation",
            )
        ),
        "TEN_SCORE_FINAL",
    )
    previous = read(p["strength"])["years"]
    for k, axis in p["axes"].items():
        page = out["years"][k]
        full = page["overall"]
        need(
            full["rows"] == axis["rows"] == sum(m["rows"] for m in page["months"].values())
            and full["rows"] == sum(full[y] for y in ("down", "up", "equal", "missing"))
            and full["issued"] == previous[k]["all"]["selected"]
            and full["direction"]["recent"] == previous[k]["all"]["raw"]
            and full["direction"]["pcontrast"] == previous[k]["all"]["candidate"]
            and page["decision"] == verdict(full, list(page["months"].values())),
            "TEN_SCORE_ANNUAL:" + k,
        )
    y = out["years"]["2026"]
    need(
        y["quarter"]["rows"] == sum(v["rows"] for k, v in y["months"].items() if k >= "2026-04")
        and y["quarter_decision"]
        == verdict(y["quarter"], [y["months"]["2026-" + k] for k in ("04", "05", "06")]),
        "TEN_SCORE_QUARTER",
    )
    return True


@torch.no_grad()
def measure(p, guard):
    train, old, sp = map(read, (p["train_plan"], p["recent_plan"], p["strength_plan"]))
    model, prior, before = restore(p, guard, train)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    provider = check.load_provider(old, "feature_archive", guard)
    source = read(sp["source"])
    reference = read(sp["baseline"])["years"]
    fit = read(sp["parent_result"])
    item = fit["outputs"][pc.CK]
    fixed = a.load_named(item["arrays"], guard, tuple(item["array_headers"]))
    signature = w.digest(fixed)
    need(signature == fit["checkpoint_sha256"] and fixed["prior"].tolist() == [source["prior"]], "TEN_SCORE_PC")
    beta = fixed["coefficients"]
    beta.setflags(write=False)
    tail = None
    samples = []
    context = []
    years, outputs = {}, {}
    total = 0
    for yr, name in zip(s.base.YEARS, s.c.src.FILES, strict=True):
        if yr == 2025:
            allowed = s.train_paths(sp) | {
                p["inputs"][k]["path"] for k in ("archive", init.KEY, w.CHECKPOINT, "feature_archive")
            }
            need(
                set(guard["physical_payload_opens"]) == allowed
                and not guard["denied_attempts"]
                and s.boundaries(np.concatenate(samples)) == read(p["cutoffs"])["cuts"]
                and regimes.boundaries(np.concatenate(context)) == read(p["regimes"])["limits"],
                "TEN_SCORE_TRAIN_LOCKS",
            )
            guard["active_inputs"] = [old["inputs"]["raw_tape"]["path"]]
            tape = a.base.raw_owner.load_tape({"inputs": old["raw"]})
            guard["active_inputs"] = []
        control, pred, _, tail = s.replay_year(sp, guard, yr, name, source, reference, fit, beta, tail)
        if yr in a.TRAIN:
            fields, _ = regimes.closed_context(provider, control["issue"], yr)
            samples.append(s.confidence(pred[control["issued"]]))
            context.append(fields[control["issued"]])
            continue
        data, calls = combine(p, old, guard, yr, tape, model, provider, control, pred, prior, source["prior"])
        total += calls
        page = tables(data, yr)
        base = reference[str(yr)]
        need(
            all(
                page["overall"]["direction"]["recent"][k] == base["close"]["sequence"][k]
                for k in ("up", "n", "correct", "up_calls", "brier", "log_loss")
            ),
            "TEN_SCORE_CONTROL",
        )
        need(
            page["overall"]["path"]["recent"]["opposite_brier"] == base["turns"]["sequence"]["sides"],
            "TEN_SCORE_TURN_CONTROL",
        )
        key = FILES[a.DEV.index(yr)]
        outputs[key] = a.save(p, key, data)
        saved = a.load_named(outputs[key]["arrays"], guard, tuple(data))
        need(w.digest(data) == w.digest(saved), "TEN_SCORE_READBACK")
        years[str(yr)] = page
        print("TEN_SCORE", yr, len(data["issue"]), calls, flush=True)
        del data, saved
    a.bookend(model, before)
    need(
        torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state())
        and w.digest(fixed) == signature,
        "TEN_SCORE_IMMUTABLE",
    )
    out = dict(
        years=years,
        outputs=outputs,
        native_forwards=total,
        model_weights_unchanged=True,
        checkpoint_sha256=audit.FINAL,
        recent_sha256=score.FINAL,
        contrast_sha256=signature,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        optimizer_updates=0,
        gradient_calls=0,
        training_authorized=False,
        test_data_used=False,
        dev_scored=True,
        dev_fit=False,
        selection=False,
        scaling_authorized=False,
        economic_edge_proven=False,
        independent_confirmation=False,
    )
    check_result(out, p)
    return out
