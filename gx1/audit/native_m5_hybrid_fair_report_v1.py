"""Frozen replay, historical donor diagnostics and paired full-family testing. No fit."""

import numpy as np
import torch

from gx1.audit import native_m5_hybrid_fair_v1 as j
from gx1.audit import native_m5_hybrid_matched_report_v1 as mxreport

ex, need, old, control, m = j.ex, j.need, j.mx.old, j.mx.control, j.m


def sample(n):
    # Equal spacing fixed by issuance index, independent of any outcome. Stay in 256-row geometry.
    full = n // ex.a.B * ex.a.B
    ix = np.linspace(0, full - 1, j.PROBES, dtype=np.int64)
    need((np.diff(ix) > 0).all() and j.PROBES % ex.a.B == 0, "FX_SAMPLE")
    return ix


def _control(q, z, logged, ck):
    replay = m.predict(z, ck)[0]
    need(
        np.array_equal(z, logged) and np.max(abs(replay - q)) < 1e-12,
        "FX_NATIVE_REPLAY",
    )
    return replay


def _donor_batch(provider, rows):
    # More than one issue can share a donor when t minus one week is a gap.
    # The provider requires distinct physical reads. Preserve every requested pair.
    unique, back = np.unique(rows, return_inverse=True)
    need(rows.ndim == 1 and 0 < len(rows) <= ex.a.B
         and np.array_equal(unique[back], rows), "FX_DONOR_KEYS")
    values = provider.gather(unique, max_rows=ex.a.B)
    return {k: v[back] for k, v in values.items()}


@torch.no_grad()
def probe(p, guard, book):
    t = ex.t
    t.a.reset()
    provider = t.check.load_provider(p, "archive", guard)
    models = {}
    for y, entry in p["folds"].items():
        net, before, _ = t.pair.restore(
            ex.read(entry["plan"]), guard, provider, "recent"
        )
        need(
            provider.input_binding(net.backbone._input_normalization_contract)
            == p["lineage"][y]["binding"],
            "FX_RESTORE",
        )
        models[y] = net, before
    dev = t.cuda.core.future_cuda_seed_and_runtime(
        dict(recipe=dict(seed=t.pair.init.base.SEED), metadata=p["metadata"])
    )["device"]
    torch.set_num_threads(1)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    layout, routes, aliases = t.donors._layout()
    need(len(routes) == j.ROUTES, "FX_ROUTES")
    files = {}
    years = {}
    calls = 0
    for y in ex.COUNTS:
        net, before = models.pop(str(y))
        net.to(dev)
        fit, later = ex.origin(book, y)
        base = ex.read_previous(p, guard, "hyt1", y, book, fit, later)
        ck = j.mx.extract(base, "readout_")
        cache = ex.a.load_named(p["inputs"][ex.clock.FILES[y - 2022]], guard, t.KEYS)
        ex.compare_keys(book, later, cache)
        ii = sample(len(later))
        rows = book["rows"][later[ii]]
        donor = t.paths.donors(provider, rows)
        out = dict(
            rows=rows,
            issue=book["issue"][later[ii]],
            donor_rows=donor,
            donor_issue=provider.issue_ns[donor],
            control=base["q"][ii],
            alternatives=np.empty((len(ii), len(routes), 5)),
            positions=ii,
        )
        need(np.all(out["donor_issue"] + 7 * m.DAY <= out["issue"]), "FX_WEEK")
        contact = np.zeros(len(routes), int)
        counts = []
        with net.register_forward_hook(lambda *_: counts.append(1)):
            for sl in ex.a.batches(len(rows)):
                now = provider.gather(rows[sl], max_rows=ex.a.B)
                other = _donor_batch(provider, donor[sl])
                t.donors._check(now, layout, aliases)
                t.donors._check(other, layout, aliases)
                z, _ = t.emit(net, now)
                _control(out["control"][sl], z, cache["hidden"][ii[sl]], ck)
                for number, route in enumerate(routes.values()):
                    v, _ = t.emit(net, t.donors.replace(now, other, route))
                    out["alternatives"][sl, number] = m.predict(v, ck)[0]
                    contact[number] += np.any(v != z, axis=1).sum()
        t.a.bookend(net, before)
        calls += len(counts)
        need(
            (contact > 0).all() and np.isfinite(out["alternatives"]).all(), "FX_CONTACT"
        )
        item, after = ex.output(p, guard, y, out)
        ex.compare_keys(book, later[ii], after)
        files[ex.filename("fxprobe", y)] = item
        years[str(y)] = dict(
            routes=list(routes),
            distinct_donors=len(np.unique(donor)),
            rows=len(ii),
            changed=contact.tolist(),
            calls=len(counts),
        )
        del net, before
    need(
        torch.equal(rng[0], torch.get_rng_state())
        and torch.equal(rng[1], torch.cuda.get_rng_state()),
        "FX_RNG",
    )
    return dict(
        outputs=files,
        optimizer_updates=0,
        years=years,
        native_forwards=calls,
        model_weights_unchanged=True,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        decision=dict(status="FROZEN_ONLY"),
    )


def _only(p, guard, key):
    # Hash the complete parent including its learned matrices. Do not inflate unused 2GB columns.
    ref = p["inputs"][key]
    guard["active_inputs"] = [ref["path"]]
    try:
        path = ex.h.typed(ref)
        need(ex.ref(path) == ref, "FX_FROZEN_HASH")
        with np.load(path, allow_pickle=False) as archive:
            need(
                set(archive.files) == set(p["headers"][key])
                and len(archive.files) == len(p["headers"][key]),
                "FX_FROZEN_HEADER",
            )
            return {
                k: archive[k]
                for k in ("rows", "issue", "last_fit_ns", "q", "p", "base")
            }
    finally:
        guard["active_inputs"] = []


def _load(p, guard, book):
    q = {}
    groups = {}
    probes = []
    for fold in old.pool.FOLDS:
        y = fold.YEAR
        fit, later = ex.origin(book, y)
        prior = np.broadcast_to(m.prior(book["state"][fit]), (len(later), 5))
        q.setdefault("prior", []).append(prior)
        for k in j.REPORT:
            row = _only(p, guard, ex.filename(k, y))
            ex.compare_keys(book, later, row)
            need(
                np.array_equal(prior, row["base"])
                and np.all(row["last_fit_ns"] == book["issue"][fit[-1]])
                and np.allclose(m.law(row["q"]), row["p"], atol=1e-12, rtol=0),
                "FX_COMMON",
            )
            q.setdefault(k, []).append(row["q"])
        (key,) = fold.FILES
        raw = ex.a.load_named(p["inputs"][key], guard, p["headers"][key])
        ex.compare_keys(book, later, raw)
        cut = old._receipt(p, fold.PLAN)
        masks = dict(old.blocks.masks(raw, cut["cuts"], cut["limits"]))
        masks.update(old._regimes(book["regime"][later]))
        for tag, value in masks.items():
            groups.setdefault(tag, []).append(value)
        key = ex.filename("fxprobe", y)
        obs = ex.a.load_named(p["inputs"][key], guard, p["headers"][key])
        ix = sample(len(later))
        ex.compare_keys(book, later[ix], obs)
        need(
            np.array_equal(obs["positions"], ix)
            and np.array_equal(obs["control"], q["hyt1"][-1][ix])
            and np.all(obs["donor_issue"] + 7 * m.DAY <= obs["issue"]),
            "FX_PROBE_ALIGNMENT",
        )
        probes.append((obs, book["state"][later[ix]]))
    return (
        {k: np.concatenate(v) for k, v in q.items()},
        {k: np.concatenate(v) for k, v in groups.items()},
        probes,
    )


def donors(probes):
    axis = [v["issue"] for v, _ in probes]
    weeks, _, _ = old.pool.stratified(axis)
    truth, use = m.labels(np.concatenate([s for _, s in probes]))
    base = np.concatenate([v["control"] for v, _ in probes])
    swap = np.concatenate([v["alternatives"] for v, _ in probes])
    known = use[:, 2]
    up = truth[known, 2]
    years = np.repeat(list(ex.COUNTS), j.PROBES)
    extra = {}
    for i, k in enumerate(ex.t.donors._layout()[1]):
        a, b = base[known, 2], swap[known, i, 2]
        delta = old._loss(up, b) - old._loss(up, a)
        all_rows = np.full(len(known), np.nan)
        all_rows[known] = delta[:, 0]
        ci = control.resample(axis, np.split(all_rows, len(axis)))
        need(np.all(np.isfinite(ci)), "FX_DONOR_INTERVAL")
        extra[k] = dict(
            changed=int(np.sum(abs(base[:, 2] - swap[:, i, 2]) > 1e-12)),
            mean_abs=float(abs(base[:, 2] - swap[:, i, 2]).mean()),
            n=int(known.sum()),
            supported=old._support(up, [a, b], weeks[known]),
            delta_log=float(delta[:, 0].mean()),
            lo=float(ci[0]),
            hi=float(ci[1]),
            delta_brier=float(delta[:, 1].mean()),
            annual={
                str(y): float(delta[years[known] == y, 0].mean()) for y in ex.COUNTS
            },
            conditional_order="swap minus frozen T1, exploratory unadjusted intervals",
        )
    return dict(rows=len(known), unique=int(known.sum()), routes=extra)


def collect(p, guard, book):
    d = {k: v[book["year"] >= 2022] for k, v in book.items() if k not in ex.data.WARMUP}
    ledger = control.ledger(d)
    q, groups, probes = _load(p, guard, book)
    indicator = donors(probes)
    pairs = {}
    verdict = {}
    for a, b in j.PAIRS:
        name = a + "_vs_" + b
        result = j.mx.scores.compare(
            d, q[a], q[b], q["hyt1"], q["prior"], groups, **j.SCOPE
        )
        mxreport._audit(q, d, ledger, result, a, b)
        pairs[name] = result
        verdict[name] = result["decision"]["status"]
        print("verified", name, flush=True)
    # Auditable secondary contrasts only. No additional selection.
    pages = {}
    for key in ("2022", "2023", "2024", "pooled"):
        choice = d["year"] >= 2022 if key == "pooled" else d["year"] == int(key)
        rows = {k: d[k][choice] for k in j.mx.scores.COLUMNS}
        values = {("T1" if k == "hyt1" else k): v[choice] for k, v in q.items()}
        pages[key] = dict(
            pairs=old.scores.pairs(rows, values),
            models={
                k: old.scores.report(rows, v, m.law(v), values["prior"], detail=False)
                for k, v in values.items()
            },
        )
    return dict(
        comparisons=pairs,
        indicator_donors=indicator,
        diagnostics=pages,
        outputs={},
        optimizer_updates=0,
        unique_issued=len(d["issue"]),
        support=ledger[1].sum(0).tolist(),
        decision=dict(
            status="VERIFIED",
            paired=verdict,
            development_authorized=False,
            selection=False,
        ),
    )
