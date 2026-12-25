"""Focused synthetic oracle checks. No market payload or learned parameters."""

from io import BytesIO

import numpy as np
import pytest

from gx1.audit import native_m5_hybrid_data_v1 as data


def tape(n, start="2022-01-10T00:05"):
    t = np.datetime64(start, "ns").astype(np.int64) + np.arange(n) * data.BAR
    px = np.tile([100., 100.25, 99.75, 100.], (n, 1))
    return t, px


def packet(t, px, rows):
    unit = np.ones(len(t))
    scale = unit, t // (12 * data.BAR) * (12 * data.BAR), px[:, 3]
    return data.inputs(t, px, unit, scale, rows, 2022)


@pytest.mark.parametrize("state,up,down,mask", [
    (0, 0, 0, [1, 0, 0, 0, 0]),
    (1, 1, 0, [1, 1, 1, 1, 0]),
    (2, 0, 12, [1, 1, 1, 0, 1]),
    (3, 1, 12, [1, 1, 1, 1, 0]),
    (4, 8, 7, [1, 1, 1, 0, 1]),
    (5, 12, 12, [1, 1, 0, 0, 0]),
])
def test_classes_and_inclusive_endpoints(state, up, down, mask):
    t, px = tape(13)
    if up:
        px[up, 1] = 100.75
    if down:
        px[down, 2] = 99.25
    origin = packet(t, px, np.array([0]))
    book, _, _ = data.resolve(t, px, origin, t[-1] + data.BAR)
    assert book["state"].tolist() == [state]
    assert book["mask"].tolist() == [mask]
    assert book["first"].tolist() == [[up, down]]
    assert book["quiet"][0] == 0  # no touch is not necessarily a quiet hour
    assert book["mature_ns"][0] == t[-1]
    assert data.summary(book, slice(None))["states"][data.task.STATES[state]] == 1


def test_earlier_hit_does_not_require_a_complete_future():
    t, px = tape(23)
    px[3, 1], px[9, 2] = 100.75, 99.
    t, px = np.delete(t, 5), np.delete(px, 5, axis=0)
    origin = packet(t, px, np.arange(9))
    assert origin["origins"][3].tolist() == [3, 0, 0]
    assert origin["recheck"][3] == 1
    book, _, audit = data.resolve(t, px, origin, t[-1] + data.BAR)
    assert book["first"][0].tolist() == [3, -1]
    assert book["observed"][0].tolist() == [3, 9]
    assert book["reason"][0] == 2 and book["state"][0] == -1
    assert book["seen"][0].sum() == 11 and not book["mask"][0].any()
    assert book["net"][0] == 0 and np.isnan(book["rise"][0])
    assert audit["repeats"] >= 2 and audit["incomplete"] >= 1
    px[3, 2] = 99.25
    simultaneous = packet(t, px, np.arange(9))
    assert simultaneous["origins"][3].tolist() == [0, 0, 3]
    assert simultaneous["recheck"][3] == 0


def test_weekend_and_verified_raw_clock():
    t, px = tape(1, "2022-01-14T22:00")
    book, _, _ = data.resolve(t, px, packet(t, px, np.array([0])), t[0] + data.DAY * 3)
    assert book["reason"][0] == 1 and not book["full"][0]
    assert np.isnan(book["net"][0]) and book["first"].tolist() == [[-1, -1]]


def test_future_mutations_cannot_change_closed_h1_or_observed_issues():
    t, px = tape(280)
    px[:, 1] += np.arange(len(t)) / 180
    px[248, 1] += 1.
    rows = np.arange(230, 250)
    scale = data.frozen.scale.checked_h1(t, px)
    before = data.inputs(t, px, np.ones(len(t)), scale, rows, 2022)
    assert before["h1_closed_ns"][-1] == t[239] < t[249]
    altered = px.copy()
    altered[250:] *= 4
    changed = data.frozen.scale.checked_h1(t, altered)
    after = data.inputs(t, altered, np.ones(len(t)), changed, rows, 2022)
    assert set(before) == set(data.ISSUE)
    assert data.digest(before) == data.digest(after)
    assert not any(x.flags.writeable for x in before.values())
    assert not any(k in before for k in ("reason", "state", "mask", "full", "mature_ns"))
    assert not np.array_equal(scale[0][251:], changed[0][251:])


def test_inconsistent_clock_or_target_is_rejected():
    t, px = tape(23)
    t[7] = t[6]
    with pytest.raises((ValueError, RuntimeError), match="IRECHECK_GRID"):
        packet(t, px, np.arange(10))
    t, px = tape(23)
    origin = packet(t, px, np.arange(10))
    rows, distance = origin["rows"], .75 * origin["h1_atr"]
    z = data.task.targets(t, px, rows, distance, cutoff=int(t[-1] + data.BAR))
    z["state"][0] = 3
    with pytest.raises((ValueError, RuntimeError), match="HYBRID_STATES"):
        data.raw_paths(t, px, rows, distance, z)


def test_only_causal_members_are_loaded(monkeypatch):
    buffers = BytesIO()
    columns = {key: np.arange(2) if key in data.INPUTS else np.array([None], object)
               for key in data.KEYS}
    np.savez(buffers, **columns)
    buffers.seek(0)
    binding = dict(path="synthetic.npz", sha256="synthetic")
    monkeypatch.setattr(data.moves.h, "typed", lambda ref: buffers)
    monkeypatch.setattr(data.moves, "ref", lambda file: binding)
    guard = {}
    selected = data.load_inputs(binding, guard)
    assert tuple(selected) == data.INPUTS and guard["active_inputs"] == []
    assert all(not x.flags.writeable for x in selected.values())


def test_regime_excludes_current_atr_and_preserves_missing_history_and_ties():
    t = np.arange(1, 145) * 12 * data.BAR
    close = np.arange(100., 244.)
    atr = close / 100
    atr[120] *= 2
    ret, r, known = data.regimes(t, close, atr)
    assert np.flatnonzero(known[:, 0])[0] == 120
    assert np.flatnonzero(known[:, 1])[0] == np.flatnonzero(known[:, 2])[0] == 12
    assert np.flatnonzero(known[:, 3])[0] == 24
    expected = [np.log(2), 1., 1., np.log(np.sqrt(np.mean(ret[115:121] ** 2)
                                               / np.mean(ret[97:121] ** 2)))]
    np.testing.assert_allclose(r[120], expected, atol=1e-14, rtol=0)
    close[121:] *= 2
    atr[121:] *= 3
    np.testing.assert_array_equal(data.regimes(t, close, atr)[1][:121], r[:121])
    _, flat, valid = data.regimes(t, np.ones(len(t)), np.zeros(len(t)))
    assert valid[-1].tolist() == [False, False, True, False]
    assert np.isnan(flat[-1, [0, 1, 3]]).all() and flat[-1, 2] == 0


def test_higher_timeframes_are_not_published_early():
    t, px = tape(2500)
    px[:, 0] += np.arange(len(t)) % 5 / 25
    px[:, 3] -= np.arange(len(t)) % 7 / 35
    rows = np.arange(2300, 2400)
    manifest = dict(path="/synthetic", sha256="0" * 64)

    def observed():
        scale = data.frozen.scale.checked_h1(t, px)
        return data.context(t, px, scale, rows, manifest, t[-1]+data.BAR)[0]

    x = observed()
    assert x["tf_known"].all() and (x["tf_closed_ns"] <= t[rows, None]).all()
    assert np.array_equal(x["tf_closed_ns"][:, 0], t[rows])
    assert np.array_equal(x["pre_issue"], t[rows[0]-96:rows[0]])
    assert x["regime_known"].all()
    px[2400:] *= 10
    assert data.digest(x) == data.digest(observed())


def test_ledger_replays_all_years_and_prefixes_before_publication(monkeypatch):
    history = 4 * 288
    parts = [tape(history, "2020-12-14T00:05")]
    parts.extend(tape(36, f"{y}-01-12T00:05") for y in data.YEARS)
    t, px = map(np.concatenate, zip(*parts, strict=True))
    px[history+1::36, 1] = 101.
    px[history+12::36, 2] = 99.
    scale = data.frozen.scale.checked_h1(t, px)
    axes, targets, folds, prefix = {}, {}, {}, {}
    sides = []
    for i, year in enumerate(data.YEARS):
        key = str(year)
        rows = np.arange(history+i*36, history+(i+1)*36)
        axes[key] = data.moves.decade.year_axis(key, rows, t[rows])
        if sides:
            fit = np.arange(history, rows[0])
            folds[key] = dict(axis=dict(first_source_row=history, last_source_row=int(fit[-1]), rows=len(fit),
                                       first_issue_ns=t[fit[0]], last_issue_ns=t[fit[-1]], excluded_tail=0,
                                       last_target_maturity_ns=t[fit[-1]] + data.DAY,
                                       issue_ns_sha256=data.moves.decade.digest(t[fit]),
                                       source_rows_sha256=data.moves.decade.digest(fit)))
            prefix[key] = data.moves.decade.digest(np.concatenate(sides))
        z = data.task.targets(t, px, rows, .75*scale[0][rows], cutoff=int(data.a.base.year_bounds(year)[1]))
        targets[key] = data.digest(z)
        sides.append(data.frozen.labels.base.old.sides(z))
    refs = dict.fromkeys(("2022", "2023", "2024", "pooled"),
                         dict(n=0, correct=0, up=0, up_calls=0, ties=0))
    p = dict(axes=axes, folds=folds, t75=dict(targets=targets, prefix=prefix, past=refs),
             minimum_d1=2, bar_contract=data.native.contract(), expected_boot="synthetic",
             source_spec=dict(manifest=dict(path="/synthetic", sha256="0"*64), cutoff_ns=data.END),
             output_root="/synthetic", inputs={})
    monkeypatch.setattr(data.moves.decade, "PRIOR", history)
    monkeypatch.setattr(data.moves, "size_source", lambda plan, guard: (t, px, np.ones(len(t))))
    monkeypatch.setattr(data.moves.h, "current_live_boot", lambda: "synthetic")
    buffer = BytesIO()

    def save(plan, filename, arrays):
        assert set(arrays) == set(data.KEYS)
        assert arrays["issue"].shape == (144,) and arrays["pre_issue"].shape == (96,)
        np.savez_compressed(buffer, **arrays)
        return {"arrays": filename}

    def load(binding, guard, keys):
        buffer.seek(0)
        with np.load(buffer, allow_pickle=False) as archive:
            return {k: archive[k] for k in keys}

    monkeypatch.setattr(data.a, "save", save)
    monkeypatch.setattr(data.a, "load_named", load)
    audit = data.measure(p, {"denied_attempts": 0, "physical_payload_opens": {"/synthetic/" + data.FILE: 1}})["audit"]
    assert audit["pooled"]["rows"] == 108 and audit["weights"]["rows"] == 72
    assert audit["dev_prefix"]["complete"] == 72
    assert [v["rows"] for v in audit["prefixes"].values()] == [36, 72, 108]
