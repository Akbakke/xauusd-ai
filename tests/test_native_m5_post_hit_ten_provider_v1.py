"""Provider checks with no external data or weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_post_hit_ten_provider_v1 as j


def test_suffix_and_recipe():
    basis = dict(
        batch_rows=256,
        rows_per_partition=[70855, 70881, 70684, 70943],
        fit_rows=283363,
        skipped_unsupported_batches=[],
    )
    visits = j.score.ep.visits(basis)
    recent = dict(basis=basis, post_hit_recipe=j.score.ep.recipe(), visits=visits)
    steps = [dict(visit=x, cursor=x[0]) for x in visits]
    history = dict(
        post_hit_recipe=j.ten.recipe(True),
        evaluation=j.ten.evaluation(),
        visits=[None] * 1663 + [[u[0] + 1663, *u[1:]] for u in visits],
    )
    j.recipes(history, recent, steps)
    history["visits"][-1][-1] = 256
    with pytest.raises(ValueError, match="PROVIDER_VISITS"):
        j.recipes(history, recent, steps)
    history["visits"][-1][-1] = 31
    recent["post_hit_recipe"]["parameters"] = dict(lr=0.0)
    with pytest.raises(ValueError, match="PROVIDER_RECIPE"):
        j.recipes(history, recent, steps)


def test_no_use_of_unready_issues_or_test_maturity():
    start = j.init.base.TEST_START - j.decade.DAY
    clock = np.arange(start - 3 * j.audit.STEP, start + j.audit.STEP, j.audit.STEP, dtype=np.int64)
    p = SimpleNamespace(input_ready=np.ones(4, bool), issue_ns=clock)

    def axis(k):
        return dict(
            first_source_row=0,
            last_source_row=k - 1,
            rows=k,
            first_issue_ns=int(clock[0]),
            last_issue_ns=int(clock[k - 1]),
            last_target_maturity_ns=int(clock[k - 1]) + j.decade.DAY,
            source_rows_sha256=j.decade.digest(np.arange(k, dtype=np.int64)),
            issue_ns_sha256=j.decade.digest(clock[:k]),
        )

    rows, ts = j.axis_rows(axis(3), 2026, p, True)
    assert rows.tolist() == [0, 1, 2] and np.array_equal(ts, clock[:3])
    with pytest.raises(ValueError, match="PROVIDER_ISSUE"):
        j.axis_rows(axis(4), 2026, p, True)
    p.input_ready[1] = False
    with pytest.raises(ValueError, match="PROVIDER_ROWS"):
        j.axis_rows(axis(3), 2026, p, True)


def test_all_five_clocks_exclude_unclosed_and_stale_bars():
    p = SimpleNamespace(tf_times={}, tf_tails={}, tf_source_rows={})
    issue = np.array([j.decade.END - j.decade.DAY], dtype=np.int64)
    for tf in j.f.TIMEFRAMES:
        n = j.f.WINDOWS[tf] + 3
        length = int(j.f.htf.MULTI_TF_SHIFT[tf].value)
        p.tf_times[tf] = issue[0] + np.arange(-n, 1, dtype=np.int64) * length
        p.tf_tails[tf] = np.array([n - 1])
        p.tf_source_rows[tf] = np.arange(n + 1)
    assert len(j.check_tails(p, [0], issue)) == 5
    for delta in (1, -2):
        p.tf_tails["D1"][0] += delta
        with pytest.raises(ValueError, match="PROVIDER_CLOSED:D1"):
            j.check_tails(p, [0], issue)


@pytest.mark.parametrize("key", ["seq_d1", "seq_x", "snap_x", "ctx_cat"])
def test_same_shape_is_insufficient(key):
    raw = {
        k: np.ones((3, 2), np.float32)
        for k in ("seq_x", "snap_x", "ctx_cont", "ctx_cat", "seq_m5", "seq_m15", "seq_h1", "seq_h4", "seq_d1")
    }
    x = dict(issue=[1, 2, 3], tails={}, raw=raw)
    j.compare_windows(x, x)
    bad = {**raw, key: raw[key].copy()}
    bad[key][1, 1] = 0
    with pytest.raises(ValueError, match="PROVIDER_WINDOW_VALUES"):
        j.compare_windows(x, dict(x, raw=bad))
    with pytest.raises(ValueError, match="PROVIDER_WINDOW_CLOCK"):
        j.compare_windows(x, dict(x, issue=[1, 2, 4]))


def test_prediction_guard_runs_before_model():
    model = torch.nn.Identity().eval()
    with pytest.raises(ValueError, match="PROVIDER_TRAIN_ONLY"):
        j.predict(model, {}, np.arange(3) + j.decade.END)
    model.train()
    with pytest.raises(ValueError, match="PROVIDER_TRAIN_ONLY"):
        j.predict(model, {}, np.arange(3))


def test_reject_initial_input_substitution_before_load(monkeypatch):
    plan = dict(origins={"compact": "path"}, inputs={j.a.SHARED_STATE: "other"})
    monkeypatch.setattr(j.w, "read", lambda x: {"outputs": {j.a.SHARED_STATE: {"arrays": "bound"}}})
    with pytest.raises(ValueError, match="INITIAL_FILE"):
        j.w.restore_initial_models(plan, {}, None, {}, None)
