"""Synthetic only. No state, provider snapshot, outcome or GPU access."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gx1.audit import native_m5_hybrid_transformer_v1 as t


def test_budget_and_geometry():
    assert t.CALLS == 1678 == sum(len(list(t.a.batches(n))) + 6 for n, _ in t.PREFIX.values())
    assert t.KEYS == ("rows", "issue", "hidden", "probs")
    assert len(t.FILES) == len(t.YEARS) == 3 and len(t.donors._layout()[1]) == 14
    for n in (70881, 70684, 70943):
        slices = t.replay_slices(n)
        assert slices[0].start == 0 and slices[-1].stop == n
        assert slices[1].start <= n // 2 < slices[1].stop
        assert all(s in list(t.a.batches(n)) for s in slices)
    bars = np.array([[3., 3., 3., 3.], [3., 6., 2., 5.], [5., 6., 2., 3.]])
    np.testing.assert_array_equal(t.geometry(bars), [[0, 0, 0], [.5, .25, .25], [-.5, .25, .25]])
    with pytest.raises((ValueError, RuntimeError), match="HYBRID_T_OHLC"):
        t.geometry(bars[:, ::-1])


def test_purge_and_normalization_population():
    year = "2022"
    n, cut = t.PREFIX[year][0], t.warm.cut_ns(int(year))
    lo = t.decade.PRIOR
    first, last = cut - 360 * t.decade.DAY, cut - t.decade.DAY - 1
    train = dict(first_source_row=lo, last_source_row=lo+n-1, excluded_tail=265,
                 first_issue_ns=first, last_issue_ns=last, last_target_maturity_ns=cut-1,
                 rows=n, issue_ns_sha256="issues", source_rows_sha256="rows")
    pop = dict(context_rows=n, issue_rows=n, first_issue_ns=first, last_issue_ns=last,
               cutoff_ns=cut, selected_source_rows_sha256="rows", selected_issue_ns_sha256="issues")
    score = dict(first_issue_ns=cut, first_source_row=lo+n+265, last_target_maturity_ns=cut+t.decade.DAY)
    t.check_prefix(year, train, score, pop)
    for axis, held, norm in (
        (dict(train, last_issue_ns=last+1, last_target_maturity_ns=cut), score, dict(pop, last_issue_ns=last+1)),
        (train, dict(score, first_issue_ns=cut-1), pop),
        (train, score, dict(pop, selected_source_rows_sha256="other")),
        (train, score, dict(pop, context_rows=n-1)),
    ):
        with pytest.raises((ValueError, RuntimeError), match="HYBRID_T_PREFIX"):
            t.check_prefix(year, axis, held, norm)


def test_emit_preserves_model_and_rejects_outcome():
    class Model(torch.nn.Module):
        keys = frozenset(("seq_x",))

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(128))

        def forward(self, seq_x):
            hidden = self.weight * seq_x
            close = hidden[:, :1, :3].expand(-1, 12, -1)
            return SimpleNamespace(close=close), hidden

    model = Model().eval()
    before = t.a.state_arrays(model)
    inp = np.arange(256, dtype=np.float32).reshape(2, 1, 128)
    x, p = t.emit(model, dict(seq_x=inp))
    np.testing.assert_array_equal(x, inp[:, 0])
    np.testing.assert_allclose(p.sum(1), 1)
    inp[1] *= -1
    other, alt = t.emit(model, dict(seq_x=inp))
    np.testing.assert_array_equal(other[0], x[0])
    np.testing.assert_array_equal(alt[0], p[0])
    assert not np.array_equal(alt[1], p[1])
    with pytest.raises((ValueError, RuntimeError), match="HYBRID_T_MODEL_INPUTS"):
        t.emit(model, dict(seq_x=inp, seen=np.ones((2, 12), bool)))
    t.a.bookend(model, before)


def test_gradient_or_donor_disconnect_is_unresolved():
    info = dict(expected=1, contact=1, missing=[])
    contact = dict(numeric={"a": info}, embedded={"b": info}, families={"c": 1.})
    pages = {"2022": dict(contact=contact, changes={"family": dict(hidden=1, probabilities=1)})}
    assert t.decision(pages)["status"] == "FROZEN_PREFIX_ONLY"
    info["missing"] = ["three"]
    contact["families"]["c"] = 0.
    pages["2022"]["changes"]["family"]["probabilities"] = 0
    assert t.decision(pages)["stops"] == ["2022:a", "2022:b", "2022:c", "2022:family"]


def test_scale_and_mask_are_independently_checked():
    class Net:
        _input_normalization_field_names = {
            "signal": ["close_distance_below_high_range_fraction", "close_range_observed"]
        }
        input_norm_signal_center = torch.tensor([.5, 0.])
        input_norm_signal_scale = torch.tensor([.25, 1.])
        input_norm_signal_binary_mask = torch.tensor([False, True])
        input_norm_signal_categorical_mask = torch.tensor([False, False])
        entry_q_joint_in = SimpleNamespace(weight=torch.zeros(1))
        fault = False

        def require_input_normalization_state(self):
            assert self.input_norm_signal_scale[0] == .25

        def _normalize_input_surface(self, x, *, surface):
            assert surface == "signal"
            y = x.clone()
            y[..., 0] = torch.asinh((x[..., 0].double() - .5) / .25).float()
            if not self.fault:
                y[..., 0] *= x[..., 1]
            return y

    net = Net()
    batch = {"seq_x": np.array([[[0., 0.], [.75, 1.]]], np.float32)}
    assert t.normalization(net, batch)["seq_x"]["columns"] == 2
    net.fault = True
    with pytest.raises(AssertionError):
        t.normalization(net, batch)


def test_provider_rejects_an_unclosed_higher_clock():
    start = np.datetime64("2023-01-10", "ns").astype(np.int64)
    rows = np.arange(3, dtype=np.int64)
    ns = start + rows * t.indicator.native.BAR_NS
    provider = SimpleNamespace(tf_times={}, tf_tails={}, tf_source_rows={})
    for tf in t.indicator.native.TIMEFRAMES:
        delta = int(t.indicator.native.htf.MULTI_TF_SHIFT[tf].value)
        n = t.indicator.native.WINDOWS[tf]
        provider.tf_times[tf] = start + delta * np.arange(-n, 4, dtype=np.int64)
        provider.tf_source_rows[tf] = np.arange(n+4)
        provider.tf_tails[tf] = np.searchsorted(provider.tf_times[tf] + delta, ns, side="right") - 1
    assert len(t.check.check_tails(provider, rows, ns)) == 5
    for tf in ("M15", "H1", "H4", "D1"):
        provider.tf_tails[tf][-1] += 1
        with pytest.raises((ValueError, RuntimeError), match="PROVIDER_CLOSED:" + tf):
            t.check.check_tails(provider, rows, ns)
        provider.tf_tails[tf][-1] -= 1


def test_result_checks_real_dimension_metadata_and_replay_budget():
    p = dict(years=list(t.YEARS), protocol=t.protocol(), output_names=list(t.FILES), train_axes={}, axes={},
             maximum_native_forwards=t.CALLS, maximum_gradient_calls=3)
    out = dict(native_forwards=t.CALLS, gradient_calls=3, model_weights_unchanged=True, rng_unchanged=True,
               predictions_identical=True, outputs={}, pages={}, cuda_peak_reserved_bytes=1,
               source=dict(rows=t.decade.STOP-t.decade.PRIOR, times=dict.fromkeys(t.indicator.native.TIMEFRAMES)),
               optimizer_updates=0, training_authorized=False, dev_scored=False, test_data_used=False, selection=False,
               scaling_authorized=False, independent_confirmation=False, economic_edge_proven=False)
    for y, file, size in zip(t.PREFIX, t.FILES, (70881, 70684, 70943), strict=True):
        n = t.PREFIX[y][0]
        p["train_axes"][y] = dict(rows=n, source_rows_sha256=y, issue_ns_sha256="UTC")
        p["axes"][y] = dict(rows=size)
        out["outputs"][file] = dict(
            arrays=dict(path=str(t.ROOT / file)),
            array_headers=dict(rows=dict(sha256=y), issue=dict(sha256="UTC"),
                               hidden=dict(shape=[n, 128], dtype="<f4"), probs=dict(shape=[n, 3], dtype="<f8")))
        def contacts(counts):
            return {str(i): dict(expected=n, contact=n, missing=[]) for i, n in enumerate(counts)}
        out["pages"][y] = dict(replayed=2*t.a.B+size%t.a.B, single_exact=True, rows=[5,6,7], donor_rows=[1,2,3],
                               changes={r: dict(hidden=1, probabilities=1) for r in t.donors._layout()[1]},
                               normalization=dict.fromkeys(range(8)),
                               contact=dict(numeric=contacts([260,185,75,255,255,255,255,255]),
                                            embedded=contacts([1]*7), families=dict.fromkeys(t.probe.FAMILIES, 1.)))
    out["decision"] = t.decision(out["pages"])
    assert t.check_result(out, p)
    with pytest.raises((ValueError, RuntimeError), match="HYBRID_T_RESULT"):
        t.check_result(dict(out, native_forwards=t.CALLS-1), p)
    out["outputs"][t.FILES[0]]["array_headers"]["hidden"]["shape"][1] = 127
    with pytest.raises((ValueError, RuntimeError), match="HYBRID_T_REPLAY"):
        t.check_result(out, p)
