"""Only synthetic, including the real sequence model and the previous scorer."""

import numpy as np
import pytest
import torch
from tests import test_native_m5_first_passage_sequence_forward_v1 as routing
from tests.test_native_m5_post_hit_v1 import refs, data, up, down, both, make
from tests.test_native_m5_passage_conditional_paths_v1 import sequence
from gx1.audit import native_m5_post_hit_level_v1 as s
from gx1.models import native_m5_close_level_v1 as level


def test_exact_level_route_and_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(routing, "f", s)
    validate = routing.run.validate_route
    monkeypatch.setattr(
        routing.run, "validate_route", lambda *args: validate(*args, job=s)
    )
    for dry in (False, True):
        routing.test_exact_protected_route(dry)
    routing.test_shell_matches_only_the_exact_new_pair(tmp_path)


def test_no_current_outcome_or_nonissued_row_can_move_the_reference():
    tick = 5 * level.MINUTE
    day0 = np.datetime64("2025-12-25T00:00", "ns").astype(np.int64)
    t = day0 + np.array(
        [0, tick, 2 * tick, level.WEEK, level.WEEK + tick, 2 * level.WEEK + 2 * tick]
    )
    issued = np.array([True, False, True, True, True, True])
    r = np.array([0.5, 6.0, 0.25, -0.3, -0.1, 1.0])
    d, n = level.gap_from_history(t, issued, r)
    np.testing.assert_array_equal(n, [0, 1, 1, 2, 2, 0])
    np.testing.assert_allclose(d, [0, 0.5, 0.5, 0.375, -0.025, 0])
    r[3:] = 100.0
    np.testing.assert_array_equal(level.gap_from_history(t, issued, r)[0][:4], d[:4])
    with pytest.raises(ValueError, match="LEVEL_CLOCK"):
        level.gap_from_history(t[::-1], issued, r)


def test_carry_across_split_conserves_mass_and_prior():
    t = level.WEEK * 2 + np.arange(2800) * 5 * level.MINUTE
    issued = np.arange(len(t)) % 5 != 3
    init = np.tile([0.1, 0.48, 0.42], (len(t), 1))
    prior = np.log(0.48 / 0.42)
    raw = np.full(len(t), prior)
    initial = level.forecast(t, issued, raw, prior, init)
    assert np.array_equal(initial[0], raw) and np.array_equal(initial[1], init)
    raw += np.sin(np.arange(len(t)) * 0.05)
    prob = level.replace_side(init, raw)
    out = level.forecast(t, issued, raw, prior, prob)
    assert np.array_equal(out[1][:, 0], prob[:, 0])
    np.testing.assert_allclose(out[1].sum(1), 1, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.log(out[1][:, 1] / out[1][:, 2]), out[0], atol=1e-14)
    split = 2451
    i = np.searchsorted(t, t[split - 1] - level.WEEK)
    restored = level.forecast(t[i:], issued[i:], raw[i:], prior, prob[i:])
    for x, y in zip(out, restored, strict=True):
        np.testing.assert_allclose(x[split:], y[split - i :], rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="LEVEL_LOG_ODDS"):
        level.forecast(t, issued, -raw, prior, prob)


@torch.no_grad()
def test_real_joint_gates_reproduce_direct_contrast_and_detect_wrong_sign():
    torch.manual_seed(17)
    m, run, _ = sequence()
    s.post.task.attach(m, refs())
    m.eval()
    net = m.backbone
    m.readout.close_weight.normal_(std=0.002)
    m.readout.close_bias.normal_(std=0.003)
    net.entry_q_joint_norm.bias.normal_(std=0.003)
    capture = {}

    def record(layer, args, out):
        if args[0].ndim == 3:
            assert layer not in capture
            capture[layer] = (args[0][:, 0], out[:, 0])

    hooks = [
        k.register_forward_hook(record)
        for k in (net.entry_q_joint_norm, net.entry_q_joint_in)
    ]
    try:
        output, h = run(m)
    finally:
        for hook in hooks:
            hook.remove()
    args = (
        net,
        m.readout,
        capture[net.entry_q_joint_norm][0],
        capture[net.entry_q_joint_in][1],
        h[:, 0],
    )
    gap = output.close[:, 11, 1].double() - output.close[:, 11, 2].double()
    parts, err, prior, bias = s.contributions(*args, gap)
    assert s.AT == 11 and parts.shape == (1, 5) and err.max() < 1e-5
    np.testing.assert_allclose(parts.sum() + prior + bias, gap, atol=1e-5)
    with pytest.raises(ValueError, match="LEVEL_GAP_RECONSTRUCTION"):
        s.contributions(*args, -gap)


@torch.no_grad()
def test_same_rows_and_denominators_as_original_scorer():
    facts = [
        data(up, 99.25, down),
        data(down, 100.75, up),
        data(both, 100.0),
        data(up, 99.25, None, missing=(34,)),
        data(up, 99.25, down, missing=(42,)),
    ]
    state = np.concatenate([f[-1] for f in facts])
    y = torch.cat([f[0][-1] for f in facts]).numpy()
    clock = torch.cat([f[1] for f in facts])
    out = make()(torch.ones((5, 2)))
    b = s.base
    curves = b.issue_values(
        {k: out if k in b.VERSIONS else out.first for k in b.FIRST}, clock
    )
    original = b.report(curves, y, state, np.ones(5), None, None, False)
    values = {k: curves["sequence_" + k] for k in ("first", "constant", "turn")}
    values.update(
        state=state,
        side=y[:, 11],
        issued=np.ones(5, bool),
        raw=curves["sequence_gap"][:, 11],
        fixed=np.array([-1.0, 1.0, 1.0, -1.0, 1.0]),
        parts=np.zeros((5, 5)),
        drift=np.zeros(5),
    )
    assert values["side"].tolist() == [2, 1, 0, 2, -1]
    m = s.stats(values, slice(None), original)
    assert m["fixed"]["correct"] == m["fixed"]["n"] == 3 and m["fixed"]["up_calls"] == 1
    assert m["first"]["n"] == m["turn"]["n"] == 4
    values["turn"] = np.zeros_like(values["turn"])
    with pytest.raises(ValueError, match="LEVEL_PAIRED_ROWS"):
        s.stats(values, slice(None), original)
