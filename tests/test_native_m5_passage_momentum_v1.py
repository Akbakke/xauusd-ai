"""Synthetic controls for the bounded TRAIN continuation. No model files."""

import copy
import numpy as np
import pytest
import torch

from gx1.audit import native_m5_passage_momentum_v1 as job


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = torch.nn.Linear(2, 128)
        self.readout = torch.nn.Linear(128, 8)
        self.readout.register_buffer("base_logits", torch.zeros(4))

    def forward(self, z):
        return (z,)


def test_mask_only_incoming_first_moment_and_cold_state():
    torch.manual_seed(19)
    original = Tiny()
    native = job.w.optimizer(original)
    for p in original.parameters():
        p.grad = torch.randn_like(p)
    native.step()
    for s in native.state.values():
        s["step"].fill_(32)
    candidate, opt = copy.deepcopy((original, native))
    expected, manual = copy.deepcopy((original, native))
    handle, calls = job.install_mask(candidate, opt, 32)
    for step in (33, 34, 35, 36):
        for p, q, r in zip(
            original.parameters(),
            candidate.parameters(),
            expected.parameters(),
            strict=True,
        ):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
            r.grad = p.grad.clone()
        manual.state[expected.readout.weight]["exp_avg"][:4].zero_()
        for o in (native, opt, manual):
            o.step()
        for p, q, r in zip(
            original.parameters(),
            candidate.parameters(),
            expected.parameters(),
            strict=True,
        ):
            assert torch.equal(q, r)
            for k in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(opt.state[q][k], manual.state[r][k])
                if k != "exp_avg" or p is not original.readout.weight:
                    assert torch.equal(opt.state[q][k], native.state[p][k])
            if p is original.readout.weight:
                assert torch.equal(q[4:], p[4:]) and not torch.equal(q[:4], p[:4])
            else:
                assert torch.equal(q, p)
        if step == 34:
            handle.remove()
            assert calls == [33, 34]
            saved = job.w.snapshot(
                {"sequence": candidate}, {"sequence": opt}, 34, {"contract": 1}
            )
            candidate = Tiny()
            opt = job.w.optimizer(candidate)
            job.w.restore(
                {"sequence": candidate},
                {"sequence": opt},
                saved,
                34,
                {"contract": 1},
                job.w.digest(saved),
            )
            handle, calls = job.install_mask(candidate, opt, 34)
    handle.remove()
    assert calls == [35, 36]


@pytest.mark.parametrize("defect", ["cursor", "shape", "absent"])
def test_invalid_mask(defect):
    model = Tiny()
    if defect == "shape":
        model.readout = torch.nn.Linear(128, 9)
    opt = job.w.optimizer(model)
    weight = model.readout.weight
    weight.grad = torch.ones_like(weight)
    opt.step()
    slot = opt.state[weight]
    slot["step"].fill_(34 if defect == "cursor" else 32)
    if defect == "absent":
        slot["exp_avg"].zero_()
    handle, calls = job.install_mask(model, opt, 32)
    with pytest.raises(ValueError, match="MOMENTUM_SLOT"):
        opt.step()
    assert not calls
    handle.remove()


def test_reference_and_replay_are_exact():
    warm = dict(steps=[33, 34, 35, 36], final_sha256="state")
    job.require_replay([35, 36], "state", warm)
    with pytest.raises(ValueError, match="MATCHED_REPLAY"):
        job.require_replay([35, 36], "changed", warm)
    row = dict(
        cursor=33,
        year=2021,
        batch_index=32,
        support=5,
        losses=dict(compact=2.0, sequence=3.0),
        arms=dict(compact={}, sequence=dict(norm_before_clip=0.4)),
    )
    job.parity(row, row)
    for key in ("compact", "sequence"):
        bad = copy.deepcopy(row)
        bad["losses"][key] += 0.00001
        with pytest.raises(ValueError, match="MATCHED_TRAJECTORY"):
            job.parity(bad, row)
    with pytest.raises(ValueError, match="MATCHED_TRAJECTORY"):
        job.parity(dict(row, year=2022), row)


def test_full_probe_denominators_and_year_rejection(monkeypatch):
    n = 8192
    years = np.repeat(np.arange(2021, 2025), 2048)
    stamps = np.array([np.datetime64(str(y), "ns").astype(int) for y in years])
    pack = dict(issue_ns=stamps, current_sign=np.resize(np.array([0, 2]), n))
    clock = torch.ones(n, 288, dtype=torch.bool)
    outcome = torch.tensor([1, 2, 1, 2, 3, -1, 1, 2]).repeat(n // 8)
    end = torch.tensor([2, 2, 3, 4, 2, 12, 2, 5]).repeat(n // 8)
    z = torch.zeros(256, 287, 4)

    def batch(*args):
        yield None, {"z": z}, None, None

    monkeypatch.setattr(job.w, "batches", batch)
    control = job.probe(Tiny().eval(), None, (pack, (end, outcome), clock))
    for k in ("all", "2023"):
        group = control["groups"][k]
        base = group["baseline"]
        assert base["observed_up60"] == 0.5 and base["observed_hit10"] == 0.5
        assert base["observed_hit60"] == 0.875 and base["p_up60"] == 0.5
        assert base["hit10"] == 0.75
        assert group["scores"]["rows"] == (8192 if k == "all" else 2048)
    candidate = copy.deepcopy(control)
    for k in ("all", "2023"):
        g = candidate["groups"][k]
        g["baseline"]["separation60"] += 0.001
        g["scores"]["by_minute"]["60"]["common"]["auc"] += 0.0001
    assert job.screen(candidate, control)["passed"]
    candidate["groups"]["2023"]["baseline"]["brier10"] += 0.0001
    assert not job.screen(candidate, control)["passed"]
