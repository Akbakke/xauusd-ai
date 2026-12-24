"""Physical tails and exact category paths of the independent restore."""

from types import SimpleNamespace

import pytest
import torch
from gx1.audit import native_m5_post_hit_restore_v1 as r


def test_exclusive_year_tail():
    axes = {
        "2021": dict(first_source_row=0, last_source_row=256, rows=257),
        "2022": dict(first_source_row=257, last_source_row=513, rows=257),
    }
    where = dict(first_source_row=0, last_source_row=512, rows=513)
    pieces = r.batches(axes, where)
    assert [(v["batches"], v["tail"]) for v in pieces] == [(2, 1), (1, 0)]
    assert pieces[1]["stop"] == 513
    with pytest.raises(ValueError, match="RESTORE_CONTIGUOUS"):
        r.batches(
            {**axes, "2022": dict(first_source_row=258, last_source_row=513, rows=256)},
            where,
        )


def test_no_fake_padding():
    axes = {"2024": dict(first_source_row=4, last_source_row=29, rows=26)}
    with pytest.raises(ValueError, match="RESTORE_COVERAGE"):
        r.batches(axes, dict(first_source_row=4, last_source_row=30, rows=27))


@pytest.mark.parametrize("bad", ["", "null", "missing", "wrong", "nan"])
def test_embedding_rows(bad):
    x = torch.tensor([[0, 2], [1, 2]], dtype=torch.long)
    emb = torch.nn.Embedding(5, 4)
    g = torch.autograd.grad(emb(x).sum(), emb.weight)[0]
    if bad == "null":
        g = None
    if bad == "missing":
        g[1].zero_()
    if bad == "wrong":
        g[3].fill_(1.0)
    if bad == "nan":
        g[4].fill_(float("nan"))
    if bad:
        with pytest.raises(ValueError, match="RESTORE_"):
            r.touched(g, x)
    else:
        assert r.touched(g, x) == [0, 1, 2]


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4)])
def test_same_number_wrong_field_fails(shape):
    g = torch.ones(shape)
    g[..., 1] = 0
    assert r.exact_columns(g, {0, 2, 3}) == 3
    with pytest.raises(ValueError, match="RESTORE_FIELDS"):
        r.exact_columns(g, {0, 1, 3})


def test_logit_contact_distinguishes_missing_from_constant():
    fields = dict(
        signal=[f"s{k}" for k in range(13)] + ["smc_swing_state"],
        mtf=[f"m{k}" for k in range(86)] + ["mtf_smc_swing_state"],
        ctx_cont=["fixed", "varied"],
        ctx_cat=["session_id"],
    )
    profile = dict(physical_field_names=fields, generic_snap_signal_indices=range(14))
    provider = SimpleNamespace(profile=profile)

    def embedding():
        return torch.nn.Embedding.from_pretrained(torch.ones(2, 1), freeze=False)

    model = torch.nn.Module()
    net = model.backbone = torch.nn.Module()
    net.signal_nominal_embeddings = {"13": embedding()}
    net.ctx_cat_embeddings = [embedding()]
    net.mtf_nominal_embeddings = {}
    x = dict(
        seq_x=torch.zeros(3, 1, 14, requires_grad=True),
        snap_x=torch.zeros(3, 14, requires_grad=True),
        ctx_cont=torch.tensor([[0.0, 1.0], [0.0, 0.0], [0.0, -1.0]], requires_grad=True),
        ctx_cat=torch.tensor([[0], [1], [1]]),
    )
    for tf in r.base.TIMEFRAMES:
        net.mtf_nominal_embeddings[tf.lower() + "_86"] = embedding()
        x["seq_" + tf.lower()] = torch.zeros(3, 1, 87, requires_grad=True)
    codes = net.ctx_cat_embeddings[0](x["ctx_cat"][:, 0])[:, 0]
    logit = x["ctx_cont"][:, 0] + codes * torch.tensor([1, 0, 0])
    result = r.logit_contact(model.eval(), provider, x, logit, retain_graph=True)
    padded = torch.cat([logit, logit[:1].expand(29)])
    tracked = {"used": padded, "unused": x["seq_d1"]}
    check = r.logit_contact(model, provider, x, padded[:3], retain_graph=True, encoders=tracked)
    assert check.pop("families") == {"used": pytest.approx(3**0.5), "unused": 0.0}
    assert check == result
    with pytest.raises(ValueError, match="RESTORE_PADDING"):
        r.logit_contact(model, provider, x, padded[1:4], retain_graph=True, encoders=tracked)
    zero = r.logit_contact(model, provider, x, logit - logit)
    assert zero["numeric"]["ctx_cont"]["contact"] == 0
    assert result["numeric"]["ctx_cont"] == dict(
        expected=2, contact=1, missing=["varied"], varying=1, constant=["fixed"]
    )
    assert result["numeric"]["seq_d1"]["contact"] == 0
    assert result["embedded"]["session"] == dict(
        expected=2, contact=1, missing=[1], varying=True
    )
    with pytest.raises(ValueError, match="RESTORE_FIELDS"):
        r.contact(model, provider, x, x["seq_x"][:, :, :1] + 1)


def test_t75_logit_split_keeps_the_fixed_contribution_and_counts_ties():
    import numpy as np
    from gx1.audit import native_m5_post_hit_h1_t75_probe_v1 as j

    head = SimpleNamespace(base_log_odds=torch.tensor([-1.5, -1.0]), bias=torch.tensor([0.0, 0.25]))
    saved = np.array([[-1.5, -0.5], [-1.0, -0.5]])
    x = j.split(head, saved)
    assert x["fixed"] == -0.75 and x["fixed_dominates"] and x["up"] == 0
    assert x["residual_mean"] == 0 and x["residual_sd"] == 0.25
    x = j.split(head, np.array([[0.0, -1.0], [-1.0, -1.0]]))
    assert x["ties"] == x["up"] == 1 and not x["fixed_dominates"]
    with pytest.raises(ValueError, match="T75_PROBE_SAVED"):
        j.split(head, np.array([[0.0, np.nan]]))


def test_t75_equal_probe_separates_shared_encoders_by_clock():
    from gx1.audit import native_m5_post_hit_h1_t75_equal_probe_v1 as j

    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = SimpleNamespace(
                specialist_encoder={k: torch.nn.Identity() for k in j.MODEL_NATIVE_TRAINING_SPECIALISTS},
                mtf_family_encoder={k: torch.nn.Identity() for k in j.MODEL_NATIVE_TRAINING_SPECIALISTS},
            )

        def forward(self, value):
            net = self.backbone
            parts = [e(value + 1) for e in net.specialist_encoder.values()]
            for i in range(5):
                parts.extend(e(value + 2 + i) for e in net.mtf_family_encoder.values())
            return None, sum(parts)

    model = Dummy()
    x = {"value": torch.zeros(3, 1, 1, requires_grad=True)}
    result, outputs = j.traced_forward(model, x)
    assert len(outputs) == 48 and result.shape == (32, 1)
    for i, t in enumerate(("local", "M5", "M15", "H1", "H4", "D1"), 1):
        for k in j.MODEL_NATIVE_TRAINING_SPECIALISTS:
            assert (outputs[t + "." + k] == i).all()
    for encoders in vars(model.backbone).values():
        assert not any(m._forward_hooks for m in encoders.values())
    item = {k: dict(logit_error=0.0, changed=0) for k in ("fixed", "mixed", "gradient", "reconstruction")}
    item["paths"] = {"up": dict(numeric={}, embedded={}, families={"D1.trend": 0.0})}
    assert j.decision({"2022": {"shared": item}})["stops"] == ["2022_shared_up_D1.trend"]
    item["paths"]["up"]["families"]["D1.trend"] = 1.0
    item["fixed"]["logit_error"] = 1e-9
    assert j.decision({"2022": {"shared": item}})["stops"] == ["2022_shared_fixed"]
