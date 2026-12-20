"""No market files or fitted state. Check the real code paths on synthetic histories."""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from gx1.audit import native_m5_passage_swing_v1 as sw
from gx1.features import smc_v1 as smc
from tests.test_native_m5_passage_conditional_paths_v1 import sequence, COUNTS

gf = sw.a.base.previous.genuine
native = gf.native


@pytest.mark.parametrize(
    "top,bottom,code,bias",
    [
        (106, 96, 0, 1),
        (106, 94, 1, 0),
        (104, 96, 2, 0),
        (104, 94, 3, -1),
        (105, 95, 4, 0),
    ],
)
def test_two_confirmed_pivot_pairs_only_become_visible_after_three_bars(
    top, bottom, code, bias
):
    frame = pd.DataFrame(
        np.tile([101.0, 99.0, 100.0, 2.0], (14, 1)),
        columns=["high", "low", "close", "atr"],
    )
    frame.loc[3, ["high", "low"]] = 105, 95
    frame.loc[10, ["high", "low"]] = top, bottom
    before = smc.compute_smc_mtf_primitives_v1(frame.iloc[:-1])
    current = smc.compute_smc_mtf_primitives_v1(frame)
    assert before[sw.CODE].isna().all() and current[sw.CODE].iloc[:-1].isna().all()
    assert (
        current[sw.CODE].iloc[-1] == code
        and current["mtf_smc_structure_bias"].iloc[-1] == bias
    )
    frame.loc[13, "high"] = 109
    altered = smc.compute_smc_mtf_primitives_v1(frame)
    assert altered[sw.CODE].isna().all()


class SyntheticInputs(SimpleNamespace):
    gather = native.NativeM5FeatureProvider.gather
    _feature_positions = native.NativeM5FeatureProvider._feature_positions


def panel():
    cfg = native.native_m5_feature_provider_contract(technical_only=True)
    alias = cfg["local_value_owners"]["same_M5_exact_aliases"]
    layout = gf._layout(
        dict(
            provider_contract=cfg,
            field_lineage={s: "same_native_M5_owner:" + t for s, t in alias},
        )
    )
    fields = layout["fields"]
    n = 300
    rows = np.arange(n, dtype=np.int64)
    start = 1_704_067_200_000_000_000 + rows * native.BAR_NS
    issue = start + native.BAR_NS
    local = np.zeros((n, len(fields["signal"])), np.float32)
    surfaces = dict(
        signal=local,
        ctx_cont=np.zeros((n, len(fields["ctx_cont"])), np.float32),
        ctx_cat=np.zeros((n, len(fields["ctx_cat"])), np.int64),
    )
    provider = SyntheticInputs(
        profile=layout["profile"],
        issue_ns=issue,
        source_row=rows,
        retained_source_rows=rows,
        input_ready=rows >= 95,
        bar_start_ns=start,
        surfaces=surfaces,
        tf_values={},
        tf_times={},
        tf_tails={},
        tf_source_rows={},
    )
    for k, tf in enumerate(sw.TF):
        span = int(native.htf.MULTI_TF_SHIFT[tf].value)
        times = issue[-1] // span * span + (rows - n) * span
        provider.tf_times[tf] = times
        provider.tf_tails[tf] = np.searchsorted(times, issue - span, side="right") - 1
        provider.tf_source_rows[tf] = rows
        v = np.zeros((n, len(fields["mtf"])), np.float32)
        v[:, 86] = (rows + k) % 5
        provider.tf_values[tf] = v
    local[:, 13] = provider.tf_values["M5"][:, 86]
    ids = rows[-6:-1]
    x = gf._project(provider, layout, issue[ids], ids)
    features = provider.gather(ids, max_rows=5)
    return (
        layout,
        torch.from_numpy(x),
        {k: torch.from_numpy(v) for k, v in features.items()},
    )


def test_all_five_tf_join_and_pool_no_other_coordinates():
    layout, x, features = panel()
    assert (
        layout["profile"]["mtf_indices_by_specialist"]["smc_liquidity_encoder"][15]
        == 86
    )
    indices = sw.columns(layout)
    assert len(indices) == 11 and len(set(sum(indices.values(), []))) == 55
    assert "snapshot:M5" not in indices and indices["snapshot:signal"] == list(
        range(13, 18)
    )
    raw = sw.codes(features)
    sw.compact_values(x, indices, raw)
    y = sw.pooled_compact(x, indices)
    expected = x.clone()
    for _, i, j, _, _ in indices.values():
        expected[:, [i, j]] = x[:, [i, j]].mean(1, keepdim=True)
    assert torch.equal(y, expected) and not torch.equal(x, y)
    assert torch.equal(x[:, indices["snapshot:signal"]].sum(0), torch.ones(5))
    x[0, indices["history:D1"][2]] += 0.01
    with pytest.raises(ValueError, match="SWING_COMPACT_history:D1"):
        sw.compact_values(x, indices, raw)
    features["seq_x"][0, -16, 13] = (features["seq_x"][0, -16, 13] + 1) % 5
    with pytest.raises(ValueError, match="SWING_M5_ALIAS"):
        sw.codes(features)


@pytest.mark.parametrize("bad", [-1, 5, 0.5, np.nan])
def test_reject_invalid_category_before_cast(bad):
    _, _, features = panel()
    features["seq_h4"][0, 0, 86] = bad
    with pytest.raises(ValueError, match="SWING_DOMAIN"):
        sw.codes(features)


def test_lookup_and_pooled_forward_match_equal_table_rows_and_original_survives():
    layout, x, features = panel()
    indices = sw.columns(layout)
    with torch.random.fork_rng(devices=[]):
        seq, _, _ = sequence()
        norm = dict(
            input_mean=np.zeros(sw.a.base.WIDTH),
            input_scale=np.ones(sw.a.base.WIDTH),
            range_pairs=sw.a.base.range_pairs(layout["names"]),
        )
        compact = sw.a.CompactPassage(norm, COUNTS, shared_time=True).eval()
        models = dict(compact=compact, sequence=seq)
        with torch.no_grad():
            for model in models.values():
                model.readout.weight.normal_(std=0.01)
        target = (torch.tensor([2, 3, 4, 5, 1]), torch.tensor([1, 2, 1, 3, -1]))
        clock = torch.ones(5, 288, dtype=torch.bool)
        stored = {k: sw.a.state_arrays(m) for k, m in models.items()}
        rng = torch.get_rng_state()
        values, support = sw.compare(models, x, features, indices, target, clock)
        expected = sw.w.forward(models, x, features)
        altered = copy.deepcopy(seq)
        with torch.no_grad():
            for table in (
                *altered.backbone.signal_nominal_embeddings.values(),
                *altered.backbone.mtf_nominal_embeddings.values(),
            ):
                table.weight[1:3] = table.weight[1:3].mean(0)
        reference = sw.w.forward(
            dict(compact=compact, sequence=altered),
            sw.pooled_compact(x, indices),
            features,
        )
        assert len(support) == 23
        for key, counts in support.items():
            assert np.array_equal(counts[1], counts[2]), key
            if "history" in key:
                assert np.array_equal(counts[2], [3] * 5)
        for arm in models:
            assert torch.equal(values["original"][arm], expected[arm])
            assert torch.equal(values["pooled"][arm], reference[arm])
            assert not torch.equal(values["pooled"][arm], values["original"][arm])
            sw.a.bookend(models[arm], stored[arm])
            assert all(p.grad is None for p in models[arm].parameters())
            _, report = sw.metrics(
                models[arm],
                values["original"][arm],
                target,
                clock,
                torch.ones(5, dtype=torch.long),
            )
            assert report["known_hit"] == report["hits"] == 4 and report["unique"] == 3
        assert torch.equal(torch.get_rng_state(), rng)
        for name in ("mtf_m5", "signal"):
            v = features["seq_m5" if name == "mtf_m5" else "seq_x"].clone()
            v[0, 0, 86 if name == "mtf_m5" else 13] = 1.5
            with pytest.raises(RuntimeError, match="CATEGORICAL_VALUE_INVALID"):
                seq.backbone._normalize_input_surface(v, surface=name)


def test_replay_separates_historical_ties_from_corrected_scores():
    clock = torch.arange(288)[None, :] <= torch.arange(1, 12)[:, None]
    code = torch.tensor([1] * 5 + [2] * 6)
    target = (torch.full_like(code, 2), code)
    last = torch.ones_like(code)
    head = sw.a.risk.SharedTimePassageReadout(
        2, torch.tensor([128043, 130279, 130304, 19622])
    )
    model = SimpleNamespace(readout=head)
    z = head(torch.zeros(11, 2)).detach()
    expected = sw.rank.compare(z, target, clock, last, np.full(11, 2023))["60"]
    current = sw.d.summarize(model, z, target, clock, last)
    history = sw.historical_scores(model, z, target, clock, last)
    for summary, key in [(history, "before"), (current, "after")]:
        assert summary["by_minute"]["60"]["common"]["auc"] == expected[key] / (
            2 * expected["pairs"]
        )
    assert history != current and current == sw.d.summarize(
        model, z, target, clock, last
    )
    assert current["nll"] == history["nll"] and current["gaps"] == history["gaps"]


def test_coverage_receipt_fails_on_missing_and_inconsistent_contact(monkeypatch):
    base = dict(nll=1, gaps=2, rows=8192)
    scores = {
        "scores": dict.fromkeys(sw.w.ARMS, base),
        "replayed_logits_sha256": dict.fromkeys(sw.w.ARMS, "original"),
        "panel_rows": 8192,
        "panel_rows_sha256": "panel",
        "checkpoint_sha256": "state",
    }
    fixed = dict(base, by_minute="corrected")
    ranked = {"cases": {"80_80": {"scores": fixed, "logits_sha256": "original"}}}
    monkeypatch.setattr(sw, "read", lambda k: {"original": scores, "ranked": ranked}[k])
    p = dict(
        parent_terminal=sw.PARENT,
        side_terminal=sw.SIDE,
        side_result="original",
        rank_result="ranked",
        panel_rows_sha256="panel",
        maximum_native_forwards=512,
        maximum_gradient_calls_per_arm=256,
    )
    out = dict(
        **scores,
        historical_scores=scores["scores"],
        restored_after_sha256="state",
        reference_replay=True,
        model_weights_unchanged=True,
        native_forwards=512,
        gradient_calls=256,
        optimizer_updates=0,
        dev_scored=False,
        economic_edge_proven=False,
        training_authorized=False,
        selection=False,
        test_data_used=False,
    )
    out["scores"] = dict(compact=base, sequence=fixed)
    reports = {}
    for year in (*map(str, sw.a.TRAIN), "all"):
        n = 8192 if year == "all" else 2048
        fields = dict(
            rows=n,
            unique=n // 2,
            actual_up=n // 4,
            actual_down=n // 4,
            known_hit=n,
            hits=n // 2,
        )
        support = {
            f"{arm}:{part}:{lane}": [
                [n, 0, 0, 0, 0],
                [n // 2, 0, 0, 0, 0],
                [n // 4, 0, 0, 0, 0],
            ]
            for arm in sw.w.ARMS
            for lane in sw.LANES
            for part in ("snapshot", "history")
            if (arm, part, lane) != ("compact", "snapshot", "M5")
        }
        reports[year] = dict(
            original=dict.fromkeys(sw.w.ARMS, fields),
            pooled=dict.fromkeys(sw.w.ARMS, fields),
            changed=dict.fromkeys(sw.w.ARMS, 0),
            support=support,
        )
    out["reports"] = reports
    assert sw.check_result(out, p)
    for change, tag in [
        (dict(replayed_logits_sha256={}), "LOGITS"),
        (dict(historical_scores=out["scores"]), "HISTORICAL"),
        (dict(scores=scores["scores"]), "CURRENT"),
        (dict(scores=dict(compact=dict(base, nll=2), sequence=fixed)), "NLL"),
    ]:
        with pytest.raises(ValueError, match="SWING_" + tag):
            sw.check_result(dict(out, **change), p)
    bad = copy.deepcopy(out)
    bad["reports"]["2023"]["support"]["sequence:history:D1"][2][1] = 1
    with pytest.raises(ValueError, match="SWING_SUPPORT"):
        sw.check_result(bad, p)
    del reports["2023"]["support"]["sequence:snapshot:M5"]
    with pytest.raises(ValueError, match="SWING_KEYS"):
        sw.check_result(out, p)
    with pytest.raises(ValueError, match="SWING_STATE"):
        sw.check_result(dict(out, optimizer_updates=1), p)
