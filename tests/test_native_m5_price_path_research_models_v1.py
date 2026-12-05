"""Synthetic mechanics only; no genuine fitting, NN capacity or utility claim."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gx1.models import native_m5_price_path_research_v1 as m

NORM = "a" * 64
TARGET = "b" * 64


def packet(n=4):
    c = m.contract(); result = {}
    for surface in c["surfaces"]:
        a = np.zeros((n, surface["window_rows"], len(surface["field_names"])), np.float32)
        for j, name in enumerate(surface["field_names"]):
            if name not in surface["categorical_domains"]:
                a[..., j] = np.arange(surface["window_rows"], dtype=np.float32)[None, :] + np.arange(n, dtype=np.float32)[:, None]
        result[surface["key"]] = a
    result["snap_x"] = result["seq_x"][:, -1].copy()
    result["ctx_cont"] = result["snap_x"][:, c["ctx_cont_signal_alias_indices"]].copy()
    result["ctx_cat"] = (np.arange(n) % 4).astype(np.int64)[:, None]
    return result


def synthetic_view(n):
    # Deliberately a synthetic normalized-layout fixture, never genuine evidence.
    v = m.take(packet(n)); v["normalization_sha256"] = NORM
    return v


def reader(view):
    def read(ids):
        return {k: v[ids].copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in view.items()}
    return read


def targets(n=4):
    t = np.arange(n, dtype=np.int64)
    issue = 1609459200000000000 + t * 300_000_000_000
    y = np.column_stack(((t % 3 - 1).astype(np.float64), (1 + t % 5).astype(np.float64)))
    events = np.column_stack((t % 2 == 0, t % 3 == 0))
    return {"regression": y, "regression_mask": np.ones_like(y, np.bool_),
        "regression_available_ns": np.broadcast_to(issue[:, None] + 300_000_000_000, y.shape).copy(),
        "event": events, "event_mask": np.ones_like(events),
        "event_available_ns": np.broadcast_to(issue[:, None] + 300_000_000_000, events.shape).copy(),
        "issue_ns": issue, "regression_names": ("endpoint", "preMAE"),
        "event_names": ("large_up", "large_down"), "target_contract_sha256": TARGET}


def fit_args(t):
    return {"cutoff_ns": int(t["issue_ns"][-1] + 600_000_000_000), "profile_binding": m.contract()["profile_binding"],
            "normalization_sha256": NORM, "device": "cpu"}


def test_four_landmarks_keep_every_surface_and_declare_history_loss():
    c = m.contract()
    assert c["sequence_shape"] == [4, 1565] and c["flat_width"] == 6264
    assert len(c["surfaces"]) == 6 and len(c["ctx_cont_signal_alias_indices"]) == 75
    assert c["landmark_provenance"]["formula"] == "1+(kernel-1)*sum(dilations)"
    assert c["surfaces"][0]["landmark_indices"] == [23, 47, 71, 95]
    assert c["surfaces"][-1]["landmark_indices"] == [62, 125, 188, 251]
    assert c["full_native_equal_information_claim"] is False
    assert sum(len(s["field_names"]) for s in c["surfaces"]) == 261 + 5 * 256


def test_flat_column_lineage_matches_every_actual_adapter_column():
    c = m.contract(); p = packet()
    # Distinguish every continuous field, surface and source row independently.
    for surface_index, surface in enumerate(c["surfaces"]):
        a = p[surface["key"]]
        for j, name in enumerate(surface["field_names"]):
            rows = np.arange(surface["window_rows"])[None, :]
            if name in surface["categorical_domains"]:
                domain = np.asarray(surface["categorical_domains"][name])
                a[..., j] = domain[(rows + np.arange(len(a))[:, None]) % len(domain)]
            else:
                a[..., j] = (surface_index + 1) * 10000 + j * 300 + rows + np.arange(len(a))[:, None]
    p["snap_x"] = p["seq_x"][:, -1].copy()
    p["ctx_cont"] = p["snap_x"][:, c["ctx_cont_signal_alias_indices"]].copy()
    actual = m.take(p)["flat_f32"]
    lineage = m.flat_column_lineage(c["profile_binding"])
    assert lineage["view_contract_sha256"] == c["contract_sha256"]
    assert lineage["flat_width"] == actual.shape[1]
    assert [v["index"] for v in lineage["columns"]] == list(range(actual.shape[1]))
    assert lineage["contract_sha256"] == m._sha({k: v for k, v in lineage.items() if k != "contract_sha256"})
    for column in lineage["columns"]:
        if column["surface"] == "ctx_cat":
            source = p["ctx_cat"][:, column["field_index"]]
            assert column["landmark_position"] is column["source_row"] is column["timeframe"] is None
        else:
            source = p[column["surface"]][:, column["source_row"], column["field_index"]]
            surface = next(s for s in c["surfaces"] if s["key"] == column["surface"])
            assert column["source_row"] == surface["landmark_indices"][column["landmark_position"]]
            assert column["encoded_name"] in surface["encoded_names"]
        expected = source if column["category_value"] is None else source == column["category_value"]
        np.testing.assert_array_equal(actual[:, column["index"]], expected.astype(np.float32))


def test_flat_column_lineage_preserves_alias_onehot_static_and_own_D1_owners():
    from gx1.features import entry_specialist_feature_groups_v1 as owners
    c = m.contract(); profile = owners.compile_technical_only_entry_execution_profile()
    columns = m.flat_column_lineage()["columns"]
    assert {v["specialist"] for v in columns} == set(profile["local_specialists"])
    aliases = [v for v in columns if v["ctx_cont_alias_index"] is not None]
    assert len(aliases) == len(c["ctx_cont_names"]) * c["sequence_shape"][0]
    for column in aliases:
        assert column["surface"] == "seq_x"
        name = c["ctx_cont_names"][column["ctx_cont_alias_index"]]
        assert column["field_name"] == "ctx_cont." + name
        assert column["specialist"] == owners.classify_entry_specialist_feature("ctx_cont." + name)
    assert {v["surface"] for v in columns} == {s["key"] for s in c["surfaces"]} | {"ctx_cat"}
    native_d1 = [v for v in columns if v["native_xau_d1"]]
    assert len(native_d1) == len(profile["native_xau_d1_context_fields"]) * c["sequence_shape"][0]
    assert {v["field_name"].removeprefix("ctx_cont.") for v in native_d1} == set(profile["native_xau_d1_context_fields"])
    for surface in c["surfaces"]:
        for name, domain in surface["categorical_domains"].items():
            selected = [v for v in columns if v["surface"] == surface["key"] and v["field_name"] == name]
            assert [v["category_value"] for v in selected] == domain * c["sequence_shape"][0]
    static = [v for v in columns if v["surface"] == "ctx_cat"]
    assert [v["category_value"] for v in static] == c["static_categorical_domains"]["session_id"]
    assert {v["specialist"] for v in static} == {owners.classify_entry_specialist_feature("ctx_cat.session_id")}
    # The sequence contract is flattened landmark first, then all surfaces.
    expected = [(landmark, s["key"]) for landmark in range(c["sequence_shape"][0]) for s in c["surfaces"]]
    actual = []
    for column in columns[:-len(static)]:
        identity = (column["landmark_position"], column["surface"])
        if not actual or actual[-1] != identity:
            actual.append(identity)
    assert actual == expected


def test_flat_column_lineage_rejects_wrong_profile():
    binding = m.contract()["profile_binding"]
    with pytest.raises(ValueError, match="EXACT_TECHNICAL_PROFILE"):
        m.flat_column_lineage({**binding, "contract_sha256": "0" * 64})


@pytest.mark.parametrize("fault", ["duplicate", "missing", "out_of_range"])
def test_flat_column_lineage_rejects_ambiguous_or_missing_field_owner(monkeypatch, fault):
    profile = m.compile_technical_only_entry_execution_profile()
    routes = profile["local_signal_indices_by_specialist"]
    first, second = tuple(routes)[:2]
    if fault == "duplicate": routes[second] += (routes[first][0],)
    elif fault == "missing": routes[first] = routes[first][1:]
    else: routes[first] += (len(profile["physical_field_names"]["signal"]),)
    monkeypatch.setattr(m, "compile_technical_only_entry_execution_profile", lambda: profile)
    with pytest.raises(ValueError, match="LINEAGE_.*FIELD_OWNER"):
        m.flat_column_lineage()


def test_recipe_encoder_values_match_existing_bound_source_without_old_launch():
    root = Path(__file__).resolve().parents[1]
    binding = m.SOURCE_RECIPES["encoder"]; path = root / binding["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == binding["sha256"]
    old = json.loads(path.read_text()); r = m.recipe()
    assert r["tcn"] == old["tcn"] and r["patch_encoder"] == old["transformer"]
    assert (r["batch_rows"], r["passes"], r["seed"]) == (96, 2, 20260911)
    assert r["HPO"] is r["score_driven_selection"] is False


def test_adapter_has_true_categories_and_visible_exact_information_loss():
    p = packet(); c = m.contract(); a = m.take(p)
    assert a["normalization_sha256"] is None and a["sequence_f32"].dtype == np.float32
    assert np.array_equal(a["flat_f32"][:, :-4], a["sequence_f32"].reshape(4, -1))
    assert np.array_equal(a["static_onehot_f32"], np.eye(4, dtype=np.float32))
    # A discarded source time really is discarded; it is not claimed preserved.
    q = copy.deepcopy(p); q["seq_m15"][:, 0, 0] += 10
    assert np.array_equal(m.take(q)["flat_f32"], a["flat_f32"])
    q = copy.deepcopy(p); j = c["surfaces"][2]["field_names"].index(next(n for n in c["surfaces"][2]["field_names"] if n not in c["surfaces"][2]["categorical_domains"]))
    q["seq_m15"][:, 15, j] += 10
    assert not np.array_equal(m.take(q)["flat_f32"], a["flat_f32"])


@pytest.mark.parametrize("fault", ["alias", "last", "category", "missing", "nonfinite", "window"])
def test_adapter_rejects_observed_shape_alias_category_failures(fault):
    p = packet()
    if fault == "alias": p["ctx_cont"][0, 0] += 1
    elif fault == "last": p["seq_x"][0, -1, 0] += 1
    elif fault == "category": p["ctx_cat"][0, 0] = 4
    elif fault == "missing": del p["seq_h4"]
    elif fault == "nonfinite": p["seq_d1"][0, 0, 0] = np.nan
    else: p["seq_h1"] = p["seq_h1"][:, :-1]
    with pytest.raises(ValueError, match="PRICE_PATH"): m.take(p)


def test_raw_unscaled_view_cannot_train_or_predict():
    t = targets(); rows = np.arange(4, dtype=np.int64)
    with pytest.raises(ValueError, match="FIT_READY_VIEW_IDENTITY"):
        m.fit_model("linear_logistic", reader(m.take(packet())), t, rows, ending_updates=1, **fit_args(t))


def test_stats_use_only_explicit_earlier_mature_train_population():
    t = targets(8); rows = np.arange(4, dtype=np.int64); cutoff = int(t["issue_ns"][5])
    a = m.fit_stats(t, rows, cutoff_ns=cutoff)
    changed = copy.deepcopy(t); changed["regression"][4:] = 1e9; changed["event"][4:] = ~changed["event"][4:]
    assert m.fit_stats(changed, rows, cutoff_ns=cutoff) == a
    changed = copy.deepcopy(t); changed["regression_available_ns"][0, 0] = cutoff
    with pytest.raises(ValueError, match="STRICT_TRAIN_MATURITY"): m.fit_stats(changed, rows, cutoff_ns=cutoff)


@pytest.mark.parametrize("fault", ["zero_rms", "no_observation", "one_event_class", "duplicate_names"])
def test_undefined_train_tasks_stop_instead_of_filling_defaults(fault):
    t = targets(); rows = np.arange(4, dtype=np.int64)
    if fault == "zero_rms": t["regression"][:, 0] = 0
    elif fault == "no_observation": t["regression_mask"][:, 0] = False
    elif fault == "one_event_class": t["event"][:, 0] = False
    else: t["event_names"] = ("same", "same")
    with pytest.raises(ValueError, match="PRICE_PATH"): m.fit_stats(t, rows, cutoff_ns=fit_args(t)["cutoff_ns"])


def test_unknown_nan_target_has_exact_zero_direct_gradient():
    t = targets(); rows = np.arange(4, dtype=np.int64)
    t["regression_mask"][0, 0] = False; t["regression"][0, 0] = np.nan
    stats = m.fit_stats(t, rows, cutoff_ns=fit_args(t)["cutoff_ns"])
    output = {"regression_units": torch.zeros((4, 2), requires_grad=True), "event_logits": torch.zeros((4, 2), requires_grad=True)}
    loss, support = m.masked_loss(output, t, rows, stats); loss.backward()
    assert torch.isfinite(loss) and output["regression_units"].grad[0, 0].item() == 0
    assert support["regression.endpoint"] == 3


@pytest.mark.parametrize("kind", ["linear_logistic", "tcn", "patch"])
def test_own_initial_mean_prior_fixed_curve_and_exact_budget(kind):
    t = targets(); rows = np.arange(4, dtype=np.int64); v = synthetic_view(4)
    result = m.fit_model(kind, reader(v), t, rows, ending_updates=1, **fit_args(t))
    assert result["optimizer_updates"] == 1 and result["complete_two_passes"] is False
    assert [c["updates"] for c in result["curves"]] == [0, 1]
    for name, s in result["curves"][0]["metrics"]["regression"].items():
        assert abs(s["MSE"] - s["own_FIT_mean_MSE"]) < 1e-6
    for s in result["curves"][0]["metrics"]["event"].values():
        assert abs(s["Brier_mean"] - s["TRAIN_prior_Brier_mean"]) < 1e-6
    with pytest.raises(ValueError, match="FINITE_EXACT_UPDATE_BUDGET"):
        m.fit_model(kind, reader(v), t, rows, ending_updates=3, **fit_args(t))


def test_new_model_object_restores_adamw_rng_cursor_and_actual_tail():
    # Synthetic same-process mechanics; genuine separate-process proof is still required.
    t = targets(97); rows = np.arange(97, dtype=np.int64); read = reader(synthetic_view(97))
    continuous = m.fit_model("tcn", read, t, rows, ending_updates=3, **fit_args(t))
    prefix = m.fit_model("tcn", read, t, rows, ending_updates=2, **fit_args(t))
    restored = m.fit_model("tcn", read, t, rows, ending_updates=3, resume=prefix["checkpoint"], **fit_args(t))
    assert restored["optimizer_updates"] == 1 and prefix["checkpoint"]["cursor"] == 2
    assert restored["checkpoint_proof"] == continuous["checkpoint_proof"]


def test_task_gradient_probe_has_zero_updates_and_restores_rng_mode_and_weights():
    t = targets(); rows = np.arange(4, dtype=np.int64); read = reader(synthetic_view(4))
    result = m.fit_model("tcn", read, t, rows, ending_updates=1, **fit_args(t))
    model = result["model"]; before = m.state_proof(model.state_dict()); rng = m.state_proof(m._rng()); mode = model.training
    report = m.task_gradients(model, read, t, rows, training=False)
    assert report["optimizer_updates"] == 0 and len(report["tasks"]) == 4 and len(report["pairs"]) == 6
    assert m.state_proof(model.state_dict()) == before and m.state_proof(m._rng()) == rng and model.training is mode
    assert all(p.grad is None for p in model.parameters())


def test_gbdt_rejects_future_fit_before_library_or_model_creation(monkeypatch):
    t = targets(); rows = np.arange(4, dtype=np.int64)
    monkeypatch.setattr(m.lightgbm_owner, "_import_lightgbm", lambda: pytest.fail("library must not be reached"))
    with pytest.raises(ValueError, match="STRICT_TRAIN_MATURITY"):
        m.fit_lightgbm(synthetic_view(4)["flat_f32"], t, rows, cutoff_ns=int(t["issue_ns"][-1] + 300_000_000_000),
                       view_contract=m.contract(), normalization_sha256=NORM)


def test_factory_observer_sees_fresh_zero_weights_and_stops_before_updates(monkeypatch):
    t = targets(); rows = np.arange(4, dtype=np.int64); calls = []
    def observed(model, stats):
        assert all(p.grad is None for p in model.parameters())
        assert torch.count_nonzero(model.output.weight).item() == 0
        calls.append({"cursor": 0, "stats": stats["stats_sha256"]})
        raise RuntimeError("EXPLICIT_FACTORY_STOP")
    monkeypatch.setattr(m, "_optimizer", lambda model: pytest.fail("optimizer reached before observer passed"))
    with pytest.raises(RuntimeError, match="EXPLICIT_FACTORY_STOP"):
        m.fit_model("tcn", reader(synthetic_view(4)), t, rows, ending_updates=1,
                    factory_observer=observed, **fit_args(t))
    assert len(calls) == 1 and calls[0]["cursor"] == 0


def test_factory_observer_cannot_change_weights_or_rng():
    t = targets(); rows = np.arange(4, dtype=np.int64)
    def mutate(model, stats):
        with torch.no_grad(): model.output.bias.add_(1)
    with pytest.raises(ValueError, match="FACTORY_OBSERVER_NONMUTATION"):
        m.fit_model("tcn", reader(synthetic_view(4)), t, rows, ending_updates=1,
                    factory_observer=mutate, **fit_args(t))



def test_noop_factory_observer_preserves_original_math_and_checkpoint():
    t = targets(); rows = np.arange(4, dtype=np.int64); read = reader(synthetic_view(4))
    original = m.fit_model("linear_logistic", read, t, rows, ending_updates=1, **fit_args(t))
    observed = m.fit_model("linear_logistic", read, t, rows, ending_updates=1,
                           factory_observer=lambda model, stats: None, **fit_args(t))
    assert observed["checkpoint_proof"] == original["checkpoint_proof"]
    assert observed["curves"] == original["curves"]


def test_factory_observer_cannot_mutate_stats_or_view():
    t = targets(); rows = np.arange(4, dtype=np.int64)
    def mutate(model, stats):
        model.view_contract["research_only"] = False
    with pytest.raises(ValueError, match="FACTORY_OBSERVER_NONMUTATION"):
        m.fit_model("linear_logistic", reader(synthetic_view(4)), t, rows, ending_updates=1,
                    factory_observer=mutate, **fit_args(t))
