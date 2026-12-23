import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_move_prior_v1 as j


def test_exact_available_endpoints_survive_missing_predecessor_issue():
    t = np.array([1, 2, 4, 12, 13, 14, 15, 23, 24]) * j.BAR
    price = np.array([90.0, 95.0, 110.0, 97.0, 93.0, 98.0, 111.0, 109.0, 97.0])

    def previous(x):
        return j.sign_at(t, x, t - 11 * j.BAR, t)

    assert j.BAR * 12 == j.HOUR == 3_600_000_000_000
    assert previous(price).tolist() == [-1, -1, -1, 1, 2, -1, 1, 1, 1]
    price[4:] += 700
    assert previous(price)[3] == 1
    assert j.sign_at(t, price, t + j.BAR, t + j.HOUR)[-1] == -1


def test_prior_matches_frozen_logits_unknown_equal_and_counts():
    lag = np.array([1, 1, 1, 2, 2, 2, -1, 0, 1, 2])
    side = np.array([1, 1, 2, 1, 2, 2, 1, 1, 0, -1])
    model = j.fit(lag, side)
    assert model["counts"] == [1, 5, 3] and model["cells"] == [[2, 1], [1, 2]]
    assert abs(j.blocks.prob(model["prior"]) - 5 / 8) < 1e-7
    actual = j.predict(np.array([1, 2, -1, 0]), model)
    assert actual[2] == actual[3] == model["prior"]
    np.testing.assert_allclose(j.blocks.prob(actual[:2]), [2 / 3, 1 / 3])
    with pytest.raises(ValueError, match="MOVE_PRIOR_EMPTY"):
        j.fit(lag * 0, side)
    with pytest.raises(ValueError, match="MOVE_PRIOR_SIGN"):
        j.predict(np.array([-2]), model)


def test_paired_error_sign_and_recent_year_stops():
    y = np.tile([1, 2, 1, 2], 8)
    s = np.where(y == 1, 1.0, -1.0)
    d = dict(
        side=y, history=0.1 * s, recent=0.3 * s, recent_prior=np.full(len(y), 0.01)
    )
    week = np.arange(len(y)) // 4
    out = j.bounds(d, week, np.eye(8), dict(inference={}))
    assert all(v["upper95"] < 0 for pair in out.values() for v in pair.values())
    metrics = {
        k: j.pool.scored.score.binary(d[k], y == 1)
        for k in ("history", "recent", "recent_prior")
    }

    def page():
        return dict(
            all=dict(
                report=dict(direction=metrics),
                bounds=j.bounds(d, week, np.eye(8), dict(inference={})),
                support={k: dict(supported=True) for k in ("history", "recent")},
            )
        )

    pages = {yr: page() for yr in j.pool.WINDOWS}
    assert all(not z["stops"] for z in j.comparison(pages).values())
    pages["2024"]["all"]["bounds"]["sequence_vs_reference"]["brier"]["upper95"] = 0.0
    pages["2022"]["all"]["support"]["history"]["supported"] = False
    verdict = j.comparison(pages)
    assert verdict["reference_vs_prior"]["status"] == "UNRESOLVED"
    assert verdict["sequence_vs_reference"]["stops"] == ["2024_brier_bound"]


def test_size_separates_flat_start_large_round_trip_missing_path_and_band_edges():
    t = j.BAR * np.arange(1, 13)
    x = np.full((12, 4), 100.0, float)
    issue = np.array([0])
    a = np.array([2.0])

    def bands(y, side, state, clock=t):
        return j.size_bands(clock, y, issue, a, np.array([side]), np.array([state]))

    assert bands(x, 0, 0)["quiet_path"][0]
    x[1, 1] = 101.0
    x[2, 2] = 99.0
    x[-1, 3] = x[-1, 1] = 100.1
    b = bands(x, 1, 5)
    assert (
        b["bar"][0] == b["net"][0] == 0 and b["complete"][0] and not b["quiet_path"][0]
    )
    with pytest.raises(ValueError, match="SIZE_ORDER"):
        bands(x, 1, 0)
    x[1, 2] = 99.0
    x[-1, 3] = x[-1, 1] = 101.0
    assert bands(x, 1, 3)["net"][0] == 1
    x[-1, 3] = x[-1, 1] = 102.0
    assert bands(x, 1, 3)["net"][0] == 2
    b = bands(np.delete(x, 1, axis=0), 1, 4, np.delete(t, 1))
    assert b["net"][0] == 2 and not b["complete"][0] and not b["quiet_path"][0]
    assert bands(x[:-1], -1, 3, t[:-1])["net"][0] == -1
    with pytest.raises(ValueError, match="SIZE_ENDPOINTS"):
        bands(x, 2, 3)


def test_large_bias_needs_support_and_positive_lower_bound():
    item = dict(interval=dict(lo=0.0), up_bias=0.2, support=dict(supported=True))
    pages = {"2024": dict(bands=dict(large=item))}
    assert j.size_decision(pages)["status"] == "NOT_ESTABLISHED"
    item["interval"]["lo"] = 0.01
    assert j.size_decision(pages)["status"] == "UP_EXCESS_ON_LARGE_MOVES"
    item["support"]["supported"] = False
    assert j.size_decision(pages)["status"] == "UNRESOLVED"


def test_size_coverage_requires_the_undirected_key_even_when_empty():
    x = np.zeros((4, 5, 3))
    x[:, 2, 1] = [0, 2, 4, 4]
    x[:, 2, 0] = [0, 0, 1, -1]

    def actual():
        groups = dict(
            j.blocks.regimes.groups(x, {"adx14": [1, 3], "atr_bps_14": [1, 3]})
        )["regime"]
        return {"regime_" + k: {"n": int(m.sum())} for k, m in groups.items()}

    empty = actual()
    assert empty["regime_undirected"]["n"] == 0 and j.size_coverage(empty, 4)
    empty.pop("regime_undirected")
    assert not j.size_coverage(empty, 4)
    x[-1, 2, 0] = 0
    real = actual()
    assert real["regime_undirected"]["n"] == 1 and j.size_coverage(real, 4)
    assert not j.size_coverage(real, 3)


def test_size_rank_ties_equal_unknown_and_paired_interval():
    # In each week the large pair wins once, ties twice and loses once.
    x = np.tile([1.0, 2.0, 1.0, 2.0, 100.0], 64)
    net = np.tile([2, 2, 0, 1, -1], 64)
    slots = np.arange(len(x)) // 20
    take = np.ones(len(x), bool)
    panel = j.rank_panel((x, (net == 2).astype(float)), net, take, slots, np.eye(16))
    assert panel["n"] == 256 and panel["large"] == 128
    assert panel["supported"] and panel["auc"] == 0.5 and panel["reference"] == 1
    assert [a["lo"] for a in panel["bounds"]] == [0, -0.5]
    assert j.rank_panel((x, x), net, take, slots % 7, np.eye(7))["bounds"] is None
    assert j.rank_panel((x, x), net, net == 2, slots)["auc"] is None


def test_size_rank_needs_both_directions_and_within_month_gain():
    def good():
        return dict(
            auc=0.56,
            reference=0.55,
            within=dict(auc=0.53, reference=0.52),
            supported=True,
            bounds=[dict(lo=0.02), dict(lo=0.001)],
        )

    pages = {
        year: dict(primary={key: good() for key in ("all", "up", "down")})
        for year in ("2022", "2023", "2024")
    }
    assert j.rank_decision(pages)["status"] == "RANK_ONLY"
    pages["2024"]["primary"]["down"]["bounds"][1]["lo"] = 0
    pages["2022"]["primary"]["up"]["within"]["auc"] = 0.51
    assert j.rank_decision(pages)["stops"] == ["2022_up", "2024_down"]
    pages["2023"]["primary"]["all"]["bounds"] = [None, None]
    assert j.rank_decision(pages)["status"] == "UNRESOLVED"


def test_move_readout_fit_masks_unknown_includes_equal_and_never_uses_later():
    from gx1.audit import native_m5_post_hit_move_readout_v1 as m

    rng = np.random.default_rng(412)
    x = rng.normal(size=(700, 129))
    net = np.where(x[:, 0] + x[:, 1] + rng.normal(size=len(x)) > 0, 2, 0)
    net[:7] = -1
    ck, trace = m.fit(x[:600], net[:600])
    assert all(
        row["rows"] == 593 and row["max_gradient"] < 1e-9 for row in trace.values()
    )
    before = m.predict(x, ck)
    assert before.shape == (700, 2) and (ck["control"] > 0).all()
    np.testing.assert_allclose(ck["mu"], x[7:600].mean(0))
    np.testing.assert_allclose(ck["sd"], x[7:600].std(0))
    x[:7] = np.nan
    x[600:] += 100
    net[600:] = 2
    check, _ = m.fit(x[:600], net[:600])
    assert m.r.w.digest(ck) == m.r.w.digest(check)
    np.testing.assert_array_equal(m.predict(x, ck)[7:600], before[7:600])
    with pytest.raises(ValueError, match="MREAD_FIT"):
        m.fit(x, np.full(len(x), 2))


def test_move_readout_stops_on_loss_bound_and_reversed_signal():
    from gx1.audit import native_m5_post_hit_move_readout_v1 as m

    def panel():
        return dict(
            auc=0.6,
            reference=0.52,
            supported=True,
            within=dict(auc=0.56, reference=0.53),
            bounds=[dict(lo=0.02), dict(lo=0.01)],
        )

    pages = {
        year: dict(
            primary={k: panel() for k in ("all", "up", "down")},
            losses={
                k: dict(delta=-0.001, ci=[-0.002, -0.0001])
                for k in ("brier", "log_loss")
            },
        )
        for year in ("2022", "2023", "2024")
    }
    assert m.decision(pages)["status"] == "SIZE_ONLY"
    pages["2024"]["losses"]["brier"]["ci"][1] = 0.0
    pages["2023"]["primary"]["down"]["within"]["auc"] = 0.49
    assert m.decision(pages)["stops"] == ["2023_down", "2024_brier"]


def test_move_readout_checkpoint_roundtrip_uses_valid_names(tmp_path):
    from gx1.audit import native_m5_post_hit_move_readout_v1 as m

    p = dict(output_root=str(tmp_path), output_names=[m.r.MOVE_CK])
    rng = np.random.default_rng(440)
    x = rng.normal(size=(300, 129))
    net = rng.integers(-1, 3, len(x))
    ck, _ = m.fit(x, net)
    with pytest.raises(ValueError, match="NPZ_ARRAY_NAME"):
        m.a.save(p, m.r.MOVE_CK, {"2022_mu": ck["mu"]})
    arrays = {
        m.checkpoint_prefix(str(y)) + k: v for y in m.grad.YEARS for k, v in ck.items()
    }
    item = m.a.save(p, m.r.MOVE_CK, arrays)
    back = m.a.load_named(item["arrays"], {}, tuple(arrays))
    assert len(back) == 15 and m.r.w.digest(back) == m.r.w.digest(arrays)
    for year in m.grad.YEARS:
        tag = m.checkpoint_prefix(str(year))
        read = {k.removeprefix(tag): v for k, v in back.items() if k.startswith(tag)}
        np.testing.assert_array_equal(m.predict(x, ck), m.predict(x, read))
