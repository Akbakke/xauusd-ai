import numpy as np
import pytest

from gx1.audit import native_m5_five_tf_genuine_features_v1 as features


def project(values, tails, window, columns, *, with_contrasts):
    snapshots = np.empty((len(tails), len(columns)), dtype=np.float32)
    history = np.empty_like(snapshots)
    contrasts = {arm: np.empty_like(history) for arm in features.HISTORY_CONTRAST_ARMS} if with_contrasts else None
    features._fill_lane(snapshots, history, values, tails, window=window, columns=columns,
                        current_slots=range(len(columns)), contrasts=contrasts)
    return snapshots, history, contrasts


@pytest.mark.parametrize("window", (4, 16, 64, 96, 252))
def test_matched_contrasts_use_all_and_only_the_same_earlier_rows(monkeypatch, window):
    monkeypatch.setattr(features, "ROW_CHUNK", 3)
    monkeypatch.setattr(features, "COLUMN_CHUNK", 2)
    idx = np.arange(400)
    data = np.column_stack(((idx % 11) ** 2, idx % 3, 7 - idx)).astype(np.float32)
    columns = ((0, None, "real"), (1, 0, "state0"), (1, 1, "state1"),
               (1, 2, "state2"), (2, None, "other"))
    encoded = np.column_stack((data[:, 0], data[:, 1] == 0, data[:, 1] == 1,
                               data[:, 1] == 2, data[:, 2])).astype(np.float64)
    tails = window - 1 + np.array((3, 4, 4, 9, 10, 14, 30))
    snapshot, history, contrast = project(data, tails, window, columns, with_contrasts=True)
    unchanged_snapshot, unchanged_history, _ = project(data, tails, window, columns, with_contrasts=False)
    np.testing.assert_array_equal(snapshot, encoded[tails].astype(np.float32))
    np.testing.assert_array_equal(snapshot.view("u4"), unchanged_snapshot.view("u4"))
    np.testing.assert_array_equal(history.view("u4"), unchanged_history.view("u4"))

    direct = encoded[tails[:, None] + np.arange(-(window - 1), 0)]
    half = (window - 1) // 2
    np.testing.assert_array_equal(history, direct.mean(axis=1).astype(np.float32))
    np.testing.assert_array_equal(contrast["ordered"],
                                  (direct[:, half:].mean(axis=1) - direct[:, :half].mean(axis=1)).astype(np.float32))
    np.testing.assert_array_equal(contrast["interleaved"],
                                  (direct[:, ::2].mean(axis=1) - direct[:, 1::2].mean(axis=1)).astype(np.float32))


def test_ramp_and_latest_bar_change_distinguish_a_coherent_history_order():
    ramp = np.arange(40, dtype=np.float32)[:, None]
    tails = np.array([15, 16])
    col = ((0, None, "ramp"),)
    snapshot, _, contrast = project(ramp, tails, 16, col, with_contrasts=True)
    _, _, reversed_contrast = project(ramp[::-1], tails, 16, col, with_contrasts=True)
    np.testing.assert_array_equal(contrast["interleaved"], [[0.0], [0.0]])
    np.testing.assert_array_equal(contrast["ordered"], [[7.5], [7.5]])
    np.testing.assert_array_equal(reversed_contrast["ordered"], [[-7.5], [-7.5]])

    changed = ramp.copy()
    changed[16:] = -14
    changed_snapshot, _, changed_contrast = project(changed, tails, 16, col, with_contrasts=True)
    assert snapshot[1, 0] != changed_snapshot[1, 0]
    for arm in features.HISTORY_CONTRAST_ARMS:
        np.testing.assert_array_equal(contrast[arm], changed_contrast[arm])


def test_unobserved_earlier_bar_fails_closed_with_contrasts():
    data = np.arange(20, dtype=np.float32)[:, None]
    data[4, 0] = np.nan
    with pytest.raises(ValueError, match="UNOBSERVED_REQUIRED_HISTORY"):
        project(data, np.array([15]), 16, ((0, None, "feature"),), with_contrasts=True)
