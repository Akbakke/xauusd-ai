import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_spread_axis_v1 as j


@pytest.mark.parametrize(
    "middle,expected", [(1, "HIDDEN_ON_NEW_AXIS"), (3, "ROTATION_ON_OLD_STATES")]
)
def test_path_and_replay(middle, expected):
    x = np.arange(-12, 12, dtype=float)
    gaps = np.column_stack([x - 2, middle * x * 2 + 3, 6 * x - 1])
    squared = np.array([1.0, 4.0])
    slots = np.arange(len(x)) // 4
    wt = np.vstack([np.ones(6), j.blocks.draws(6, np.random.default_rng(3), 100)])
    base = j.prev.split(gaps[:, [0, 2]], squared, slots, wt)
    new = j.separate(gaps, squared, slots, wt)
    page = j.report(new, j.prev.report(base))
    assert j.verdict(dict.fromkeys(j.prev.pool.WINDOWS, page)) == expected
    assert page["rotation"]["point"] == pytest.approx(2.5 * (middle**2 - 1) * x.var())
    assert page["hidden"]["point"] == pytest.approx(2.5 * (9 - middle**2) * x.var())
    with pytest.raises(ValueError, match="AXIS_PARENT_REPLAY"):
        j.report(new, dict(j.prev.report(base), n=0))


def test_projection_and_corruption():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(300, 128)).astype(np.float32)
    a, b = rng.normal(size=(2, 128)) / 24
    g = x @ a + 0.009
    prob = np.exp(np.column_stack([g * 0, g, g * 0]))
    prob /= prob.sum(1, keepdims=True)
    z, _ = j.projections(x, prob, g, a, b, 0.009)
    np.testing.assert_allclose(z, np.sum(x * b, axis=1), rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="AXIS_REPLAY"):
        j.projections(x[::-1], prob, g, a, b, 0.009)
    with pytest.raises(ValueError, match="AXIS_REPLAY"):
        j.projections(x, prob[:, [0, 2, 1]], g, a, b, 0.009)
