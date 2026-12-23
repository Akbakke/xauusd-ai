import numpy as np
import pytest
from gx1.audit import native_m5_post_hit_dev_rank_v1 as j


def test_no_history_carries_across_months():
    n = 120
    t = np.datetime64("2026-02-01T00:00:00", "ns").view(np.int64)
    gap = np.arange(n, dtype=float)
    d = dict(
        issue=t + (np.arange(n) - 60) * (j.train.past.HOUR // 12),
        recent=gap,
        issued=np.ones(n, bool),
        recent_prior=gap * 0,
        side=np.tile([1, 2], 60),
    )
    months = {}
    out = j.train.monthly(d, "2026", months)
    assert len(months) == 6 and months["2026-06"]["n"] == 0
    assert np.isnan(out["rank"][60:72]).all() and out["rank"][72] == 1
    assert months["2026-02"]["n"] == 48


def test_quarter_not_counted_as_independent_or_masked_by_year():
    def group(lo):
        return dict(
            groups=dict(
                all=dict(
                    supported=True,
                    intervals={m: dict(lo=lo) for m in ("association", "separation")},
                )
            )
        )

    pages = {k: group(0.1) for k in j.PRIMARY}
    phases = {
        str(k): dict(supported=True, association=0.1, separation=0.01)
        for k in range(12)
    }
    with pytest.raises(ValueError, match="DEV_RANK_PERIODS"):
        j.verdict(pages, phases)
    pages["June_2026"] = group(-1.0)
    assert j.verdict(pages, phases)["status"] == "SUPPORTED_DIAGNOSTIC_ONLY"
    pages["Q2_2026"] = group(-0.001)
    assert j.verdict(pages, phases)["stops"] == [
        "Q2_2026_association",
        "Q2_2026_separation",
    ]
    phases["9"]["supported"] = False
    assert j.verdict(pages, phases)["missing"] == ["phase_9"]
