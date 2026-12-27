"""The deep TS2Vec learns without answers, goes on after a stop, does not collapse, and helps the network that decides direction start."""

import numpy as np
import pytest
import torch

from gx1.audit import deep_ts2vec_report_v1 as report
from gx1.audit import long_history_networks_v1 as nets
from tests.test_native_m5_selective_direction_v1 import bars

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def small(monkeypatch):
    torch.set_num_threads(1)
    for name, v in dict(STEPS=(1, 3), FIRST=5800, BATCH=64, WARMUP=5, WIDTH=32, LAYERS=1, DEEP_BATCH=32).items():
        monkeypatch.setattr(nets, name, v)
    tiny = dict(hidden=16, width=24, depth=4, dropout=0.1)
    monkeypatch.setattr(nets, "DEEP", {k: {**v, "encoder": tiny, "layers": 1, "rate": 3e-3, "dropout": 0.1} for k, v in nets.DEEP.items()})


def test_encoder_learns_without_answers_and_goes_on_after_a_stop(tmp_path):
    market = nets.ChartBars(bars(9000), CPU, 6300, 64)
    args = market, np.arange(5800, 8000), 1, nets.DEEP["TS_DEEP"], 3
    whole, log = nets.teach_encoder(*args)
    assert log[-1]["loss"] < log[0]["loss"] and min(log[-1]["directions"]) > 1.5
    part = nets.teach_encoder(*args, until=0)
    assert isinstance(part, dict) and len(part["log"]) == 1
    torch.save(part, tmp_path / "UNFINISHED.pt")
    rest, again = nets.teach_encoder(*args, saved=torch.load(tmp_path / "UNFINISHED.pt", weights_only=True))
    assert [x["loss"] for x in log] == [x["loss"] for x in again] and all(torch.equal(whole[k], rest[k]) for k in whole)


@pytest.mark.parametrize("variant", list(nets.DEEP))
def test_deep_network_learns_a_visible_signal_and_moves_the_encoder(variant):
    market = nets.ChartBars(bars(9000), CPU, 6300, 64)
    side = np.where(market.now[0][:, 0].numpy() > 0, 1, -1)
    sides, valid = np.stack([side, side], 1), np.arange(8300, 8700)
    encoder = nets.teach_encoder(market, np.arange(5800, 8000), 1, nets.DEEP[variant], 1)[0] if variant == "TS_DEEP" else None
    weights, p, best, log = nets.fit_ten_years(market, sides, np.arange(5800, 8000), valid, 1, variant, 3, 3, encoder=encoder)
    assert min(nets.judged(p, sides[valid])[1]) > 0.85
    if encoder:
        assert not torch.equal(weights["encoder.first.weight"], encoder["first.weight"])


def test_verdict_needs_every_rival_beaten():
    win, draw = [-0.002, -0.003, -0.001], [-0.001, -0.002, 0.001]
    assert report.verdict(dict(CHART_64=win, TREES=win, TS_PLAIN=win)) == "PASSED"
    assert report.verdict(dict(CHART_64=win, TREES=draw, TS_PLAIN=win)) == "PRETRAINING_HELPS"
    assert report.verdict(dict(CHART_64=win, TREES=win, TS_PLAIN=draw)) == "NOT_BETTER"
