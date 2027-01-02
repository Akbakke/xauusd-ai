"""The one trial on prices from 2027: what is kept and put right comes from before it, whole weeks count from March on, and the answers are read as the plan is written. Invented starts only."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import expit

from gx1.data import NEW_VAULT, SEALED_FROM, checked, vault
from gx1.labels import clean_expansion as label
from gx1.models import steady_expansion as steady
from gx1.studies import expansion_score_v1 as score, phase_1d_2027_v1 as phase, phase_1d_v1 as first_run
from tests import test_phase_1d_v2 as before

NAMES, SIZED = phase.NAMES, phase.SIZED
ALL = ["1", "2a", "2b", "3", "4", "5", "6", "7", "8a", "8b"]
FIRST = SEALED_FROM


def utc(t):
    return pd.Timestamp(t, tz="UTC")


@pytest.fixture(scope="module")
def world():
    """The old years, and 78 weeks that come after them as 2027 does, drawn from the same market."""
    with pytest.MonkeyPatch.context() as patch:  # thirteen hours a day, since there are only 78 weeks
        patch.setattr(before, "CLOCK", {f"{h:02}:{m}": v for h, m, v in [(0, "00", -2.5), (1, "00", -3.0), (2, "00", -3.0), (3, "00", -2.5), (4, "00", -2.0), (5, "00", -3.0), (8, "00", -2.2), (8, "30", -1.5), (8, "35", -1.8), (10, "00", -1.2), (11, "00", -2.0), (12, "00", -2.5), (13, "00", -2.0), (14, "00", -2.8)]})
        w = before.invented(4)
    on = (w.rows.time >= utc("2024-12-30")).to_numpy()
    w.new = np.flatnonzero(on)
    return w


@pytest.fixture(scope="module", autouse=True)
def few_draws():
    with pytest.MonkeyPatch.context() as patch:
        for f in (score.judged, score.sized, score.reliability, score.inside_large, score.against_coin, score.in_price):
            assert f.__defaults__[:2] == (2000, 29)
            patch.setattr(f, "__defaults__", (300, *f.__defaults__[1:]))
        yield


def told(w, plain=1.0, rule=0.25):
    raw = {k: w.clock + part * w.mood for k, part in dict(TABLE=0, RULE=rule, CLOCK=0, TREES=0.3 * plain, NET=0.3 * plain, PLAIN=plain).items()}
    return raw, {k: np.c_[v, v + 0.25, v + 0.45] for k, v in ((k, 0.3 * raw[k] + 0.6) for k in SIZED)}


def put_right(w, raw, clean=None):
    """The best line on the years before, by another way than the module."""
    past, clean = w.rows.year.between(2021, 2024).to_numpy(), w.rows.clean.to_numpy(float) if clean is None else clean
    out = {}
    for k, v in raw.items():
        a, b = minimize(lambda p, v=v: np.mean(np.logaddexp(0, p[0] + p[1] * v[past]) - clean[past] * (p[0] + p[1] * v[past])), [0.0, 1.0]).x
        out[k] = expit(a + b * v)
    return out


def judged(out, w, raw, sizes, chance=None, rows=None):
    n = w.new
    rows = (w.rows if rows is None else rows).iloc[n].reset_index(drop=True)
    chance = put_right(w, raw) if chance is None else chance
    limits = {k: {"10": [float(np.quantile(v, 0.9)), 1.0], "20": [float(np.quantile(v, 0.8)), 1.0]} for k, v in raw.items()}
    asked = (rows.week >= "2025-01-06").to_numpy()
    got, tables = phase.judge(rows, asked, {k: v[n] for k, v in raw.items()}, {k: v[n] for k, v in chance.items()}, {k: v[n] for k, v in sizes.items()}, limits, 0.6 * w.truth[n], w.releases, steady.kinds(rows, w.x.iloc[n].reset_index(drop=True)))
    assert not list(out.iterdir())  # it writes nothing itself
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    return got


@pytest.fixture(scope="module")
def whole(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("judged")
    return judged(out, world, *told(world)), out


def test_every_question_is_a_yes_when_it_is_planted(whole, world):
    got, out = whole
    assert list(got["ANSWER"]) == ["1", "2a", "2b", "7", "8a", "8b", "3", "4", "5", "6"] and set(got["ANSWER"]) == set(ALL)
    assert got["ANSWER"] == dict.fromkeys(ALL, 1) and got["PASSED"] is True and got["FORMULA_KNOWS"] is True and list(got["MAIN"]) == ["weeks drawn 1 at a time", "weeks drawn 8 at a time"]
    on = world.rows.iloc[world.new]
    on = on[(on.week >= "2025-01-06") & (on.bars == label.LONG)]
    assert got["hours"] == len(on) and got["clean"] == pytest.approx(on.clean.mean()) and got["weeks"] == on.week.nunique()
    json.dumps(got)
    for name in ("PAGE", "AGAINST", "SIZE_PAGE", "SIZE_AGAINST", "COIN", "IN_PRICE"):
        a, b = (pd.read_csv(out / f"{name}{f}.csv") for f in ("", "_8_WEEKS"))
        assert len(a) == len(b) > 0 and not {"epoch", "verdict", "side"} & set(a) and not any(c.startswith(("live", "called")) for c in a)
        assert "number" not in a or not a.number.str.startswith(("live", "called")).any()
    assert {"RELIABILITY.csv", "INSIDE_LARGE.csv", "MAKEUP.csv", "LIVE.csv", "BY_MONTH.csv", "BY_RELEASE.csv"} <= {p.name for p in out.iterdir()}


def test_each_kind_of_release_is_told_by_itself(whole, world):
    t, rows = pd.read_csv(whole[1] / "BY_RELEASE.csv"), world.rows.iloc[world.new]
    kind = steady.kinds(rows, world.x.iloc[world.new])
    assert len(t) == len(steady.PHASES) * 7 and not t.duplicated(["phase", "event"]).any()
    on = ((rows.week >= "2025-01-06") & (rows.bars == label.LONG)).to_numpy() & (kind[:, 0] > 0)  # due at the very start
    at = t[(t.phase == steady.PHASES[0]) & (t.event == "any")].iloc[0]
    assert at["rows"] == on.sum() > 0 and at.came == pytest.approx(rows.clean[on].mean())


def test_the_lead_is_that_of_a_slow_count_among_the_starts_that_count(whole, world):
    from sklearn.metrics import roc_auc_score
    raw, sizes = told(world)
    table = pd.read_csv(whole[1] / "AGAINST.csv")
    rows = world.rows.iloc[world.new]
    on = ((rows.week >= "2025-01-06") & (rows.bars == label.LONG)).to_numpy()
    clean, chance = rows.clean.to_numpy()[on], {k: v[world.new][on] for k, v in put_right(world, raw).items()}
    for question, (a, b) in phase.PAIRS.items():
        t = table[(table.set == "ALL60") & (table.question == question)].set_index("number")
        assert t.gap["auc"] == pytest.approx(roc_auc_score(clean, chance[a]) - roc_auc_score(clean, chance[b]), abs=1e-9)
        assert t.gap["brier"] == pytest.approx(np.mean((chance[b] - clean) ** 2) - np.mean((chance[a] - clean) ** 2), abs=1e-5)
        assert t.yes["auc"] == (t.gap["auc"] > 0 and t.low["auc"] > t.gap["auc"] / 2)
    page = pd.read_csv(whole[1] / "SIZE_AGAINST.csv").query("set == 'ALL60' and question == 1").set_index("number")
    size = np.log(rows["size"].to_numpy()[on])
    loss = {k: np.mean([np.mean(np.maximum(q * (size - sizes[k][world.new][on][:, i]), (q - 1) * (size - sizes[k][world.new][on][:, i]))) for i, q in enumerate((0.5, 0.75, 0.9))]) for k in ("CLOCK", "PLAIN")}
    assert page.gap["pinball"] == pytest.approx(loss["CLOCK"] - loss["PLAIN"], abs=1e-9)


def test_clock_and_calendar_alone_pass_nothing(world, tmp_path):
    rng = np.random.default_rng(2)
    raw = {k: world.clock + 0.05 * rng.normal(size=len(world.rows)) for k in NAMES}
    got = judged(tmp_path, world, raw, {k: 0.3 * raw[k][:, None] + [0.6, 0.85, 1.05] for k in SIZED})
    assert not got["PASSED"] and not got["FORMULA_KNOWS"] and not any(got["ANSWER"][k] for k in ALL if k not in ("5", "6"))


def test_yes_needs_the_lower_end_over_half_the_gap():
    for gap, low, yes in ((1.0, 0.51, True), (1.0, 0.5, False), (1.0, 0.1, False), (-1.0, -0.4, False), (0.0, 0.0, False), (np.nan, np.nan, False)):
        assert phase.sure(gap, low) is yes


def test_passed_rests_on_one_two_and_nothing_else(world, tmp_path, monkeypatch):
    """Every interval end is set by hand, so that one demand at a time fails."""
    raw, sizes = told(world)
    for name in ("reliability", "inside_large", "makeup"):
        monkeypatch.setattr(score, name, lambda *a: pd.DataFrame(dict(epoch=[phase.PERIOD])))
    real, fails = score.against, {}

    def against(a, b, d):
        t = real(a, b, d)
        for number in fails.get((a, b), ()):
            at = t.number == number
            if "pinball" in set(t.number) and number != "pinball":
                continue  # the table of the sizes has an entry for the same pair
            t.loc[at, "low"] = 0.49 * t.loc[at, "gap"]
        return t
    monkeypatch.setattr(score, "against", against)
    for k, (pair, number, answer, passed) in enumerate(((("PLAIN", "CLOCK"), "pinball", "1", False), (("PLAIN", "CLOCK"), "auc", "2a", False), (("PLAIN", "TABLE"), "brier", "2b", False), (("PLAIN", "TABLE"), "top10", "3", True), (("PLAIN", "RULE"), "brier", "7", True),
                                                        (("RULE", "CLOCK"), "auc", "8a", True))):
        fails.clear()
        fails[pair] = (number,)
        (tmp_path / str(k)).mkdir()
        got = judged(tmp_path / str(k), world, raw, sizes)
        assert got["ANSWER"] == dict.fromkeys(ALL, 1) | {answer: 0} and got["PASSED"] is passed and got["FORMULA_KNOWS"] is (answer != "8a")


def test_chances_that_are_too_low_do_not_keep_their_word(world, tmp_path):
    raw, sizes = told(world)
    got = judged(tmp_path, world, raw, sizes, {k: v * 0.7 for k, v in put_right(world, raw).items()})
    assert got["ANSWER"]["6"] == 0 and not got["QUESTION_6"]["PLAIN"]["kept"] and got["ANSWER"]["2a"] == 1


def test_who_was_over_the_limit_of_before_and_each_month(whole, world):
    _, out = whole
    raw, _ = told(world)
    rows = world.rows.iloc[world.new]
    on = ((rows.week >= "2025-01-06") & (rows.bars == label.LONG)).to_numpy()
    live, month = pd.read_csv(out / "LIVE.csv").set_index(["model", "share"]), pd.read_csv(out / "BY_MONTH.csv")
    r = raw["PLAIN"][world.new]
    over = on & (r >= np.quantile(raw["PLAIN"], 0.9))
    assert live.hours["PLAIN", 10] == over.sum() and live.called["PLAIN", 10] == pytest.approx(over.sum() / on.sum()) and live.clean["PLAIN", 10] == pytest.approx(rows.clean[over].mean()) and live["size"]["PLAIN", 10] == pytest.approx(rows["size"][over].mean())
    part = month[month.model == "PLAIN"]
    assert part.hours.sum() == on.sum() and part.month.is_unique and part.month.iloc[0] == "2025-01" and part.top.sum() == pytest.approx(round(0.1 * on.sum()), abs=1)
    jan = on & (pd.DatetimeIndex(rows.time).tz_convert("America/New_York").strftime("%Y-%m") == "2025-01")
    assert part.hours.iloc[0] == jan.sum() and part.clean.iloc[0] == pytest.approx(rows.clean[jan].mean())
    assert phase.over(np.array([1.0, 2.0, 3.0]), [2.0, 0.25]).tolist() == [0.0, 0.25, 1.0]


def test_what_puts_it_right_is_learned_in_the_three_years_before(world):
    raw, sizes = told(world)
    rows, first = world.rows, utc("2025-01-01")
    got = phase.right(rows, raw, sizes, first)
    past = rows.year.between(2022, 2024).to_numpy()
    assert got["learned_on"] == past.sum() and set(got["line"]) == set(NAMES) and set(got["shift"]) == set(SIZED)
    a, b = minimize(lambda p: np.mean(np.logaddexp(0, p[0] + p[1] * raw["RULE"][past]) - rows.clean.to_numpy()[past] * (p[0] + p[1] * raw["RULE"][past])), [0.0, 1.0]).x
    assert got["line"]["RULE"] == pytest.approx([a, b], abs=2e-3)
    off = np.log(rows["size"].to_numpy()[past]) - sizes["PLAIN"][past, 1]
    assert got["shift"]["PLAIN"][1] == pytest.approx(np.quantile(off, 0.75))
    late = past & (rows.year == 2024).to_numpy() & (rows.bars == label.LONG).to_numpy()
    over = phase.over(raw["PLAIN"][late], got["limit"]["PLAIN"]["10"])
    assert over.sum() == pytest.approx(0.1 * late.sum(), abs=1) and got["limit_from"] == late.sum()
    later = (rows.time >= first).to_numpy()
    wild = {k: np.where(later, 9.0, v) for k, v in raw.items()}
    again = phase.right(rows.assign(clean=np.where(later, 1.0, rows.clean), size=np.where(later, 99.0, rows["size"])), wild, sizes, first)
    assert again == got
    half = phase.right(rows, raw, sizes, utc("2024-07-01"))  # a day in the middle of a year: two whole years and the half before it
    assert half["learned_on"] == ((rows.year >= 2022) & (rows.time < utc("2024-07-01"))).sum() and half["limit_from"] == ((rows.time >= utc("2023-07-01")) & (rows.time < utc("2024-07-01")) & (rows.bars == label.LONG)).sum()


def test_whole_weeks_count_from_march_on(monkeypatch):
    days = pd.bdate_range("2027-01-04", "2028-09-01")
    bars = pd.DataFrame(dict(time=pd.DatetimeIndex(np.concatenate([(d - pd.Timedelta("7h") + pd.timedelta_range("0h", periods=276, freq="5min")).to_numpy() for d in days])).tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")))
    time = pd.DatetimeIndex([utc(t) for t in ("2027-03-05 15:00", "2027-03-07 23:00", "2027-03-08 15:00", "2028-09-01 19:30", "2028-09-01 20:30")])
    rows = pd.DataFrame(dict(time=time, end=time + pd.Timedelta("1h"), week=pd.to_datetime(["2027-03-01", "2027-03-08", "2027-03-08", "2028-08-28", "2028-08-28"])))
    on, first = phase.counted(rows, bars, NEW_VAULT, vault.END)
    assert first == pd.Timestamp("2027-03-08") and on.tolist() == [False, True, True, True, True] and phase.monday(NEW_VAULT) == utc("2027-03-08")
    assert rows.week[on].min() + pd.Timedelta(weeks=78) == pd.Timestamp("2028-09-04")
    fewer = bars[~bars.time.between("2027-01-10", "2027-01-24")]  # two weeks without prices: it begins later, and no answer has a say in that
    on, first = phase.counted(rows, fewer, NEW_VAULT, vault.END)
    assert first == pd.Timestamp("2027-03-22") and on.tolist() == [False, False, False, True, True]
    with pytest.raises(ValueError, match="TOO_FEW_DAYS"):
        phase.counted(rows, bars.iloc[: 276 * 40], NEW_VAULT, vault.END)


# From learning to the answer


@pytest.fixture
def stage(world, tmp_path, monkeypatch):
    """A walk that said what it was given, and models that are kept as their starts alone. Nothing is learned."""
    raw, sizes = told(world)
    old = np.flatnonzero((world.rows.time < SEALED_FROM).to_numpy())
    walked, folder = tmp_path / "WALK", tmp_path / "KEPT"
    walked.mkdir()
    at = world.rows["at"].to_numpy()
    np.savez(walked / "TREES.npz", at=at, **{f"score {k}": raw[k] for k in ("TABLE", "RULE", "CLOCK", "TREES")}, **{f"size {k}": sizes[k] for k in ("CLOCK", "TREES")})
    for s in first_run.NETS:
        (walked / f"NET_{s}").mkdir()
        np.savez(walked / f"NET_{s}/NET_{s}.npz", at=at, score=(2 * raw["PLAIN"] - raw["TREES"]), size=(2 * sizes["PLAIN"] - sizes["TREES"]))
    for name in ("TREES", *(f"NET_{s}/NET_{s}" for s in first_run.NETS)):
        (walked / f"{name}.json").write_text(json.dumps(dict(source={"labels/clean_expansion.py": "a"})))
    monkeypatch.setattr(phase, "WALKED", walked)
    monkeypatch.setattr(phase, "SHA", before.sums(walked))
    ready = lambda rows: SimpleNamespace(bars=None, atr=None, rows=rows, x=world.x.iloc[rows.index].reset_index(drop=True))  # noqa: E731
    monkeypatch.setattr(steady, "ready", lambda end: ready(world.rows.iloc[old]))

    def keep(last="2026-06-25 20:00:00+00:00", first="2026-07-01 00:00:00+00:00"):
        folder.mkdir()
        (folder / "KEPT.json").write_text(json.dumps(dict(first=first, last=last, source={})))
        for s in first_run.NETS:
            (folder / f"NET_{s}").mkdir()
            np.savez(folder / f"NET_{s}/FROZEN_{s}.npz", seed=s)
            (folder / f"NET_{s}/FROZEN_{s}.json").write_text(json.dumps(dict(end="2026-07-01", last="2026-06-25 20:00:00+00:00", source={})))
    monkeypatch.setattr(phase.frozen, "tell", lambda kept, rows, x: ({k: raw[k][world.new] for k in ("TABLE", "RULE", "CLOCK", "TREES")}, {k: sizes[k][world.new] for k in ("CLOCK", "TREES")}))
    monkeypatch.setattr(phase, "from_net", lambda data, ready: ((2 * raw["PLAIN"] - raw["TREES"])[world.new], (2 * sizes["PLAIN"] - sizes["TREES"])[world.new]))
    monkeypatch.setattr(phase, "counted", lambda rows, *a: ((rows.week >= "2025-01-06").to_numpy(), pd.Timestamp("2025-01-06")))
    monkeypatch.setattr(steady, "made", lambda bars, vix, plans: ready(world.rows.iloc[world.new]).__class__(bars=bars, atr=None, rows=world.rows.iloc[world.new].reset_index(drop=True), x=world.x.iloc[world.new].reset_index(drop=True)))
    monkeypatch.setattr(label, "paths", lambda bars, atr, rows: (len(rows), None))
    monkeypatch.setattr(label, "coin", lambda many, there: (0.6 * world.truth[world.new], None))
    monkeypatch.setattr(vault, "missing", lambda *a: dict(days=1, share=0.0, much=False))
    plans = pd.DataFrame(dict(release_utc=world.releases, came=True))
    monkeypatch.setattr(vault, "gold", lambda: "bars")
    monkeypatch.setattr(vault, "vix", lambda: "vix")
    monkeypatch.setattr(vault, "plans", lambda: plans)
    monkeypatch.setattr(phase, "KEPT", folder)
    monkeypatch.setattr(phase, "ANSWER", tmp_path / "ANSWER")
    monkeypatch.setattr(checked, "SHA", {k: v for k, v in checked.SHA.items() if k != folder / "LOCK.json"})
    return SimpleNamespace(folder=folder, keep=keep, out=tmp_path / "ANSWER", walked=walked, raw=raw, sizes=sizes)


def run(monkeypatch, *words):
    monkeypatch.setattr(sys, "argv", ["x", *map(str, words)])
    phase.main()


def write_down(folder):
    sha = hashlib.sha256((folder / "LOCK.json").read_bytes()).hexdigest()
    checked.SHA[folder / "LOCK.json"] = sha
    return sha


def test_from_the_lock_to_the_answer(world, stage, monkeypatch, capsys):
    stage.keep()
    run(monkeypatch, "--lock", stage.folder)
    of = json.loads((stage.folder / "LOCK.json").read_text())
    assert of["first"] == str(FIRST) and set(of["files"]) == {"KEPT.json", *(f"NET_{s}/FROZEN_{s}.{kind}" for s in (1, 2, 3) for kind in ("npz", "json"))}
    assert {"audit/expansion_tcn_v1.py", "studies/phase_1d_2027_v1.py", "data/vault.py", "labels/clean_expansion.py"} <= set(of["source"]) and {"python", "numpy", "torch", "lightgbm", "pytz"} <= set(of["packages"])
    past = ((world.rows.year >= 2024) & (world.rows.time < SEALED_FROM)).sum()
    assert of["learned_on"] == past
    with pytest.raises(FileExistsError):
        run(monkeypatch, "--lock", stage.folder)  # a lock is made once
    with pytest.raises(ValueError, match="NOT_LOCKED"):
        run(monkeypatch, "--score", stage.out)
    sha = write_down(stage.folder)
    assert sha in capsys.readouterr().out
    checked.SHA[stage.folder / "LOCK.json"] = "0" * 64
    with pytest.raises(ValueError, match="FILE_CHANGED"):
        run(monkeypatch, "--score", stage.out)
    write_down(stage.folder)
    with pytest.raises(ValueError, match="ONLY_TO"):
        run(monkeypatch, "--score", stage.out.with_name("ANOTHER"))
    run(monkeypatch, "--score", stage.out)
    result = json.loads((stage.out / "RESULT.json").read_text())
    assert result["PASSED"] and result["ANSWER"] == dict.fromkeys(ALL, 1) and result["lock"] == sha and result["kept_on"] == str(FIRST) and '"1": 1' in capsys.readouterr().out and result["packages_changed"] == {} and not list(stage.out.parent.glob("*.part"))
    page = pd.read_csv(stage.out / "PAGE.csv").query("set == 'ALL60'").set_index("model")
    rows = world.rows.iloc[world.new]
    on = ((rows.week >= "2025-01-06") & (rows.bars == label.LONG)).to_numpy()
    a, b = of["line"]["PLAIN"]
    assert page["mean"]["PLAIN"] == pytest.approx(expit(a + b * stage.raw["PLAIN"][world.new][on]).mean(), abs=1e-6)  # the line of LOCK.json, and nothing learned here
    with pytest.raises(ValueError, match="ANSWERED_BEFORE"):
        run(monkeypatch, "--score", stage.out)  # once


def test_a_kept_file_that_was_changed_or_learned_on_another_day_stops_it(stage, monkeypatch):
    stage.keep(last="2026-06-24 20:00:00+00:00")
    with pytest.raises(ValueError, match="KEPT_ON_OTHER_DAYS"):
        run(monkeypatch, "--lock", stage.folder)
    (stage.folder / "KEPT.json").write_text(json.dumps(dict(first="2026-07-01 00:00:00+00:00", last="2026-06-25 20:00:00+00:00", source={})))
    run(monkeypatch, "--lock", stage.folder)
    write_down(stage.folder)
    for name in ("NET_2/FROZEN_2.npz", "NET_3/FROZEN_3.json", "KEPT.json"):
        data = (stage.folder / name).read_bytes()
        (stage.folder / name).write_bytes(data + b" ")
        with pytest.raises(ValueError, match="FILE_CHANGED"):
            run(monkeypatch, "--score", stage.out)
        (stage.folder / name).write_bytes(data)
    assert not stage.out.exists()


def test_other_code_than_the_locked_does_not_answer(stage, monkeypatch):
    stage.keep()
    (stage.folder / "KEPT.json").write_text(json.dumps(dict(first="2026-07-01 00:00:00+00:00", last="2026-06-25 20:00:00+00:00", source={"labels/clean_expansion.py": "another"})))
    with pytest.raises(ValueError, match="LEARNED_WITH_OTHER_CODE .*clean_expansion"):
        run(monkeypatch, "--lock", stage.folder)
    (stage.folder / "KEPT.json").write_text(json.dumps(dict(first="2026-07-01 00:00:00+00:00", last="2026-06-25 20:00:00+00:00", source={})))
    run(monkeypatch, "--lock", stage.folder)
    path, asked = stage.folder / "LOCK.json", []
    good = json.loads(path.read_text())
    monkeypatch.setattr(vault, "missing", lambda *a: asked.append(1) or dict(days=1, share=0.0, much=True))
    for name in ("labels/clean_expansion.py", "audit/expansion_tcn_v1.py", "studies/phase_1d_2027_v1.py", "data/vault.py"):
        for other in (good["source"] | {name: "another"}, {k: v for k, v in good["source"].items() if k != name}):
            path.write_text(json.dumps(good | dict(source=other)))
            write_down(stage.folder)
            with pytest.raises(ValueError, match="OTHER_CODE_THAN_LOCKED"):
                run(monkeypatch, "--score", stage.out)
    assert not asked and not stage.out.exists()
    path.write_text(json.dumps(good | dict(source=good["source"] | {"data/checked.py": "it had fewer lines then"}, packages=good["packages"] | dict(numpy="1.0"))))
    write_down(stage.folder)
    run(monkeypatch, "--score", stage.out)
    result = json.loads((stage.out / "RESULT.json").read_text())
    assert list(result["packages_changed"]) == ["numpy"] and result["packages_changed"]["numpy"][0] == "1.0" and result["missing"]["much"]


def test_a_stop_on_the_way_leaves_nothing_to_read(stage, monkeypatch):
    stage.keep()
    run(monkeypatch, "--lock", stage.folder)
    write_down(stage.folder)
    real = score.inside_large
    monkeypatch.setattr(score, "inside_large", lambda *a: (_ for _ in ()).throw(MemoryError()))
    with pytest.raises(MemoryError):
        run(monkeypatch, "--score", stage.out)
    assert not list(stage.out.parent.glob("ANSWER*"))
    monkeypatch.setattr(score, "inside_large", real)
    part = stage.out.with_name("ANSWER.part")  # it stopped while it wrote: somebody may have seen it
    part.mkdir()
    with pytest.raises(ValueError, match="ANSWERED_BEFORE"):
        run(monkeypatch, "--score", stage.out)
    part.rmdir()
    monkeypatch.setattr(phase, "FEWEST", 200)
    with pytest.raises(ValueError, match="TOO_FEW_WEEKS"):
        run(monkeypatch, "--score", stage.out)
    monkeypatch.setattr(phase, "FEWEST", 70)
    run(monkeypatch, "--score", stage.out)
    assert (stage.out / "RESULT.json").exists()


def test_another_walk_than_the_one_that_was_finished_is_refused(stage, monkeypatch):
    stage.keep()
    np.savez(stage.walked / "NET_2/NET_2.npz", seed=9)
    with pytest.raises(ValueError, match="FILE_CHANGED"):
        run(monkeypatch, "--lock", stage.folder)
    assert not (stage.folder / "LOCK.json").exists()


def test_the_vault_is_asked_before_anything_is_written(stage, monkeypatch):
    stage.keep()
    checked.SHA[stage.folder / "LOCK.json"] = "0" * 64
    monkeypatch.setattr(vault, "gold", lambda: vault.opened(utc("2027-06-01")))
    with pytest.raises(ValueError, match="VAULT_OPENS"):
        run(monkeypatch, "--score", stage.out)
    assert not stage.out.exists()


def test_a_rehearsal_is_cold_and_stays_before_the_seal(monkeypatch):
    asked = []
    monkeypatch.setattr(phase.gold, "load", lambda end, first: asked.append((pd.Timestamp(first, tz="UTC"), end)) or "bars")  # as the real one reads `first`
    monkeypatch.setattr(vault, "sound", lambda bars, begins, end: (f"sound {bars}", {}))
    monkeypatch.setattr(vault, "whole", lambda bars, begins, end: asked.append((bars, begins, end)))
    vix = pd.Series(1.0, pd.date_range("2023-12-01 21:00", "2026-06-30 21:00", tz="UTC"))
    monkeypatch.setattr(phase.outside, "daily", lambda name: vix)
    monkeypatch.setattr(phase.outside, "plans", lambda: "plans")
    bars, known, plans, begins, end = phase.old(2024)
    assert bars == "sound bars" and asked == [(utc("2024-01-01"), end), (bars, begins, end)] and begins == utc("2024-01-01") and end == utc("2025-09-06") and known.index[0] == utc("2024-01-01 21:00") and known.index[-1] < end
    assert phase.old(2025)[4] == SEALED_FROM  # no further than there are old prices


def test_wrong_words_are_refused(monkeypatch, tmp_path):
    for words in ((), ("--keep", tmp_path / "a", "--lock", tmp_path / "b"), ("--score", tmp_path / "a", "--kept", tmp_path), ("--score", tmp_path / "a", "--rehearse", 2024), ("--keep", tmp_path / "a", "--rehearse", 2024, "--kept", tmp_path)):
        with pytest.raises(SystemExit):
            run(monkeypatch, *words)
    assert not list(tmp_path.iterdir())


def test_constants_are_those_of_the_plan():
    assert phase.PAIRS == {"2a": ("PLAIN", "CLOCK"), "2b": ("PLAIN", "TABLE"), "7": ("PLAIN", "RULE"), "8a": ("RULE", "CLOCK"), "8b": ("RULE", "TABLE")}
    assert phase.ANSWER.parent == phase.KEPT.parent and (phase.WARM, phase.FULL, phase.FEWEST, phase.BLOCKS, first_run.LEAST, score.BACK, score.SHARES, first_run.SLOPE, first_run.NEAR) == (pd.Timedelta("66D"), 43, 70, (1, 8), 0.002, 3, (0.1, 0.2), (0.8, 1.25), 0.2)
    assert checked.raw(phase.WALKED / "TREES.npz", phase.SHA["TREES.npz"]) if (phase.WALKED / "TREES.npz").exists() else True
