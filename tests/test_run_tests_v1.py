"""The side-by-side test runner must never call a file good that failed, hung, broke or held no tests, and never go past the thread limit."""

import time

import pytest

from gx1.scripts import run_tests_v1 as runner


def files(tmp_path, **texts):
    out = []
    for name, text in texts.items():
        (tmp_path / f"test_{name}.py").write_text(text, encoding="utf8")
        out.append(str(tmp_path / f"test_{name}.py"))
    return out


GOOD = "import pytest\ndef test_a(): pass\ndef test_b(): pass\ndef test_c(): pytest.skip('no')\n"
SLEEPS = "import time\ndef test_a(): time.sleep({})\n"


def test_a_good_file_is_good_and_every_test_is_counted(tmp_path):
    (f,), never = runner.run(files(tmp_path, x=GOOD), tmp_path)
    assert f.good and (f.tests, f.skipped) == (3, 1) and f.threads >= 1 and not never


def test_a_file_that_fails_breaks_or_holds_nothing_is_not_good(tmp_path):
    paths = files(
        tmp_path,
        fails="def test_a(): assert False\n",
        fixture="import pytest\n@pytest.fixture\ndef x(): raise ValueError\ndef test_a(x): pass\n",
        imports="import no_such_module\ndef test_a(): pass\n",
        nothing="x = 1\n",
        leaves="import os\ndef test_a(): os._exit(0)\n",
        dies="import os\ndef test_a(): os.abort()\n",
        good=GOOD,
    )
    done, never = runner.run(paths, tmp_path)
    assert {f.name for f in done if f.good} == {"test_good"} and len(done) == 7 and not never


def test_a_file_that_hangs_is_stopped_with_what_it_started(tmp_path, capsys):
    text = f"import os, time\ndef test_a():\n    child = os.fork()\n    if child:\n        open({str(tmp_path / 'child')!r}, 'w').write(str(child))\n    time.sleep(600)\n"
    began = time.time()
    (f,), _ = runner.run(files(tmp_path, x=text), tmp_path, limit=8)
    assert not f.good and time.time() - began < 30 and "HUNG" in capsys.readouterr().out
    child = (tmp_path / "child").read_text()
    for _ in range(50):
        try:
            if open(f"/proc/{child}/stat").read().rsplit(")", 1)[1].split()[0] == "Z":
                return
        except (FileNotFoundError, ProcessLookupError):
            return
        time.sleep(0.1)
    raise AssertionError("CHILD_STILL_RUNS")


def test_files_wait_until_there_is_room_for_their_threads(tmp_path, monkeypatch):
    seen, ends = [], []
    monkeypatch.setattr(runner, "THREADS", {"test_big": 50, "test_huge": 99})

    class Watched(runner.File):
        def __init__(self, path, folder):
            super().__init__(path, folder)
            seen.append((self.name, [f.name for f in going]))
            going.append(self)

        def end(self, why=""):
            going.remove(self)
            ends.append(self.name)
            return super().end(why)

    going = []
    monkeypatch.setattr(runner, "File", Watched)
    done, never = runner.run(files(tmp_path, big=SLEEPS.format(1), huge=GOOD, a=GOOD, b=GOOD, c=GOOD), tmp_path)
    assert all(f.good for f in done) and len(done) == 5 and not never
    for name, others in seen:
        assert sum(runner.need(k) for k in [*others, name]) <= runner.ROOM or not others
    assert dict(seen)["test_huge"] == []


def test_the_run_stops_at_once_when_the_thread_limit_is_hit(tmp_path, monkeypatch, capsys):
    began = time.time()
    monkeypatch.setattr(runner, "SIDE_BY_SIDE", 1)
    monkeypatch.setattr(runner, "refused", lambda: int(time.time() - began > 2))
    done, never = runner.run(files(tmp_path, a=SLEEPS.format(60), b=GOOD), tmp_path)
    assert [f.good for f in done] == [False] and len(never) == 1 and time.time() - began < 20
    assert "THE THREAD LIMIT WAS HIT" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [False, True])
def test_one_bad_file_makes_the_whole_run_fail(tmp_path, monkeypatch, capsys, bad):
    paths = files(tmp_path, good=GOOD, **({"bad": "def test_a(): assert 1 == 2\n"} if bad else {}))
    monkeypatch.setattr("sys.argv", ["x", *paths])
    assert runner.main() == int(bad)
    page = capsys.readouterr().out
    assert ("NOT GOOD" in page) == ("assert 1 == 2" in page) == bad and f"{len(paths)} files, {3 + bad} tests, 1 skipped, {int(bad)} files not good" in page
