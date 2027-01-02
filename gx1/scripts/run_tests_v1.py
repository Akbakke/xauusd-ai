"""Run the test files side by side, each in a process of its own.

scripts/gx1_capped_run.sh --class producer --mem 16G -- .venv/bin/python -m gx1.scripts.run_tests_v1 [tests/test_a.py ...]

The guarded runner allows 64 threads to everything in one job. When they are used up, CatBoost crashes or waits for ever (measured
2027-01-01); the evening before, the whole suite in one process had stood still for four hours. So every file has a number of threads
it may need, files start only while there is room, and the run stops at once if the limit is hit all the same. A file that is not done within LIMIT is stopped with everything it
started, and counts as failed.
"""

import argparse
from collections import Counter
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[2]
SIDE_BY_SIDE = 8  # the guarded runner gives 8 cores
ROOM = 60  # threads, of the 64
LIMIT = 300  # seconds for one file
THREADS = {  # the most seen in one file on 2027-01-01, and a little more
    "test_hundred_pips_v1": 36, "test_four_experts_v1": 24, "test_gbdt_v1": 20, "test_run_tests_v1": 16, "test_checked_data_v1": 13,
    "test_close_model_v1": 12, "test_three_gates_v1": 12, "test_rule_miner_v1": 11, "test_us10y_lead_v1": 11,
    "test_big_moves_v1": 10, "test_big_moves_by_hand_v1": 10, "test_big_moves_book_v1": 10, "test_expansion_v1": 10, "test_expansion_more_v1": 10,
    "test_phase_1c_v1": 10, "test_phase_1c_tables_v1": 10,
    "test_clean_expansion_trees_v1": 32, "test_expansion_tcn_v1": 16, "test_clean_expansion_labels_v1": 10, "test_unrest_fields_v1": 10, "test_regime_hmm_v1": 10, "test_expansion_score_v1": 10,
    "test_steady_expansion_v1": 12, "test_phase_1d_v2": 10, "test_phase_1d_v1": 10, "test_hour_break_v1": 14}
USUAL = 7  # threads for every other file
FIRST = ("test_hundred_pips_v1", "test_active_transform_causality", "test_gx1_capped_run_contract", "test_big_moves_book_v1")  # the slowest


def told(name):
    """What the system says about the threads of this job: pids.events how often one was refused, pids.peak the most there were at once."""
    page = Path(f"/sys/fs/cgroup{Path('/proc/self/cgroup').read_text().strip().split(':')[2]}/{name}")
    return int(page.read_text().split()[-1]) if page.exists() else 0


def refused():
    return told("pids.events")


def threads_now():
    """Threads in each session. Every file is a session of its own."""
    count = Counter()
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            field = stat.read_text(errors="replace").rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        count[int(field[3])] += int(field[17])
    return count


class File:
    def __init__(self, path, folder):
        self.path, self.name, self.began, self.threads = str(path), Path(path).stem, time.time(), 0
        self.page, self.log = folder / f"{self.name}.xml", folder / f"{self.name}.txt"
        with self.log.open("w") as log:
            self.p = subprocess.Popen(
                [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--tb=short", f"--basetemp={folder / self.name}", f"--junitxml={self.page}", self.path],
                cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                env=os.environ | dict(OMP_WAIT_POLICY="PASSIVE"))  # threads that wait leave the core to the other files

    def end(self, why=""):
        """Stop what is left of it, and tell how it went."""
        code = self.p.poll()
        try:
            os.killpg(self.p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.p.wait()
        self.seconds, self.tests, self.skipped, bad = time.time() - self.began, 0, 0, 0
        if self.page.exists() and not why:
            suite = ET.parse(self.page).getroot().find("testsuite")
            self.tests, self.skipped, bad = int(suite.get("tests")), int(suite.get("skipped")), int(suite.get("failures")) + int(suite.get("errors"))
        self.good = not why and code == 0 and self.tests > 0 and not bad
        if not self.good:
            text = self.log.read_text(errors="replace")
            print(f"== {self.path} {why or 'FAILED'}\n{text if len(text) < 6000 else text[:2500] + chr(10) + '...' + chr(10) + text[-3500:]}", flush=True)
        return self


def run(paths, folder, limit=LIMIT):
    """Every file once. Returns the files that ended and the paths that never started."""
    waiting = sorted(paths, key=lambda p: (Path(p).stem not in FIRST, -need(p)))
    going, done, before = [], [], refused()
    while waiting or going:
        while len(going) < SIDE_BY_SIDE:
            room = ROOM - sum(need(f.path) for f in going)
            fits = next((p for p in waiting if need(p) <= room or not going), None)
            if fits is None:
                break
            waiting.remove(fits)
            going.append(File(fits, folder))
        time.sleep(0.2)
        if refused() > before:
            print(f"THE THREAD LIMIT WAS HIT. Threads in use: {', '.join(f'{f.name} {f.threads}' for f in going)}", flush=True)
            return done + [f.end("STOPPED, NO THREADS LEFT") for f in going], waiting
        now = threads_now()
        for f in list(going):
            f.threads = max(f.threads, now[f.p.pid])
            late = time.time() - f.began > limit
            if late or f.p.poll() is not None:
                going.remove(f)
                done.append(f.end("HUNG" if late else ""))
    return done, waiting


def need(path):
    return THREADS.get(Path(path).stem, USUAL)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("files", nargs="*")
    paths = a.parse_args().files or [str(p.relative_to(REPO)) for p in sorted((REPO / "tests").glob("test_*.py"))]
    began = time.time()
    with tempfile.TemporaryDirectory(prefix="gx1_tests_") as folder:
        done, never = run(paths, Path(folder))
    bad = sorted(f.path for f in done if not f.good) + sorted(never)
    print("slowest: " + ", ".join(f"{f.name} {f.seconds:.0f} s" for f in sorted(done, key=lambda f: -f.seconds)[:12]))
    print("most threads: " + ", ".join(f"{f.name} {f.threads}" for f in sorted(done, key=lambda f: -f.threads)[:12]) + f" | at once {told('pids.peak')} of 64")
    print(f"{len(done)} files, {sum(f.tests for f in done)} tests, {sum(f.skipped for f in done)} skipped, {len(bad)} files not good, {time.time() - began:.0f} s")
    for path in bad:
        print("NOT GOOD", path)
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
