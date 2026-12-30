"""The handover script shows the status page, notices a changed original order, and starts nothing."""

from pathlib import Path
import shutil
import subprocess

import pytest

REPO = Path(__file__).resolve().parents[1]
FILES = ("STATUS.md", "CURRENT_HANDOVER.md", "GX1_RULES.md", "docs/PROTECTED_PATHS.md", "docs/ORIGINAL_PROJECT_GOAL.md", "scripts/gx1_handover.sh")


@pytest.fixture
def repo(tmp_path):
    for f in FILES:
        (tmp_path / f).parent.mkdir(exist_ok=True)
        shutil.copy(REPO / f, tmp_path / f)
    for a in (["init", "-q", "-b", "work"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "start"]):
        subprocess.run(["git", *a], cwd=tmp_path, check=True)
    return tmp_path


def run(repo, *arguments):
    return subprocess.run(["bash", str(repo / "scripts/gx1_handover.sh"), *arguments], capture_output=True, text=True, timeout=30)


def test_shows_the_status_page_and_the_code(repo):
    r = run(repo)
    assert r.returncode == 0 and (repo / "STATUS.md").read_text() in r.stdout and "Kode: work, " in r.stdout and "Ledig plass" in r.stdout
    assert "Ledig plass" not in run(repo, "--source-only").stdout
    assert run(repo, "--verbose").stdout.endswith((repo / "CURRENT_HANDOVER.md").read_text())
    assert subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True).stdout == ""


@pytest.mark.parametrize("name", FILES[:-1])
def test_stops_when_a_document_is_gone(repo, name):
    (repo / name).unlink()
    assert run(repo).returncode == 78


def test_stops_when_the_original_order_is_changed(repo):
    with (repo / "docs/ORIGINAL_PROJECT_GOAL.md").open("a") as f:
        f.write("one more line\n")
    r = run(repo)
    assert r.returncode == 78 and "ORIGINAL_PROJECT_GOAL" in r.stderr


def test_refuses_unknown_arguments(repo):
    assert run(repo, "--train").returncode == 2 and run(repo, "--check", "--verbose").returncode == 2 and run(repo, "--help").returncode == 0


def test_the_locked_rules_are_on_the_page():
    page = (REPO / "STATUS.md").read_text()
    assert "1. juli 2026" in page and "1. januar 2027" in page and "H1-ATR" in page and "Indikatorer slettes ikke" in page
    assert not (REPO / "NEXT_RUN_POLICY.json").exists()
