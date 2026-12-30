"""Nothing in gx1 imports a study, and the lower folders do not know the higher ones."""

import ast
from pathlib import Path
import re

import pytest

GX1 = Path(__file__).resolve().parents[1] / "gx1"
FOLDERS = ("data", "features", "labels", "models", "judge", "studies")


def imported(text, home="gx1.somewhere"):
    """The full name of every module in import statements, at the top or inside functions, and every text that is not a docstring: that is
    where import_module, runpy and `python -m` get their names. `home` is the folder the file lies in. A name put together from parts is not seen."""
    full = lambda name, level: ".".join([*home.split(".")[: len(home.split(".")) - level + 1], *([name] if name else [])]) if level else name  # noqa: E731
    tree, out = ast.parse(text), set()
    told = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            whole = full(node.module, node.level)
            out |= {whole} | {f"{whole}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in told:
            dots = len(node.value) - len(node.value.lstrip("."))
            out.add(full(node.value[dots:], dots) if 0 < dots < 4 else node.value)
    return out


def knows(name, folder):
    return bool(re.search(rf"(^|[^\w.])gx1[./]{folder}(\W|$)", name))


def is_study(name):
    return knows(name, "studies")


def folder_of(path):
    return ".".join(path.relative_to(GX1.parent).parent.parts)


def test_the_folders_are_there():
    assert all((GX1 / f / "__init__.py").is_file() for f in FOLDERS) and (GX1.parent / "docs").is_dir()


def test_nothing_imports_a_study():
    bad = {str(p.relative_to(GX1)): sorted(filter(is_study, imported(p.read_text(), folder_of(p)))) for p in GX1.rglob("*.py") if p.relative_to(GX1).parts[0] != "studies"}
    assert not {k: v for k, v in bad.items() if v}


@pytest.mark.parametrize("text", ["import gx1.studies.x", "from gx1.studies import x", "from gx1 import studies", "def f():\n    from gx1.studies.x import y", "from ..studies import x", "from .. import studies", "importlib.import_module('gx1.studies.x')", "load(name='gx1.studies.x')", "import_module('..studies.x', __package__)", "run(['python', '-m', 'gx1.studies.x'])", "run_path('gx1/studies/x.py')", "import_module(f'gx1.studies.{x}')"])
def test_the_rule_sees_every_way_in(text):
    assert any(map(is_study, imported(text)))


def test_words_that_look_like_it_are_fine():
    assert not any(map(is_study, imported('"See gx1.studies."\nfrom gx1.audit import gc_flow_study_v1\nimport gx1.features.studies_of_nothing')))


@pytest.mark.parametrize("folder, may_not", [("data", ("features", "labels", "judge", "gbdt", "setups", "audit")), ("judge", ("setups", "audit", "features")), ("labels", ("setups", "audit", "judge", "features"))])
def test_the_lower_folders_do_not_know_the_higher_ones(folder, may_not):
    for p in (GX1 / folder).rglob("*.py"):
        assert not [n for n in imported(p.read_text(), folder_of(p)) if any(knows(n, m) for m in may_not)], p


@pytest.mark.parametrize("text", ["from ..features import regime_macro", "from .. import features", "import_module('..features.new_york', __package__)", "def f():\n    import gx1.features.new_york"])
def test_relative_ways_up_are_seen_too(text):
    assert any(knows(n, "features") for n in imported(text, "gx1.data")) and not any(knows(n, "judge") for n in imported(text, "gx1.data"))


def test_the_new_field_modules_are_not_ignored_by_git():
    """`data/` is ignored everywhere so that no prices are committed. The code folder is the exception."""
    rules = (GX1.parent / ".gitignore").read_text().splitlines()
    assert "!gx1/data/" in rules and rules.index("!gx1/data/") > max(i for i, r in enumerate(rules) if r.strip() in ("data/", "data", "**/data/"))
