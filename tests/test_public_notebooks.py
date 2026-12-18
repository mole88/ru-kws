"""Check the presentation notebooks without requiring a GPU or a private dataset."""
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
BOOKS = sorted(NB.rglob("*.ipynb"))
RECIPES = sorted((NB / "experiments").glob("*.ipynb"))


def source(cell):
    return "".join(cell["source"])


@pytest.mark.parametrize("path", BOOKS, ids=lambda p: p.stem)
def test_notebook_structure_and_links(path):
    book = json.loads(path.read_text(encoding="utf-8"))
    assert book["nbformat"] == 4
    ids = [cell["id"] for cell in book["cells"]]
    assert len(set(ids)) == len(ids)
    for cell in book["cells"]:
        text = source(cell)
        if cell["cell_type"] == "code":
            compile(text, str(path), "exec")
            assert "base64.b64decode" not in text
        elif cell["cell_type"] == "markdown":
            assert not re.search(r"[\u0400-\u04ff]", text)
            for url in re.findall(r"\[[^\]]+\]\(([^ )]+)\)", text):
                if "://" not in url and not url.startswith("#"):
                    assert (path.parent / url.split("#")[0]).exists(), (path, url)


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: p.stem)
def test_recipe_defaults_only_print_commands(path, monkeypatch, capsys):
    monkeypatch.chdir(path.parent)
    def forbid(*args, **kwargs):
        pytest.fail("A preview must not start a child process")
    monkeypatch.setattr(subprocess, "run", forbid)
    book = json.loads(path.read_text(encoding="utf-8"))
    env = {}
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            exec(source(cell), env)
    output = capsys.readouterr().out
    assert "Preview only" in output and "python scripts/" in output
    assert env["EXECUTE"] is False


def test_action_counts_do_not_charge_negative_class_swaps():
    spec = importlib.util.spec_from_file_location("aggregate", ROOT / "scripts/summarize_defense.py")
    aggregate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aggregate)
    labels = aggregate.LABELS
    matrix = [[0] * len(labels) for _ in labels]
    for i, j in [(0, 0), (0, 1), (0, 7), (6, 0), (6, 7)]:
        matrix[i][j] += 1
    group = dict(class_order=list(labels), confusion_matrix=matrix, accuracy=.2, macro_f1=.1, count=5)
    result = aggregate.clip_summary({"test": group})
    assert (result["missed"], result["wrong"], result["false"]) == (1, 1, 1)


def test_published_aggregate_invariants():
    data = json.loads((ROOT / "results/v004-summary.json").read_text(encoding="utf-8"))
    models = data["clip_models"]
    n = sum(data["class_support"].values())
    assert {r["total"] for r in models.values()} == {n}
    errors = lambda row: sum(row[k] for k in ("missed", "wrong", "false"))
    pair = data["paired_kd_to_feature"]
    assert errors(models["kd"]) - errors(models["feature"]) == pair["fixed"] - pair["introduced"]
    assert all(r["tp"] + r["fn"] == r["true_events"] for r in data["reviewed_stream"].values())
