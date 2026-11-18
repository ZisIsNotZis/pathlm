"""嵌套读数存在性不等于重建资格；入口须同时有执行与源码身份证据。"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import inventory_runs as inv


def fixture(tmp_path, *, config=True, launch=True, correct_hash=True, scripts=("backend.py",)):
    path = "axes/a/item/experiments/sample"
    base = tmp_path / path
    base.mkdir(parents=True)
    (base / "run.py").write_text("# static checker\n", encoding="utf-8")
    texts = {}
    files = ["run.py"]
    for i, script in enumerate(scripts):
        (base / script).write_text("# torch.cuda training\n", encoding="utf-8")
        files.append(script)
        result_rel = f"evidence/raw/phase{i}/results.json"
        result = {"resolved_config": {"seed": 0} if config else {},
                  "code_hashes": {f"{path}/{script}": hashlib.sha256((base / script).read_bytes()).hexdigest() if correct_hash else "bad"}}
        texts[result_rel] = json.dumps(result)
        dest = base / result_rel
        dest.parent.mkdir(parents=True)
        dest.write_text(texts[result_rel], encoding="utf-8")
        files.append(result_rel)
        if launch:
            launch_rel = f"evidence/raw/phase{i}.launch.json"
            (base / launch_rel).write_text(json.dumps({"argv": ["python", str(tmp_path / path / script)]}), encoding="utf-8")
            files.append(launch_rel)
    exp = inv.Experiment(id="sample", path=path, item="axes/a/item", item_title="", files=tuple(files), entry="run.py")
    return exp, texts


def test_nested_presence_and_verified_entry_does_not_imply_reproducible(tmp_path):
    exp, texts = fixture(tmp_path)
    assert exp.has_results
    assert inv.collect_runs(tmp_path, exp.path, list(exp.files))[0].has_results
    inv._nested_provenance(tmp_path, exp, texts)
    assert exp.entry == "backend.py"
    assert "launch.json::argv" in exp.command
    inv._verdict(tmp_path, inv.Tree([f"{exp.path}/{f}" for f in exp.files]), exp)
    assert exp.verdict == "rebuildable_only"


@pytest.mark.parametrize("options", [{"config": False}, {"launch": False}, {"correct_hash": False}, {"scripts": ("backend.py", "other.py")}])
def test_nested_incomplete_or_conflicting_provenance_stays_unrebuildable(tmp_path, options):
    exp, texts = fixture(tmp_path, **options)
    inv._nested_provenance(tmp_path, exp, texts)
    inv._verdict(tmp_path, inv.Tree([]), exp)
    assert exp.has_results
    assert exp.entry == "run.py"
    assert exp.verdict == "not_reproducible"
    assert exp.missing


def test_legacy_no_results_and_top_level_rule_unchanged(tmp_path):
    exp = inv.Experiment(id="x", path="x", item="i", item_title="", files=("run.py",), entry="run.py")
    (tmp_path / "x").mkdir()
    (tmp_path / "x/run.py").write_text("# static\n", encoding="utf-8")
    inv._nested_provenance(tmp_path, exp, {})
    inv._verdict(tmp_path, inv.Tree([]), exp)
    assert exp.verdict == "not_reproducible" and exp.missing
    exp.files += ("results_foo.json",)
    exp.basis.clear()
    exp.missing.clear()
    inv._verdict(tmp_path, inv.Tree([]), exp)
    assert exp.verdict == "reproducible"


def test_legacy_top_level_result_is_not_retroactively_gated_by_nested_metadata(tmp_path):
    exp, texts = fixture(tmp_path, config=False)
    exp.files += ("results.json",)
    inv._nested_provenance(tmp_path, exp, texts)
    inv._verdict(tmp_path, inv.Tree([]), exp)
    assert exp.verdict == "rebuildable_only"
