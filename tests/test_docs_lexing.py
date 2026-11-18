"""裸叙述词法与明确Unicode引用，纯文档反例。"""
import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_docs


def _extract(tmp_path, monkeypatch, text, files=()):
    monkeypatch.setattr(check_docs, "ROOT", tmp_path)
    for name in files:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# 标题\n", encoding="utf-8")
    source = tmp_path / "source.md"
    source.write_text(text, encoding="utf-8")
    refs = check_docs.extract(source)
    return refs, check_docs.check(refs, check_docs._build_suffix_index())[0]


def test_glued_chinese_prose_and_filename_joiners(tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch,
        "现存train_depth_ar.py；audit.json或analysis.md；CPU设备及线程数写results.json。",
        ["train_depth_ar.py", "audit.json", "analysis.md", "results.json"])
    assert [ref.target for ref in refs] == ["train_depth_ar.py", "audit.json", "analysis.md", "results.json"]
    assert errors == []


def test_filename_list_still_checks_each_missing_member(tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch, "仅写README.md/config.json/run.py。",
                           ["README.md", "run.py"])
    assert [ref.target for ref in refs] == ["README.md", "config.json", "run.py"]
    assert len(errors) == 1 and "config.json" in errors[0]


@pytest.mark.parametrize("text", ["`中文文件.md`", "[说明](中文文件.md)", "中文文件.md"])
def test_real_chinese_filename_and_missing_chinese_stay_strict(tmp_path, monkeypatch, text):
    refs, errors = _extract(tmp_path, monkeypatch, text, ["中文文件.md"])
    assert refs[0].target == "中文文件.md" and errors == []
    (tmp_path / "中文文件.md").unlink()
    assert check_docs.check(refs, check_docs._build_suffix_index())[0]


@pytest.mark.parametrize("text", ["`中文existing.md`", "[说明](中文existing.md)", "`README.md/config.json/run.py`"])
def test_explicit_refs_are_literal_not_rewritten(tmp_path, monkeypatch, text):
    refs, errors = _extract(tmp_path, monkeypatch, text, ["existing.md", "README.md", "config.json", "run.py"])
    assert len(refs) == 1 and errors


def test_chinese_directory_and_dotted_directory_remain_paths(tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch, "中文目录/run.py 目录.md/results.json",
                           ["中文目录/run.py", "目录.md/results.json"])
    assert [ref.target for ref in refs] == ["中文目录/run.py", "目录.md/results.json"]
    assert errors == []


def test_ascii_missing_and_line_or_key_guards_still_fail(tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch, "missing.py `data.json:1` `run.py:99` `data.json::missing`",
                           ["run.py"])
    (tmp_path / "data.json").write_text('{"ok": 1}', encoding="utf-8")
    errors = check_docs.check(refs, check_docs._build_suffix_index())[0]
    assert len(errors) == 4
    assert any("禁止行号引用" in error for error in errors)
    assert any("行号越界" in error for error in errors)
    assert any("键不存在" in error for error in errors)


def test_bound_readme_needs_no_byte_changes():
    source = ROOT / "axes/4-moe/4.1-sparse-experts/experiments/20261112-router-gradient-probe/README.md"
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    refs = check_docs.extract(source)
    targets = [ref.target for ref in refs]
    assert "README.md" in targets and "config.json" in targets and "run.py" in targets
    assert not any("写results" in target or "内置run" in target or "README.md/" in target for target in targets)
    errors = check_docs.check(refs, check_docs._build_suffix_index())[0]
    assert errors == [], errors
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_unmapped_document_gate_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(check_docs, "ROOT", tmp_path)
    (tmp_path / "index.md").write_text("## 索引\n## 边界\n", encoding="utf-8")
    (tmp_path / "未索引.md").write_text("# 文档\n", encoding="utf-8")
    monkeypatch.setattr(check_docs, "DOC_MAP_LAYERS", ((("*.md",), "index.md", "## 索引", "## 边界"),))
    assert any("未索引.md" in problem for problem in check_docs.check_doc_map())


def test_relative_path_after_prose_and_explicit_relative_reference(tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch,
        "当前./run.py:1；[驱动](./run.py)；`./run.py:1`", ["run.py"])
    assert [ref.target for ref in refs] == ["./run.py", "./run.py", "./run.py"]
    assert errors == []


def test_existing_bare_mixed_unicode_name_is_kept(tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch, "中文report.md", ["中文report.md"])
    assert [ref.target for ref in refs] == ["中文report.md"]
    assert errors == []


def test_unknown_bare_chinese_name_is_not_replaced_by_existing_ascii_tail(tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch, "中文existing.md", ["existing.md"])
    assert [ref.target for ref in refs] == ["中文existing.md"]
    assert len(errors) == 1 and "中文existing.md" in errors[0]


def test_prose_between_two_established_filenames_checks_both(tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch, "audit.json没有自记audit.py", ["audit.json"])
    assert [ref.target for ref in refs] == ["audit.json", "audit.py"]
    assert len(errors) == 1 and "audit.py" in errors[0]


@pytest.mark.parametrize("prefix", ["绑定清单必须覆盖", "Python运行环境", "再传本目录",
                                    "使工具不会把静态", "本阶段", "详见本轮恢复", "实际入口为"])
def test_bound_document_prose_boundaries_are_generic(prefix, tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch, prefix + "sample.py", ["sample.py"])
    assert [ref.target for ref in refs] == ["sample.py"] and errors == []
    (tmp_path / "sample.py").unlink()
    assert check_docs.check(refs, check_docs._build_suffix_index())[0]


@pytest.mark.parametrize("text", ["准备失败仍写failure.json", "若失败则写`other-error.json`", "异常时输出`诊断.json`"])
def test_conditional_outputs_are_counted_as_declared_not_silent(text, tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch, text)
    errors, absent, anchors = check_docs.check(refs, check_docs._build_suffix_index())
    assert errors == [] and len(absent) == 1 and anchors == []


@pytest.mark.parametrize("text", ["读取failure.json", "失败时读取other-error.json", "成功后保存failure.json"])
def test_failure_filename_or_failure_read_is_not_a_missing_target_exemption(text, tmp_path, monkeypatch):
    refs, errors = _extract(tmp_path, monkeypatch, text)
    assert len(errors) == 1


def test_conditional_output_does_not_hide_bad_key_on_existing_file(tmp_path, monkeypatch):
    refs, _ = _extract(tmp_path, monkeypatch, "失败时写`data.json::absent_key`", ["data.json"])
    (tmp_path / "data.json").write_text('{"ok":1}', encoding="utf-8")
    errors = check_docs.check(refs, check_docs._build_suffix_index())[0]
    assert len(errors) == 1 and "键不存在" in errors[0]
