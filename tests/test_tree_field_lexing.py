"""成本证据路径与验证三要素的格式边界，不模拟科学判断。"""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_tree


def test_existing_dated_evidence_is_metadata_not_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(check_tree, "ROOT", tmp_path)
    target = tmp_path / "evidence" / "2031-02-03" / "REPORT.md"
    target.parent.mkdir(parents=True)
    target.write_text("证据", encoding="utf-8")
    assert check_tree.cost_model_wallclock_match("O(Td)，见 evidence/2031-02-03/REPORT.md。") is None
    assert check_tree.cost_model_wallclock_match("延迟30毫秒，见 evidence/2031-02-03/REPORT.md。")
    assert check_tree.cost_model_wallclock_match("截止2031-02-03，见 evidence/2031-02-03/REPORT.md。")


def test_nonexistent_path_cannot_mask_forbidden_date(tmp_path, monkeypatch):
    monkeypatch.setattr(check_tree, "ROOT", tmp_path)
    assert check_tree.cost_model_wallclock_match("参考 fake/2031-02-03/REPORT.md。")


@pytest.mark.parametrize("text", ["墙钟1分钟", "tokens/s=200", "wall_time=2", "latency=5", "2031-02-03"])
def test_real_cost_wallclock_or_date_remains_forbidden(text):
    assert check_tree.cost_model_wallclock_match(text)


def test_explicit_sibling_references_supply_baseline_and_objective_with_metric():
    doc = {"validation": "对照见同项sota_baseline，判定见objective_criteria。",
           "sota_baseline": "同预算固定深度", "objective_criteria": "配对CE下降且因果性保持"}
    assert check_tree.check_validation(doc, "source") == []


def test_siblings_without_explicit_references_are_not_implicit_validation():
    doc = {"validation": "报告当前观测", "sota_baseline": "stock基线",
           "objective_criteria": "判据为CE下降"}
    errors = check_tree.check_validation(doc, "source")
    assert len(errors) == 3


def test_empty_referenced_fields_cannot_pass_via_substrings_in_field_names():
    doc = {"validation": "见sota_baseline及objective_criteria；口径为bpc。",
           "sota_baseline": "", "objective_criteria": ""}
    errors = check_tree.check_validation(doc, "source")
    assert len(errors) == 2
    assert any("基线" in error for error in errors)
    assert any("客观判据" in error for error in errors)


def test_other_document_field_anchor_is_not_a_same_source_reference():
    doc = {"validation": "见other.yaml::sota_baseline及other.yaml::objective_criteria；口径为CE。",
           "sota_baseline": "当前本项对照", "objective_criteria": "当前本项判据"}
    errors = check_tree.check_validation(doc, "axes/current/project.yaml")
    assert len(errors) == 2
    doc["validation"] = "见project.yaml::sota_baseline及project.yaml::objective_criteria；口径为CE。"
    assert check_tree.check_validation(doc, "axes/current/project.yaml") == []
    doc["validation"] = "`见project.yaml::sota_baseline`及`other.yaml::objective_criteria`；口径为CE。"
    assert len(check_tree.check_validation(doc, "axes/current/project.yaml")) == 2


@pytest.mark.parametrize("code_label", [False, True])
@pytest.mark.parametrize("target, expected_errors", [("other.yaml", 2), ("project.yaml", 0)])
def test_markdown_field_label_does_not_override_actual_target(code_label, target, expected_errors):
    def link(key):
        label = f"`{key}`" if code_label else key
        return f"[{label}]({target}::{key})"
    doc = {"validation": f"见{link('sota_baseline')}及{link('objective_criteria')}；口径为CE。",
           "sota_baseline": "当前本项对照", "objective_criteria": "当前本项判据"}
    assert len(check_tree.check_validation(doc, "axes/current/project.yaml")) == expected_errors


def test_explicit_references_still_require_concrete_metric():
    doc = {"validation": "见sota_baseline及objective_criteria。", "sota_baseline": "固定方案",
           "objective_criteria": "评估可能的变化"}
    assert check_tree.check_validation(doc, "source") == ["source: validation 缺口径"]


@pytest.mark.parametrize("metric", ["CE", "NLL", "MACs", "字节", "接受率", "bpc"])
def test_explicit_measurement_vocab_is_supported(metric):
    assert check_tree.check_validation({"validation": f"对照stock，客观判据为{metric}下降"}, "source") == []


def test_machine_word_is_not_a_mac_metric():
    errors = check_tree.check_validation({"validation": "stock对照，客观判据，MACHINE"}, "source")
    assert errors == ["source: validation 缺口径"]
