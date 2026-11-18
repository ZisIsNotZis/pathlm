"""方向列只展示算式；接受率与bpc两个真实反例，纯文档回归。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_cost_table
import check_tree


def _source_row(relative):
    path = build_cost_table.ROOT / relative
    doc = check_tree.yaml.load(path.read_text(encoding="utf-8"), Loader=check_tree.DuplicateKeyLoader)
    row = dict(doc["cost_rows"][0])
    row.update(_id=doc["id"], _title=doc["title"], _dir=doc["dir"], _file=relative)
    return row


def test_real_acceptance_increase_is_not_displayed_as_worse():
    row = _source_row("axes/6-predict/6.3.3-latent-regression/project.yaml")
    assert str(row["delta"]) == "+0.0916"
    assert row["delta_direction"] == "arm_minus_comparator"
    cells = build_cost_table._table([row])[-1].split("|")
    assert cells[5].strip() == "Δ = 实验 − 对照"
    assert "更差" not in cells[5]


def test_real_bpc_decrease_display_does_not_claim_significance():
    row = _source_row("axes/2-depth/2.2.1-residual-form/project.yaml")
    assert str(row["delta"]) == "+0.0026"
    assert row["delta_direction"] == "comparator_minus_arm"
    cells = build_cost_table._table([row])[-1].split("|")
    assert cells[5].strip() == "Δ = 对照 − 实验"
    assert "改善" not in cells[5]
    assert "不表示统计显著改善" in cells[4]


def test_intro_and_labels_use_formulas_without_fixed_effects():
    intro = "\n".join(build_cost_table.INTRO)
    assert "`正 = 改善`" not in intro and "`正 = 更差`" not in intro
    assert "升降方向" in intro
    assert check_tree.DELTA_DIRECTION_LABELS == {
        "comparator_minus_arm": "Δ = 对照 − 实验",
        "arm_minus_comparator": "Δ = 实验 − 对照"}


def test_display_leaves_source_delta_unchanged():
    row = _source_row("axes/6-predict/6.3.3-latent-regression/project.yaml")
    before = dict(row)
    rendered = "\n".join(build_cost_table._table([row]))
    assert row == before
    assert "`+0.0916`" in rendered


def test_real_acceptance_row_is_not_rejected_by_implicit_bpc_preference():
    row = _source_row("axes/6-predict/6.3.3-latent-regression/project.yaml")
    check_tree.UNJUDGED.clear()
    assert check_tree.check_cost_row_direction(row, "accepted-rate") == []
    assert any("优劣不判" in note for note in check_tree.UNJUDGED)


def test_explicit_metric_preference_controls_effect_to_formula_translation():
    direction = "arm_minus_comparator"
    assert check_tree.check_cost_row_direction({"delta_direction": direction,
        "metric": "接受率（越高越好）；正 = 更好"}, "rate") == []
    assert check_tree.check_cost_row_direction({"delta_direction": direction,
        "metric": "bpc（越低越好）；正 = 更好"}, "bpc")
    assert check_tree.check_cost_row_direction({"delta_direction": "comparator_minus_arm",
        "metric": "bpc（越低越好）；正 = 更好"}, "bpc") == []


def test_formula_is_checked_even_without_metric_preference():
    row = {"delta_direction": "arm_minus_comparator",
           "metric": "Δ = 实验 − 对照；正 = 更好"}
    assert check_tree.check_cost_row_direction(row, "unknown-goal") == []
    row["delta_direction"] = "comparator_minus_arm"
    assert any("算式" in error for error in check_tree.check_cost_row_direction(row, "bad-order"))
