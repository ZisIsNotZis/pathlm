"""研究二态和显式数值语义：纯文档回归，不导入模型。"""
import math
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_tree
import summary
import yaml


class ResearchContractTests(unittest.TestCase):
    def validate(self, status="todo", conclusion="", experiments=None, wp_status="进行中"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item = root / "axes" / "x"
            item.mkdir(parents=True)
            (root / "evidence").mkdir()
            doc = {key: "说明" for key in check_tree.REQUIRED}
            doc.update(dir="axes/x", status=status, conclusion=conclusion,
                       experiments=experiments or [], laws=[], cost_rows=[],
                       role_map={key: "角色" for key in check_tree.ROLE_REQUIRED},
                       milestone={"output": "判读", "acceptance": "有对照"},
                       work_packages=[{key: (wp_status if key == "status" else "说明")
                                       for key in check_tree.WP_REQUIRED}],
                       validation="stock 对照、客观判据、bpc口径", cost_model="FLOPs",
                       failure_analysis="", roadmap=[], gaps=[])
            path = item / "project.yaml"
            path.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
            with patch.object(check_tree, "ROOT", root):
                return check_tree.validate_file(path)[0]

    def test_todo_and_independent_wp_progress(self):
        self.assertEqual(self.validate(wp_status="已完成"), [])
        self.assertTrue(any("work_packages" in e for e in self.validate(wp_status="judged")))

    def test_judged_requires_local_evidence_and_conclusion(self):
        errors = self.validate(status="judged")
        self.assertTrue(any("无 conclusion" in e for e in errors))
        self.assertTrue(any("无 experiments" in e for e in errors))
        self.assertEqual(self.validate(status="judged", conclusion="仅支持局部观察",
                                       experiments=["evidence"]), [])

    def test_legacy_evidence_obligations_remain(self):
        self.assertTrue(any("failure_analysis" in e for e in self.validate(
            status="被否证", conclusion="旧局部判读", experiments=["evidence"])))
        self.assertTrue(any("无 experiments" in e for e in self.validate(status="已完成")))
        self.assertEqual(self.validate(status="进行中"), [])
        self.assertTrue(any("WP被否证" in e for e in self.validate(wp_status="被否证")))

    def test_invalid_status_and_explicit_legacy_notice(self):
        self.assertTrue(any("非法 status" in e for e in self.validate(status="全部完成")))
        notes = check_tree.status_migration_notes([
            {"path": "x", "doc": {"status": "进行中"}},
            {"path": "y", "doc": {"status": "todo"}}])
        self.assertEqual(len(notes), 1)
        self.assertIn("owner", notes[0])

    def test_summary_does_not_show_old_completion_as_current_judgment(self):
        row = summary._row({"status": "被否证"})
        self.assertEqual(row[4], "旧态待确认")
        self.assertEqual(summary._row({"status": "judged"})[4], "已有本地判读")
        entries = [{"path": "a", "doc": {"status": "被否证"}},
                   {"path": "b", "doc": {"status": "judged"}}]
        output = io.StringIO()
        with patch.object(check_tree, "validate_all", return_value=([], entries)), \
                patch.object(summary, "_aux_experiments", return_value=[]), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(summary.main([]), 0)
        self.assertIn("已有本地判读 1", output.getvalue())
        self.assertIn("旧态待owner确认 1", output.getvalue())


class NumericSemanticsTests(unittest.TestCase):
    def setUp(self):
        check_tree.UNDECLARED_FIELDS.clear()
        check_tree.UNJUDGED.clear()

    def row(self, **overrides):
        # 真实跳层事故：bpc越低越好；负的stock−skip不能解读为skip更好。
        row = dict(arm=1.557261, comparator=1.528040, delta=-0.029221,
                   delta_direction="comparator_minus_arm", metric_goal="lower",
                   claimed_effect="worse")
        row.update(overrides)
        return row

    def errors(self, row):
        return check_tree.check_numeric_comparisons("audit", {"numeric_comparisons": [row]})

    def test_true_incident_and_reversed_claim(self):
        self.assertEqual(self.errors(self.row()), [])
        self.assertTrue(any("数值方向" in e for e in self.errors(self.row(claimed_effect="better"))))

    def test_operand_order_and_metric_goal_are_independent(self):
        self.assertEqual(self.errors(self.row(delta=0.029221,
            delta_direction="arm_minus_comparator")), [])
        self.assertEqual(self.errors(self.row(metric_goal="higher", claimed_effect="better")), [])
        self.assertTrue(any("算式" in e for e in self.errors(self.row(delta=0.029221))))

    def test_finite_values_and_nonnegative_tolerance(self):
        for overrides in ({"arm": math.nan}, {"delta": math.inf}, {"arm": True},
                          {"atol": -1}, {"atol": math.inf}):
            self.assertTrue(self.errors(self.row(**overrides)))

    def test_zero_and_explicit_enum_validation(self):
        self.assertEqual(self.errors(self.row(arm=1, comparator=1, delta=0,
                                               claimed_effect="tied")), [])
        for overrides in ({"metric_goal": "unknown"}, {"claimed_effect": "inconclusive"},
                          {"delta_direction": "undeclared"}):
            self.assertTrue(self.errors(self.row(**overrides)))

    def test_results_entry_checks_numeric_claim_without_duplicate_delta_declarations(self):
        data = {"numeric_comparisons": [self.row()]}
        self.assertEqual(check_tree.check_results_delta_directions("audit", data), [])
        data["numeric_comparisons"][0]["claimed_effect"] = "better"
        self.assertTrue(check_tree.check_results_delta_directions("audit", data))
        nested = {"nested": {"numeric_comparisons": [{"delta": 1}]}}
        self.assertTrue(check_tree.check_results_delta_directions("audit", nested))

    def test_existing_direction_coverage_and_unknown_enum(self):
        data = {"delta_bpc": .01, "delta_directions": {"delta_bpc": "arm_minus_comparator"}}
        self.assertEqual(check_tree.check_results_delta_directions("audit", data), [])
        self.assertTrue(check_tree.check_results_delta_directions("audit", {"delta_bpc": .01}))
        data["delta_directions"]["delta_bpc"] = "wrong"
        self.assertTrue(check_tree.check_results_delta_directions("audit", data))

    def test_existing_mixed_directions_and_reversed_enum(self):
        data = {"criteria": {
            "criterion_quality": {"rule": "正 = 更好", "delta_bpc": .1},
            "criterion_cost": {"rule": "正 = 更慢", "delta_cost": .2}},
            "delta_directions": {"delta_bpc": "comparator_minus_arm",
                                 "delta_cost": "arm_minus_comparator"}}
        self.assertEqual(check_tree.check_results_delta_directions("audit", data), [])
        data["delta_directions"]["delta_bpc"] = "arm_minus_comparator"
        self.assertTrue(check_tree.check_results_delta_directions("audit", data))

    def test_undeclared_remains_visible_and_requires_note(self):
        data = {"delta_bpc": .1, "delta_directions": {"delta_bpc": "undeclared"}}
        self.assertTrue(check_tree.check_results_delta_directions("audit", data))
        data["delta_direction_note"] = "缺可比较方向"
        self.assertEqual(check_tree.check_results_delta_directions("audit", data), [])
        self.assertTrue(check_tree.UNDECLARED_FIELDS)

    def test_real_mixed_historical_result_retains_direction_contract(self):
        import json
        source = Path(__file__).resolve().parents[1] / (
            "axes/5-quant/5.1-kv-quant/experiments/2620-kv-budget-gaps/results.json")
        data = json.loads(source.read_text(encoding="utf-8"))
        self.assertEqual(check_tree.check_results_delta_directions("historical", data), [])


if __name__ == "__main__":
    unittest.main()
