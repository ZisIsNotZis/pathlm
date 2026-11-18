"""纯标准库单测：python -m unittest test_study。不 import torch、不碰 GPU。"""
import json
from pathlib import Path
import unittest

import study

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))


def text_row(case_id, nll4, nll8):
    return {"id": case_id, "arms": {"4": {"nll_per_token": nll4},
                                   "8": {"nll_per_token": nll8}}}


def fact_row(case_id, nll4, nll8, correct4, correct8, supported=True):
    return {"id": case_id, "supported": supported,
            "answer": "unknown" if not supported else "red",
            "arms": {"4": {"target_absolute_nll": nll4, "correct": correct4},
                     "8": {"target_absolute_nll": nll8, "correct": correct8}}}


class TestPairedSummary(unittest.TestCase):
    def test_all_improve(self):
        block = study.paired_summary([-1.0, -2.0, -3.0], 1, 200)
        self.assertEqual(block["n"], 3)
        self.assertAlmostEqual(block["mean"], -2.0)
        self.assertEqual(block["improved_fraction"], 1.0)
        self.assertEqual(block["harmed_fraction"], 0.0)
        self.assertLess(block["ci95"][1], 0)

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            study.paired_summary([], 1, 200)

    def test_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            study.paired_summary([1.0, float("nan")], 1, 200)

    def test_bootstrap_deterministic(self):
        a = study.paired_summary([-0.1, 0.2, -0.3, 0.05], 20261114, 500)
        b = study.paired_summary([-0.1, 0.2, -0.3, 0.05], 20261114, 500)
        self.assertEqual(a["ci95"], b["ci95"])

    def test_degenerate_all_equal_flagged(self):
        """所有 Δ 完全相等时 bootstrap 宽度为 0；必须标记出来，不得当成“显著”。"""
        block = study.paired_summary([-0.005] * 6, 20261114, 500)
        self.assertTrue(block["degenerate_all_equal"])
        self.assertEqual(block["ci95"][0], block["ci95"][1])

    def test_tiny_sample_flagged(self):
        self.assertTrue(study.paired_summary([-1.0, 2.0], 1, 100)["tiny_sample"])
        self.assertFalse(study.paired_summary([-1.0 + 0.01 * i for i in range(16)], 1, 100)["tiny_sample"])


class TestClassification(unittest.TestCase):
    def test_continues(self):
        self.assertEqual(study.classify_saturation([-0.30, -0.20], -0.25, 0.05),
                         "continues_to_pay")

    def test_marginal_not_claimed(self):
        self.assertEqual(study.classify_saturation([-0.02, -0.005], -0.01, 0.05),
                         "improves_but_marginal")

    def test_saturated(self):
        self.assertEqual(study.classify_saturation([-0.02, 0.03], 0.001, 0.05),
                         "indistinguishable")

    def test_reversed(self):
        self.assertEqual(study.classify_saturation([0.01, 0.4], 0.2, 0.05), "reversed")

    def test_degenerate_cannot_be_directional(self):
        self.assertEqual(study.classify_saturation([-0.005, -0.005], -0.005, 0.05,
                                                  degenerate=True), "degenerate_undecidable")


class TestMcNemar(unittest.TestCase):
    def test_symmetric_is_one(self):
        self.assertAlmostEqual(study.mcnemar_exact(5, 5), 1.0)

    def test_no_flips(self):
        self.assertAlmostEqual(study.mcnemar_exact(0, 0), 1.0)

    def test_one_sided_direction(self):
        self.assertLess(study.mcnemar_exact(10, 0), 0.01)
        self.assertGreater(study.mcnemar_exact(3, 2), 0.05)


class TestWilson(unittest.TestCase):
    def test_bounds(self):
        low, high = study.wilson(15, 16)
        self.assertTrue(0 <= low < 15 / 16 < high <= 1)

    def test_monotone_in_p(self):
        # p 越高，Wilson 区间整体右移：下界与上界都应更高。
        low_hi, high_hi = study.wilson(15, 16)
        low_lo, high_lo = study.wilson(8, 16)
        self.assertGreater(low_hi, low_lo)
        self.assertGreater(high_hi, high_lo)

    def test_interval_narrows_with_n(self):
        # 同样 p=0.5，样本越大区间越窄。
        low_small, high_small = study.wilson(5, 10)
        low_big, high_big = study.wilson(50, 100)
        self.assertGreater(high_small - low_small, high_big - low_big)

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            study.wilson(0, 0)


class TestAnchor(unittest.TestCase):
    TOL = {"max_abs_nats": 0.001, "mean_abs_nats": 0.0001}

    def test_exact_reproduction_passes(self):
        block = study.anchor_reproduced({"a": 1.0, "b": 2.0}, {"a": 1.0, "b": 2.0}, self.TOL)
        self.assertTrue(block["pass"])
        self.assertEqual(block["max_abs"], 0.0)

    def test_small_drift_passes_but_reported(self):
        block = study.anchor_reproduced({"a": 1.0}, {"a": 1.00005}, self.TOL)
        self.assertTrue(block["pass"])
        self.assertGreater(block["max_abs"], 0)

    def test_drift_fails(self):
        self.assertFalse(study.anchor_reproduced({"a": 1.0}, {"a": 1.5}, self.TOL)["pass"])

    def test_id_set_mismatch_fails(self):
        block = study.anchor_reproduced({"a": 1.0}, {"b": 1.0}, self.TOL)
        self.assertFalse(block["pass"])
        self.assertEqual(block["missing_ids"], ["b"])
        self.assertEqual(block["extra_ids"], ["a"])


class TestSummarize(unittest.TestCase):
    def test_varying_small_delta_is_indistinguishable(self):
        # 有微小变化、方向正负皆有的样本：应落“不可分”而非伪造显著
        rows = {split: [text_row(f"{split}-{i}", 2.0, 2.0 + (-0.02 if i % 2 else 0.02))
                        for i in range(8)] for split in ("dev", "test")}
        summary = study.summarize(rows, {"dev": [], "test": []}, CONFIG)
        self.assertEqual(summary["text"]["dev"]["8_minus_4"]["verdict"], "indistinguishable")

    def test_all_equal_delta_is_undecidable_not_significant(self):
        rows = {split: [text_row(f"{split}-{i}", 2.0, 1.995) for i in range(6)]
                for split in ("dev", "test")}
        summary = study.summarize(rows, {"dev": [], "test": []}, CONFIG)
        self.assertEqual(summary["text"]["dev"]["8_minus_4"]["verdict"], "degenerate_undecidable")

    def test_text_continues_case(self):
        rows = {split: [text_row(f"{split}-{i}", 2.0, 1.5 + 0.01 * i) for i in range(8)]
                for split in ("dev", "test")}
        summary = study.summarize(rows, {"dev": [], "test": []}, CONFIG)
        self.assertEqual(summary["text"]["dev"]["8_minus_4"]["verdict"], "continues_to_pay")

    def test_text_reversed_case(self):
        rows = {split: [text_row(f"{split}-{i}", 2.0, 2.4 - 0.01 * i) for i in range(8)]
                for split in ("dev", "test")}
        summary = study.summarize(rows, {"dev": [], "test": []}, CONFIG)
        self.assertEqual(summary["text"]["dev"]["8_minus_4"]["verdict"], "reversed")

    def test_facts_flips_and_verdict(self):
        text_rows = {"dev": [text_row("d", 2.0, 1.9)], "test": [text_row("t", 2.0, 1.9)]}
        fact_rows = {"dev": [
            fact_row("a", 1.0, 0.5, False, True),
            fact_row("b", 1.0, 1.0, True, True),
            fact_row("c", 1.0, 2.0, True, False),
        ], "test": []}
        summary = study.summarize(text_rows, fact_rows, CONFIG)
        block = summary["facts"]["dev"]["target_nll_8_minus_4"]
        self.assertEqual(block["flips"]["rescued"], 1)
        self.assertEqual(block["flips"]["broken"], 1)
        self.assertEqual(block["flips"]["changed"], 2)
        self.assertEqual(summary["facts"]["dev"]["n_supported"], 3)

    def test_missing_cases_not_in_accuracy(self):
        text_rows = {"dev": [text_row("d", 2.0, 1.9)], "test": []}
        fact_rows = {"dev": [
            fact_row("a", 1.0, 1.0, True, True, supported=True),
            fact_row("m", 1.0, 1.0, False, True, supported=False),
        ], "test": []}
        summary = study.summarize(text_rows, fact_rows, CONFIG)
        self.assertEqual(summary["facts"]["dev"]["n_supported"], 1)
        self.assertEqual(summary["facts"]["dev"]["n_missing"], 1)
        self.assertEqual(summary["facts"]["dev"]["4"]["supported_accuracy"], 1.0)
        self.assertEqual(summary["facts"]["dev"]["8"]["unknown_refusal_accuracy"], 1.0)


class TestConfigDeclared(unittest.TestCase):
    def test_depths_are_anchor_and_one_extra(self):
        self.assertEqual(CONFIG["depths"], [4, 8])
        self.assertEqual(CONFIG["anchor_depth"], 4)
        self.assertEqual(CONFIG["trained_total_ut_steps"], 4)

    def test_budget_under_120(self):
        self.assertLessEqual(CONFIG["max_seconds"], 120)

    def test_health_gate_is_declared_depth_not_literal(self):
        self.assertIn(CONFIG["health_gate_depth"], CONFIG["depths"])

    def test_no_cache(self):
        self.assertFalse(CONFIG["use_cache"])

    def test_layers_declared(self):
        self.assertEqual(CONFIG["num_hidden_layers"], 24)


class TestCasesTemplate(unittest.TestCase):
    def test_shape_and_balance(self):
        rows = study.make_cases(771001, 16, 8, "dev")
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum(r["supported"] for r in rows), 16)
        supported = [r for r in rows if r["supported"]]
        counts = {color: sum(r["answer"] == color for r in supported) for color in study.COLORS}
        self.assertTrue(all(v == 4 for v in counts.values()), counts)

    def test_answer_not_leaked_into_prompt(self):
        """有答案题：prompt 里不应出现“该 query 的颜色就是答案”以外的泄漏（无 split/真值标签）。"""
        for row in study.make_cases(771001, 16, 8, "dev"):
            self.assertNotIn(row["split"], row["prompt"])
            self.assertNotIn(str(row["supported"]), row["prompt"])

    def test_splits_do_not_overlap(self):
        dev = {r["prompt"] for r in study.make_cases(771001, 16, 8, "dev")}
        test = {r["prompt"] for r in study.make_cases(992003, 32, 16, "test")}
        self.assertEqual(len(dev & test), 0)


def _main_body():
    """只取 main() 之后的源码：否则 index() 会先命中函数定义处的同名文本。"""
    source = (HERE / "run.py").read_text(encoding="utf-8")
    return source, source.index("def main()")

class TestDevTestBuildSplit(unittest.TestCase):
    """TEST 段的字节与 token 化都不得在 DEV 门之前发生。"""

    @staticmethod
    def _encode_factory(target):
        seen = []

        def encode(text):
            seen.append(text)
            return list(range(target + 1))

        return encode, seen

    def test_dev_build_never_looks_at_test(self):
        import run

        # 把 TEST 的 enwik8 区间设成不可能读到：一旦被读就会抛错，而不是静默成功。
        poisoned = json.loads(json.dumps(CONFIG))
        poisoned["test_text"] = {"offset": 10 ** 12, "count": 4, "stride_bytes": 4096}
        encode, seen = self._encode_factory(poisoned["text_target_tokens"])
        text, facts = run.build_dev_samples(poisoned, encode)
        self.assertEqual(len(text), poisoned["dev_text"]["count"])
        self.assertEqual(len(facts), poisoned["dev_facts"]["supported"] + poisoned["dev_facts"]["missing"])
        test_prompts = {c["prompt"] for c in study.make_cases(**poisoned["test_facts"], split="test")}
        self.assertEqual([p for p in seen if p in test_prompts], [],
                         "build_dev_samples tokenized a TEST prompt")

    def test_test_build_reads_test_only_when_called(self):
        import run

        encode, _ = self._encode_factory(CONFIG["text_target_tokens"])
        text, facts = run.build_test_samples(CONFIG, encode)
        self.assertEqual(len(text), CONFIG["test_text"]["count"])
        self.assertEqual(len(facts), CONFIG["test_facts"]["supported"] + CONFIG["test_facts"]["missing"])

    def test_no_combined_builder_left(self):
        """旧的 build_samples 会一口气建完 dev+test；不得复活。"""
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertNotIn("build_samples(", source)

    def test_test_build_is_guarded_by_the_gate(self):
        source, body = _main_body()
        gate = source.index('if not result.get("stopped_reason")', body)
        call = source.index("build_test_samples(config, encode)", body)
        self.assertLess(gate, call)
        # 定义行 "def build_test_samples(config, encode)" 不算调用点
        self.assertEqual(source.count("= build_test_samples(config, encode)"), 1,
                         "TEST 构建只能有一个调用点，且必须在门后")


class TestWallClockBudget(unittest.TestCase):
    def test_ensure_within_raises_when_exhausted(self):
        import time
        import run

        with self.assertRaises(TimeoutError):
            run.ensure_within(time.monotonic() - 1.0, "unit-test")

    def test_ensure_within_passes_with_time_left(self):
        import time
        import run

        self.assertGreater(run.ensure_within(time.monotonic() + 5.0, "unit-test"), 0)

    def test_timer_starts_at_process_entry(self):
        """120 s 必须覆盖授权核验/加载/建样本，而不是只覆盖前向。"""
        source, body = _main_body()
        start = source.index("started = time.monotonic()", body)
        self.assertLess(start, source.index("auth = authorize(", body))
        self.assertLess(start, source.index("asset, module, assets = load_author_assets", body))
        self.assertLess(source.index("deadline = started", body),
                        source.index("dev_text, dev_facts = build_dev_samples", body))
        self.assertEqual(source.count("started = time.monotonic()"), 1,
                         "只有一个计时起点，不得在中途重设")

    def test_every_stage_checks_deadline(self):
        source = (HERE / "run.py").read_text(encoding="utf-8")
        for stage in ("load_author_assets", "tokenizer", "build_dev_samples", "model load",
                      "build_test_samples"):
            self.assertIn(f'ensure_within(deadline, "{stage}")', source, stage)
        self.assertIn("ensure_within(deadline, f\"forward depth={depth}\")", source)

    def test_timeout_records_stopped_reason(self):
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertIn("isinstance(error, TimeoutError)", source)
        self.assertIn('result["stopped_reason"] = f"wall-clock budget exhausted', source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
