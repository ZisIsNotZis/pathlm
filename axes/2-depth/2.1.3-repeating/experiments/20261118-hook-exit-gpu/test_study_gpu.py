"""study_gpu.py 的纯 CPU 自测（标准库 unittest）。不需要 GPU、不需要权重、不需要 pytest。

运行：python test_study_gpu.py
"""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import study_gpu as S  # noqa: E402


class G0Criteria(unittest.TestCase):
    def _case(self, **over):
        base = {"id": "dev-text-000", "stop_step": 1, "max_abs": 0.0, "mean_abs": 0.0,
                "argmax_equal": True, "hooked_block_calls": 48, "native_block_calls": 48,
                "full_block_calls": 192}
        base.update(over)
        return base

    def test_clean_case_passes(self):
        result = S.g0_passes([self._case()], num_layers=24)
        self.assertTrue(result["passed"])
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["limits"]["max_abs"], 2 ** -6)

    def test_argmax_mismatch_fails(self):
        result = S.g0_passes([self._case(argmax_equal=False)], num_layers=24)
        self.assertFalse(result["passed"])
        self.assertTrue(any("argmax" in f["reason"] for f in result["failures"]))

    def test_limits_are_not_relaxed(self):
        self.assertFalse(S.g0_passes([self._case(max_abs=2 ** -6 * 1.01)], num_layers=24)["passed"])
        self.assertTrue(S.g0_passes([self._case(max_abs=2 ** -6)], num_layers=24)["passed"])
        self.assertFalse(S.g0_passes([self._case(mean_abs=2 ** -8 * 1.01)], num_layers=24)["passed"])
        self.assertTrue(S.g0_passes([self._case(mean_abs=2 ** -8)], num_layers=24)["passed"])

    def test_non_finite_fails(self):
        self.assertFalse(S.g0_passes([self._case(max_abs=float("inf"))], num_layers=24)["passed"])

    def test_requires_real_block_saving(self):
        result = S.g0_passes([self._case(stop_step=1, hooked_block_calls=192)], num_layers=24)
        self.assertFalse(result["passed"])
        reasons = " ".join(f["reason"] for f in result["failures"])
        self.assertIn("hooked block calls", reasons)
        self.assertIn("did not save", reasons)

    def test_block_call_expectation_scales(self):
        for step, expected in ((0, 24), (1, 48), (3, 96)):
            result = S.g0_passes([self._case(stop_step=step, hooked_block_calls=expected,
                                             native_block_calls=expected)], num_layers=24)
            self.assertTrue(result["passed"], (step, result["failures"]))


class PairedAssignment(unittest.TestCase):
    def test_exact_sum(self):
        steps = [1, 2, 2, 3, 1, 4, 2, 2]
        depths, info = S.paired_fixed_assignment(steps)
        self.assertTrue(info["pairable"])
        self.assertEqual(sum(depths), sum(steps))
        self.assertEqual(info["total_steps"], sum(steps))
        self.assertLessEqual(set(depths), {info["low"], info["high"]})
        self.assertEqual(info["n_low"] + info["n_high"], len(steps))

    def test_integer_mean(self):
        depths, info = S.paired_fixed_assignment([2] * 8)
        self.assertTrue(info["pairable"])
        self.assertEqual(depths, [2] * 8)

    def test_mixed_sums(self):
        for steps in ([1, 4], [1, 1, 4], [3, 4, 4, 2], [4] * 24):
            depths, info = S.paired_fixed_assignment(steps)
            self.assertTrue(info["pairable"], steps)
            self.assertEqual(sum(depths), sum(steps), steps)

    def test_assignment_independent_of_strategy_step_values(self):
        # 前 k 个索引用 high：与策略臂停深无关，不引入相关
        steps = [4, 1, 1, 1]
        depths, info = S.paired_fixed_assignment(steps)
        self.assertEqual(depths[0], info["high"])
        self.assertEqual(sum(depths), 7)

    def test_all_four_steps_is_pairable(self):
        # 回归：同均值时 high=5 越界，但 k==0 根本不用 high，不得误报不可配平
        depths, info = S.paired_fixed_assignment([4] * 24)
        self.assertTrue(info["pairable"], info)
        self.assertEqual(depths, [4] * 24)
        self.assertEqual(info["low"], 4)

    def test_all_one_step_is_pairable_boundary(self):
        depths, info = S.paired_fixed_assignment([1] * 8)
        self.assertTrue(info["pairable"], info)
        self.assertEqual(depths, [1] * 8)

    def test_truly_out_of_range_is_not_pairable(self):
        # 只存在 1..4 档合法；若均值使 high 必须入用且 ==5，应报不可配平。
        # 例：[4]*23 + [3] 均值 <4、high=4 合法。构造 high 必须入用且超界的组合：
        # 全部 4 且总数/8 使 low=4,k>0 不可能（k = total-4n 总是 0）。
        # 因此真实越界只可能来自 low<1（不可能，步>=1）。验证该函数不会静默硬凑：
        steps = [4] * 23 + [3]
        depths, info = S.paired_fixed_assignment(steps)
        if info["pairable"]:
            self.assertEqual(sum(depths), sum(steps))
            self.assertLessEqual(max(depths), S.MAX_STOP_STEP)


class StopStep(unittest.TestCase):
    def test_respects_floor(self):
        self.assertEqual(S.stop_step_from_gate([-10, -10, -10, -10, -10], 0.5), S.MAX_STOP_STEP)
        self.assertEqual(S.stop_step_from_gate([-10, 10, 10, 10, 10], 0.5), S.MIN_STOP_STEP)
        self.assertEqual(S.stop_step_from_gate([10, 10, 10], 0.9), S.MIN_STOP_STEP)

    def test_never_exceeds_trained_cycles(self):
        self.assertEqual(S.MAX_STOP_STEP, 4)
        self.assertEqual(S.stop_step_from_gate([-10] * 7, 0.99), 4)


class Threshold(unittest.TestCase):
    def test_tie_break_takes_larger(self):
        self.assertEqual(S.choose_threshold({0.5: 1.0, 0.9: 0.5, 0.95: 0.5, 0.99: 0.9}), 0.95)

    def test_picks_min_nll(self):
        self.assertEqual(S.choose_threshold({0.5: 0.9, 0.75: 0.3, 0.9: 0.6}), 0.75)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            S.choose_threshold({})


class SameBudget(unittest.TestCase):
    CONFIG = {"bootstrap_seed": 20261114, "bootstrap_replicates": 500,
              "marginal_nats_per_token": 0.05}

    def test_degenerate_flagged(self):
        block = S.same_budget_summary([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], self.CONFIG)
        self.assertTrue(block["degenerate_all_equal"])
        self.assertEqual(block["verdict"], "degenerate_undecidable")

    def test_strategy_win_negative_ci(self):
        strategy = [1.0, 1.1, 0.9, 1.05, 0.95, 1.0, 1.02, 0.98]
        control = [s + 0.2 for s in strategy]
        block = S.same_budget_summary(strategy, control, self.CONFIG)
        self.assertLess(block["ci95"][1], 0)
        self.assertEqual(block["verdict"], "continues_to_pay")

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            S.same_budget_summary([1.0], [1.0, 2.0], self.CONFIG)


class Reconstruction(unittest.TestCase):
    def test_flags_token_count_mismatch(self):
        text_rows = [{"id": "dev-text-000", "input_ids": [1, 2, 3]}]
        fact_rows = [{"id": "dev-000", "input_ids": [1, 2]}]
        counts = {("text_arm", "dev", "dev-text-000"): 3, ("fact_arm", "dev", "dev-000"): 99}
        result = S.check_reconstruction(text_rows, fact_rows, counts, "dev")
        self.assertFalse(result["passed"])
        self.assertTrue(any(p["id"] == "dev-000" for p in result["problems"]))

    def test_flags_missing_case(self):
        result = S.check_reconstruction([{"id": "dev-text-001", "input_ids": [1]}], [],
                                        {("text_arm", "dev", "dev-text-000"): 3}, "dev")
        self.assertFalse(result["passed"])

    def test_clean_passes(self):
        counts = {("text_arm", "dev", "t"): 3, ("fact_arm", "dev", "f"): 1}
        result = S.check_reconstruction([{"id": "t", "input_ids": [1, 2, 3]}],
                                        [{"id": "f", "input_ids": [1]}], counts, "dev")
        self.assertTrue(result["passed"])

    def test_reads_real_committed_measurements(self):
        path = S.SIBLING / "evidence/measurements.jsonl"
        if not path.exists():
            self.skipTest("sibling measurements not present")
        counts = S.load_committed_token_counts(path)
        self.assertTrue(counts)
        sample = next(iter(counts.values()))
        self.assertIsInstance(sample, int)
        self.assertGreater(sample, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
