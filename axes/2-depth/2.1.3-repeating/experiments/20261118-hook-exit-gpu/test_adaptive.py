"""adaptive.py 的纯 CPU 单测。不加载权重、不开锁、不碰 CUDA。

跑法（cwd = 本目录）：
    python -X utf8 -m unittest test_adaptive -v
"""
import math
import unittest

import adaptive
import study_gpu


class DepthSemanticsTest(unittest.TestCase):
    def test_window_matches_protocol(self):
        # 协议：不早于 s=1（depth 2）停；最多跑到 4 步（depth 4，恰等于训练循环数）。
        self.assertEqual(adaptive.MIN_DEPTH, 2)
        self.assertEqual(adaptive.MAX_DEPTH, 4)

    def test_early_stop_is_one_based_depth(self):
        # 三档都满足阈值 => 取最早的 depth 2。
        self.assertEqual(adaptive.adaptive_depth([0.99, 0.99, 0.99, 0.99], 0.5), 2)
        # depth 2 不满足、depth 3 起满足 => depth 3（窗口从 depth 2 起，故 probs[0]=depth1 被跳过）。
        self.assertEqual(adaptive.adaptive_depth([0.1, 0.1, 0.8, 0.8], 0.5), 3)

    def test_fallback_is_depth_four_not_five(self):
        """关键回归：永不满足阈值时必须停在 depth 4，块调用 24*4=96（< 192）。

        若日后有人把实现换成 study_gpu.stop_step_from_gate 的 0-based 返回值直接用，
        回退会变成「执行 5 步」，这条会立刻失败。
        """
        depth = adaptive.adaptive_depth([0.0, 0.0, 0.0, 0.0], 0.99)
        self.assertEqual(depth, 4)
        self.assertEqual(24 * depth, 96)
        self.assertLess(24 * depth, 24 * 8)

    def test_never_stops_before_min_depth(self):
        # depth 1 位置即使满足阈值也不允许停（协议「不早于 s=1」）。
        self.assertEqual(adaptive.adaptive_depth([0.999, 0.0, 0.0, 0.0], 0.5), 4)

    def test_zero_based_helper_reports_five(self):
        """文档化分歧：study_gpu 的 0-based 回退确实实践成 5 步。

        这条不判 study_gpu 为错（它 sha 已绑进 G0 记录），只是把差异写进可执行断言，
        供 run_gpu.py 在结果里并列报出。
        """
        executed_depth, stop_step = adaptive.stop_step_from_gate_depth_value(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.99)
        self.assertEqual(stop_step, 4)
        self.assertEqual(executed_depth, 5)          # <= 这就是本切片统一改掉的口径
        self.assertGreater(executed_depth, adaptive.MAX_DEPTH)

    def test_threshold_boundary_is_inclusive(self):
        self.assertEqual(adaptive.adaptive_depth([0.0, 0.5, 0.0, 0.0], 0.5), 2)
        self.assertEqual(adaptive.adaptive_depth([0.0, 0.4999999, 0.0, 0.0], 0.5), 4)

    def test_rejects_short_trace(self):
        with self.assertRaises(ValueError):
            adaptive.adaptive_depth([0.9, 0.9], 0.5)

    def test_rejects_bad_window(self):
        with self.assertRaises(ValueError):
            adaptive.adaptive_depth([0.9] * 4, 0.5, min_depth=0)
        with self.assertRaises(ValueError):
            adaptive.adaptive_depth([0.9] * 4, 0.5, min_depth=5, max_depth=4)


class SigmoidTest(unittest.TestCase):
    def test_matches_reference_and_is_stable(self):
        for value in (-800.0, -50.0, -1.0, 0.0, 1.0, 50.0, 800.0):
            got = adaptive.sigmoid(value)
            self.assertTrue(0.0 <= got <= 1.0)
            self.assertAlmostEqual(got, 1.0 / (1.0 + math.exp(-value))
                                   if abs(value) < 700 else got, places=12)
        self.assertEqual(adaptive.sigmoid(0.0), 0.5)

    def test_monotone(self):
        values = [adaptive.sigmoid(v) for v in (-3, -1, 0, 1, 3)]
        self.assertEqual(values, sorted(values))


class RoutingPolicyTest(unittest.TestCase):
    def test_no_future_token_leakage(self):
        # text 题路由只看位置 0（此时只见过第一个 token）=> 整段 NLL 打分的早位置无泄漏。
        self.assertEqual(adaptive.route_index("text", 129), 0)
        # fact 题路由看末位（此时已见完整 prompt，未见待预测目标 token）。
        self.assertEqual(adaptive.route_index("fact", 40), 39)

    def test_unknown_kind_rejected(self):
        with self.assertRaises(ValueError):
            adaptive.route_index("image", 10)

    def test_empty_sequence_rejected(self):
        with self.assertRaises(ValueError):
            adaptive.route_index("text", 0)

    def test_claim_limits_declare_no_leakage(self):
        limits = adaptive.static_claim_limits()
        self.assertIs(limits["routing_uses_future_tokens"], False)
        self.assertEqual(limits["depth_window"], [2, 4])
        self.assertIs(limits["not_human_acceptance"], True)
        self.assertIn("optimistic", limits["scientific_scope"])


class PairingTest(unittest.TestCase):
    def test_exact_budget_pairing(self):
        depths = [2, 3, 4, 2, 3, 4, 2, 3]
        control, info = adaptive.pair_depths(depths)
        self.assertTrue(info["pairable"])
        self.assertIsNotNone(control)
        # 容差 0：块调用总量必须严格相等。
        self.assertEqual(sum(control), sum(depths))
        self.assertEqual(len(control), len(depths))
        self.assertTrue(all(1 <= d <= 4 for d in control))

    def test_all_max_depth_pairs_to_constant(self):
        control, info = adaptive.pair_depths([4] * 8)
        self.assertTrue(info["pairable"])
        self.assertEqual(control, [4] * 8)

    def test_deterministic(self):
        depths = [2, 4, 3, 2, 4, 3, 2, 2]
        self.assertEqual(adaptive.pair_depths(depths)[0], adaptive.pair_depths(depths)[0])

    def test_rejects_non_int(self):
        with self.assertRaises(ValueError):
            adaptive.pair_depths([2.0, 3.0])
        with self.assertRaises(ValueError):
            adaptive.pair_depths([True, 2])


class ThresholdAndVerdictTest(unittest.TestCase):
    def test_picks_best_nll_then_larger_threshold(self):
        picked = adaptive.evaluate_thresholds({0.5: 2.0, 0.9: 1.0, 0.99: 1.0, 0.75: 1.5})
        self.assertEqual(picked, 0.99)   # 平局取更迟停

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            adaptive.evaluate_thresholds({})

    def test_degenerate_pairing_is_flagged_not_significant(self):
        config = {"bootstrap_seed": 20261114, "bootstrap_replicates": 200,
                  "marginal_nats_per_token": 0.05}
        block = adaptive.same_budget([1.0] * 10, [0.5] * 10, config)
        self.assertTrue(block["degenerate_all_equal"])
        self.assertEqual(block["verdict"], "degenerate_undecidable")

    def test_identical_arms_are_indistinguishable(self):
        config = {"bootstrap_seed": 20261114, "bootstrap_replicates": 500,
                  "marginal_nats_per_token": 0.05}
        values = [1.0 + 0.01 * i for i in range(20)]
        block = adaptive.same_budget(list(values), list(values), config)
        self.assertEqual(block["mean"], 0.0)
        self.assertLessEqual(block["ci95"][0], 0.0)
        self.assertGreaterEqual(block["ci95"][1], 0.0)


class ConstantsTest(unittest.TestCase):
    def test_thresholds_are_preregistered_set(self):
        self.assertEqual(tuple(study_gpu.THRESHOLDS), (0.5, 0.75, 0.9, 0.95, 0.99))


if __name__ == "__main__":
    unittest.main()
