"""G0/G1/G3 门的可失败断言。不执行研究本身（不跑族外模型的前向）。

环境无 pytest，用 unittest：
    python -m unittest test_gates -v

注意：`test_frozen_assets` 需 torch+backend（venv310-cu128 即可）；
`test_tokenizer_density` 需 transformers（只有 ouro-venv310-cu128 有）。
两者 skip 逻辑分离，缺环境时不会把整组测试拖红而掩盖真失败。
"""
import json
import unittest
from pathlib import Path

import score


class G32InputShape(unittest.TestCase):
    """G3.2：输入口径必须是 16 prompt x 4 臂 x 192 byte。"""

    def test_shapes(self):
        cfg = score.load_config()
        streams = score.load_streams()
        self.assertEqual(len(streams), cfg['input']['prompts'])
        n_bytes = cfg['input']['bytes_per_stream']
        total = 0
        for arm in score.ARMS:
            rows = score.extract(streams, arm)
            self.assertEqual([len(r) for r in rows], [n_bytes] * len(streams), msg=arm)
            total += sum(len(r) for r in rows)
        self.assertEqual(total, len(streams) * len(score.ARMS) * n_bytes)
        self.assertEqual(total, 12288)

    def test_mutation_is_caught(self):
        """变异：删掉 1 个 token 必须被抓红（证明 extract 真的在验长度）。"""
        streams = score.load_streams()
        streams[0]['arms']['native_ar']['tokens'].pop()
        with self.assertRaises(ValueError):
            score.extract(streams, 'native_ar')

    def test_token_ids_are_bytes(self):
        streams = score.load_streams()
        for rec in streams:
            for arm in score.ARMS:
                toks = rec['arms'][arm]['tokens']
                self.assertTrue(all(isinstance(t, int) and 0 <= t <= 255 for t in toks),
                                msg=f'prompt {rec["prompt_index"]} arm {arm}')


class G31FrozenAssets(unittest.TestCase):
    """G3.1：冻结资产内容 hash 必须等于 config 里的值，否则整个读数作废。"""

    def test_frozen_assets(self):
        try:
            import torch          # noqa: F401
        except ImportError:
            self.skipTest('torch not available in this interpreter')
        got = score.verify_frozen()
        want = score.load_config()['frozen']
        for key, value in want.items():
            self.assertEqual(got[key], value, msg=key)
        # heads 必须绑定同一 teacher（防止拿别的 teacher 训的头打分）
        self.assertEqual(got['heads_teacher_binding_sha256'], got['teacher_content_sha256'])


class G1Bootstrap(unittest.TestCase):
    """G1：bootstrap 的三种判定类必须各自可达，且退化保护有效。"""

    def test_degenerate_all_equal_is_flagged(self):
        r = score.paired_bootstrap([0.5] * 16, 200, 7)
        self.assertTrue(r['degenerate_all_equal'])
        self.assertEqual(r['verdict'], 'degenerate_all_equal')
        self.assertEqual(r['ci95'], [0.5, 0.5])

    def test_excludes_zero(self):
        r = score.paired_bootstrap([0.10 + 0.001 * i for i in range(16)], 2000, 7)
        self.assertEqual(r['verdict'], 'excludes_zero')
        self.assertGreater(r['ci95'][0], 0)

    def test_includes_zero(self):
        mixed = [0.05, -0.05] * 8
        r = score.paired_bootstrap(mixed, 2000, 7)
        self.assertEqual(r['verdict'], 'includes_zero')

    def test_includes_zero_is_not_equivalence(self):
        """钉住 falsification 纪律：含 0 时 direction() 必须返回 None，不能当等效。"""
        mixed = [0.05, -0.05] * 8
        r = score.paired_bootstrap(mixed, 2000, 7)
        self.assertIsNone(score.direction(r, r))


class G0Channel(unittest.TestCase):
    """G0：per-byte 被分词密度混淆，所以主指标必须是 per-token。

    这条把「已实测事实」钉成回归绊线：若哪天密度臂间差不再 > 2 倍，
    G0 的理由失效，协议要回退该条款而不是静默继续用 per-token。
    """

    def test_tokenizer_density_spread(self):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest('transformers not available in this interpreter')
        if not score.OURO.exists():
            self.skipTest('thirdparty tokenizer not on disk')
        tok = AutoTokenizer.from_pretrained(score.OURO, trust_remote_code=True,
                                            local_files_only=True)
        streams = score.load_streams()
        density = {}
        for arm in score.ARMS:
            raw = bytes(streams[0]['arms'][arm]['tokens'])
            text = raw.decode('utf8', 'replace')
            self.assertEqual(text.count('\ufffd'), 0, msg=arm)
            ids = score._ids(tok, text)
            density[arm] = len(ids) / len(raw)
        spread = max(density.values()) / min(density.values())
        self.assertGreater(spread, 2.0,
                           msg=f'density spread {spread:.2f} <= 2x; G0 rationale void')


if __name__ == '__main__':
    unittest.main(verbosity=2)
