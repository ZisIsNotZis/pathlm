"""无模型、无torch的任务与统计反例。"""
import importlib.util
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("ouro_study", Path(__file__).with_name("study.py"))
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


class StudyTests(unittest.TestCase):
    def test_balanced_truth_and_absent_query(self):
        cases = study.make_cases(11, 16, 8, "dev")
        self.assertEqual(cases, study.make_cases(11, 16, 8, "dev"))
        for color in study.COLORS:
            self.assertEqual(sum(c["answer"] == color for c in cases), 4)
        for c in cases:
            facts = dict(c["facts"])
            self.assertEqual(c["answer"], facts[c["query"]] if c["supported"] else "unknown")
            self.assertEqual(c["query"] in facts, c["supported"])
        self.assertNotEqual(cases[0]["prompt"], study.make_cases(12, 16, 8, "test")[0]["prompt"])

    def test_orders_do_not_favor_one_cold_depth(self):
        orders = [study.order(i) for i in range(6)]
        for position in range(3):
            for depth in study.DEPTHS:
                self.assertEqual(sum(o[position] == depth for o in orders), 2)

    def test_closed_confidence_is_not_full_vocab_probability(self):
        row = study.closed_score([9, 0, 0, 0, 0], 4, .8)
        self.assertTrue(row["unknown_high_confidence_factual_choice"])
        self.assertFalse(row["correct"])
        self.assertFalse(study.closed_score([0, 0, 0, 0, 9], 4, .8)["unknown_high_confidence_factual_choice"])
        self.assertFalse(study.closed_score([0, 0, 0, 0, 0], 4, .8)["unknown_high_confidence_factual_choice"])

    def test_direction_and_fixed_selection(self):
        summary = study.paired_summary([-1., -2.], replicates=100)
        self.assertEqual(summary["improved_fraction"], 1)
        self.assertEqual(summary["harmed_fraction"], 0)
        self.assertLess(summary["ci95"][1], 0)
        rows = [{"arms": {"1": {"nll_per_token": 3}, "2": {"nll_per_token": 2}, "4": {"nll_per_token": 2}}}]
        self.assertEqual(study.select_depth(rows)[0], 2)
        with self.assertRaises(ValueError):
            study.paired_summary([])

    def test_false_mask_saving_is_rejected(self):
        study.check_calls(1, 24)
        study.check_calls(4, 96)
        with self.assertRaises(ValueError):
            study.check_calls(1, 96)
        self.assertGreater(study.wilson(8, 16)[0], .25)
        self.assertLess(study.wilson(4, 16)[0], .25)

    def test_actual_warm_loop_keeps_first_reading_when_next_budget_fails(self):
        source = ast.parse(Path(__file__).with_name("run.py").read_bytes().decode("utf-8"))
        loop = next(n for n in ast.walk(source) if isinstance(n, ast.For)
                    and isinstance(n.target, ast.Name) and n.target.id == "round_index")
        code = compile(ast.Module(body=[loop], type_ignores=[]), "actual-run-warm-loop", "exec")
        with tempfile.TemporaryDirectory() as directory:
            result = {"complete": False, "warm_latency": []}
            store = study.EvidenceStore(directory, result)
            completed = [0]
            def forward(*args, **kwargs):
                if completed[0]:
                    raise TimeoutError("injected next budget failure")
                completed[0] += 1
                return None, {"seconds": .25, "actual_block_calls": 24}
            namespace = {"config": {"latency_rounds": 6}, "order": study.order,
                         "forward": forward, "latency_ids": [1], "timings": result["warm_latency"],
                         "store": store, "result": result}
            with self.assertRaises(TimeoutError):
                exec(code, namespace)
            persisted = json.loads(store.partial.read_bytes())
            readings, tail = study.read_journal(store.journal)
            self.assertEqual(len(persisted["payload"]["warm_latency"]), 1)
            self.assertEqual(persisted["snapshot_status"], "partial")
            self.assertEqual(len(readings), 1)
            self.assertEqual(readings[0]["measurement_status"], "completed")
            self.assertFalse(tail)
            # 原来的“局部列表全跑完才挂结果”反例会丢掉首条。
            old_result = {}
            local = []
            try:
                local.append({"seconds": .25})
                raise TimeoutError("before late result assignment")
            except TimeoutError:
                pass
            self.assertEqual(len(local), 1)
            self.assertNotIn("warm_latency", old_result)

    def test_hard_exit_preserves_flushed_measurement_without_finally(self):
        module_dir = str(Path(__file__).resolve().parent)
        with tempfile.TemporaryDirectory() as directory:
            # os._exit既不执行finally也不冲刷Python文件缓存，必须由append自己落盘。
            code = ("import sys,os;sys.path.insert(0,sys.argv[1]);from study import EvidenceStore;"
                    "s=EvidenceStore(sys.argv[2],{'complete':False,'phase':'preparing'});"
                    "s.append('warm_latency',{'seconds':0.25});os._exit(17)")
            child = subprocess.run([sys.executable, "-c", code, module_dir, directory], capture_output=True)
            self.assertEqual(child.returncode, 17)
            records, tail = study.read_journal(Path(directory) / "measurements.jsonl")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["payload"]["seconds"], .25)
            self.assertFalse(tail)
            self.assertEqual(json.loads((Path(directory) / "partial.json").read_bytes())["snapshot_status"], "partial")

    def test_unpersisted_control_and_partial_tail_are_not_completed_data(self):
        with tempfile.TemporaryDirectory() as directory:
            child = subprocess.run([sys.executable, "-c",
                "import os;readings=[{'seconds':.25}];os._exit(17)"], capture_output=True)
            self.assertEqual(child.returncode, 17)
            self.assertFalse((Path(directory) / "measurements.jsonl").exists())
            store = study.EvidenceStore(directory, {"complete": False})
            store.append("text_arm", {"nll": 1.})
            with store.journal.open("ab") as stream:
                stream.write(b'{"unfinished":')
            records, tail = study.read_journal(store.journal)
            self.assertEqual(len(records), 1)
            self.assertTrue(tail)
            with self.assertRaises(FileExistsError):
                study.EvidenceStore(directory, {"complete": False})


if __name__ == "__main__":
    unittest.main()
