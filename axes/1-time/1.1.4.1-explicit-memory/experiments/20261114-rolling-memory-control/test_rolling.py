"""小fake张量的真实storage生命周期与读写隔离；不加载预训练模型。"""
import unittest
import os
import tempfile
from pathlib import Path
import torch
from rolling import Adapter, State, digest, storage_inventory
from tasks import EVENTS, case, cohort, summarize, Scorer
from run import execute, run_arms


class Output(dict):
    def __getattr__(self, name):
        return self[name]


class Fake(torch.nn.Module):
    def __init__(self, leak=False, mutate=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.leak = leak
        self.mutate = mutate

    def forward(self, ids, softprompt=None, **kwargs):
        if self.leak:
            self.retained_input = ids
        if self.mutate and softprompt is not None:
            softprompt.add_(7)
        hidden = torch.ones(1, ids.shape[1] + 3, 4) * ids.float().sum()
        if softprompt is not None:
            hidden += softprompt.sum()
        logits = torch.arange(32).float().expand(1, ids.shape[1], 32).clone()
        return Output(logits=logits, softprompt=hidden[:, -3:],
                      past_key_values={"past_key_values": ((hidden[:, :2], hidden[:, :2]),)})


class StorageTests(unittest.TestCase):
    def test_inference_view_copied_and_old_storage_released(self):
        adapter = Adapter(Fake(), summary_length=3)
        state, telemetry = adapter.ingest([1, 2, 3, 4], adapter.reset("a"))
        self.assertEqual(telemetry["state"]["unique_storage_bytes"], 48)
        self.assertEqual(telemetry["old_storages_alive"], 0)
        again, audit = adapter.ingest([5], state)
        self.assertEqual(audit["state"]["unique_storage_bytes"], 48)
        self.assertEqual(again.chunks, 2)
        self.assertNotEqual(digest(state.summary), digest(again.summary))

    def test_model_retaining_input_is_rejected(self):
        adapter = Adapter(Fake(leak=True), summary_length=3)
        with self.assertRaises(AssertionError):
            adapter.ingest([1, 2], adapter.reset("a"))

    def test_query_model_retaining_input_is_rejected(self):
        adapter = Adapter(Fake(leak=True), summary_length=3)
        with self.assertRaises(AssertionError):
            adapter.score([1, 2], [[3], [4]], adapter.reset("a"))

    def test_query_and_ingest_do_not_mutate_parent_state(self):
        adapter = Adapter(Fake(mutate=True), summary_length=3)
        state = State(torch.ones(1, 3, 4), "a", 1)
        before = digest(state.summary)
        adapter.score([1, 2], [[4], [5]], state)
        adapter.ingest([1, 2], state)
        self.assertEqual(before, digest(state.summary))

    def test_unique_storage_not_logical_slice_sum(self):
        value = torch.zeros(20)
        info = storage_inventory([value[:4], value[5:9]])
        self.assertEqual(info["unique_storage_bytes"], 80)
        self.assertEqual(len(info["storages"]), 1)

    def test_query_rejects_length_bias(self):
        adapter = Adapter(Fake(), summary_length=3)
        with self.assertRaises(ValueError):
            adapter.score([1], [[2], [3, 4]], adapter.reset("a"))


class TaskTests(unittest.TestCase):
    def test_scoring_process_keeps_truth_and_history_private(self):
        exp = Path(__file__).resolve().parent
        root = exp.parents[4]
        with tempfile.TemporaryDirectory() as tmp:
            scorer = Scorer(4, tmp, exp, root)
            try:
                self.assertNotEqual(scorer.process.pid, os.getpid())
                message = scorer.request("input", (0, "streamed", 0))
                self.assertEqual(set(message), {"text"})
                message = scorer.request("input", (0, "streamed", "query"))
                self.assertEqual(set(message), {"text", "candidates"})
                self.assertNotIn("gold", message)
                scorer.request("record", (0, "streamed", {"log_scores": [0., -1., -2., -3.],
                                    "closed_probabilities": [.5, .2, .2, .1]}))
                summary = scorer.request("summary", "streamed")
                self.assertNotIn("key", summary)
                self.assertNotIn("query", summary)
            finally:
                scorer.close()

    def test_truth_and_destruction_are_different_events(self):
        for event in EVENTS:
            item = case(10, event)
            self.assertNotIn("query", str(item["chunks"]).lower())
            if event == "unchanged":
                self.assertNotEqual(item["chunks"], item["donor_chunks"])
                self.assertNotEqual(item["private"]["gold"], item["donor_private"]["gold"])
            if event in ("retracted", "absent"):
                self.assertEqual(item["private"]["gold"], "unknown")

    def test_splits_balanced_and_disjoint(self):
        dev, test = cohort("dev", 16), cohort("test", 32, unlock_confirmation=True)
        self.assertEqual({e:sum(x["private"]["event"] == e for x in dev) for e in EVENTS},
                         dict.fromkeys(EVENTS, 4))
        self.assertFalse({x["private"]["key"] for x in dev} & {x["private"]["key"] for x in test})

    def test_confirmation_split_locked_by_default(self):
        # G10：不是「没被调用」，而是运行路径硬拒绝。
        with self.assertRaises(PermissionError):
            cohort("test", 32)
        with self.assertRaises(PermissionError):
            cohort("test", 4)
        self.assertEqual(len(cohort("test", 4, unlock_confirmation=True)), 4)

    def test_donor_chunks_rebuild_source_fact_not_copy(self):
        # E3/G6/G7：donor 改的是摄入文本本身，四种事件都成立（含 absent）。
        for event in EVENTS:
            item = case(7, event)
            self.assertNotEqual(item["chunks"], item["donor_chunks"], event)
            joined = "".join(item["chunks"])
            donor = "".join(item["donor_chunks"])
            if event == "absent":
                # 旧实现会得到逐字节副本，因为 absent 没有 `color {old}.` 可替换。
                self.assertNotIn(f"Record: {item['private']['key']} has color", joined)
                self.assertNotIn(f"Record: {item['private']['key']} has color", donor)
                # 改的是干扰项颜色：两臂的干扰项颜色必须不同。
                self.assertNotEqual(joined.split("has color ")[1].split(".")[0],
                                    donor.split("has color ")[1].split(".")[0])
            if event == "updated":
                # 旧实现会留下「replacing X」而 X 从未作为当前值出现过。
                self.assertNotIn(f"replacing {item['private']['old']}", donor)
                self.assertIn(f"replacing {item['private']['old']}", joined)

    def test_always_unknown_does_not_pass_health(self):
        rows = [{"event": e, "prediction": "unknown", "gold": "unknown" if e in
                 ("absent", "retracted") else "red"} for e in EVENTS for _ in range(4)]
        result = summarize(rows)
        self.assertFalse(result["health_pass"])
        self.assertEqual(result["unanswerable_unknown"], 8)
        self.assertIsNone(result["open_hallucination_rate"])


class FakeAdapter:
    """不加载模型的最小臂执行器接口：只为验 run_arms/execute 的控制流语义。"""

    def __init__(self, scores=None, fail=None):
        self.scores = scores or (lambda n: [-9.0] * (n - 1) + [0.0])
        self.fail = fail
        self.ingest_calls = 0

    def reset(self, document_id):
        return {"document_id": document_id, "chunks": 0}

    def ingest(self, ids, state):
        self.ingest_calls += 1
        return {"document_id": state["document_id"], "chunks": state["chunks"] + 1}, \
            {"document_id": state["document_id"], "chunks": state["chunks"] + 1}

    def score(self, prefix_ids, candidate_ids, state):
        if self.fail == "score":
            raise TimeoutError("root five-minute GPU stage exhausted; no automatic retry")
        scores = self.scores(len(candidate_ids))
        maximum = max(scores)
        weights = [__import__("math").exp(s - maximum) for s in scores]
        total = sum(weights)
        return {"log_scores": scores, "closed_probabilities": [w / total for w in weights]}


class FakeScorer:
    """替身评分进程：不持有真值，只回固定文本/候选串并把记录交给 summarize。"""

    CANDIDATES = ["red", "blue", "green", "unknown"]

    def __init__(self):
        self.rows = {name: [] for name in ("full_context", "streamed", "reset", "donor")}
        self.saves = []

    def request(self, command, values=None):
        if command == "input":
            index, mode, part = values
            if part in ("query", None):
                # full_context（part=None）与 query 都要给候选整串；不携带 gold。
                return {"text": ("full " + str(index)) if part is None
                        else "Question: current color?" + chr(10) + "Answer:",
                        "candidates": list(self.CANDIDATES)}
            return {"text": f"segment {part}"}
        if command == "record":
            index, mode, scores = values
            best = max(range(len(scores["log_scores"])), key=scores["log_scores"].__getitem__)
            self.rows[mode].append({"event": "unchanged" if index % 2 else "updated",
                                    "prediction": self.CANDIDATES[best], "gold": "red",
                                    "confidence": scores["closed_probabilities"][best]})
            return True
        if command == "summary":
            return summarize(self.rows[values])
        if command == "threshold":
            return None
        if command == "save":
            self.saves.append(dict(values))
            return True
        raise ValueError(command)


def _encode(text, special=True):
    return [1] * max(1, min(len(text) // 4 + 1, 32))


class ArmExecutionTests(unittest.TestCase):
    CONFIG = {"dev_streams": 4, "max_input_tokens": 64, "threshold_grid": [0.5],
              "risk_target_dev_only": 0.1}

    def _payload(self):
        return {"complete": False, "scientific_scope": "short_health_not_long_memory",
                "state_audits": []}

    def test_E1_timeout_leaves_complete_false_and_reason(self):
        # 超时不得留下 complete=True，且必须留 error.type。
        payload = self._payload()
        saves = []
        with self.assertRaises(TimeoutError):
            execute(self.CONFIG, FakeAdapter(fail="score"), _encode, FakeScorer(), payload,
                    lambda: saves.append(payload.get("error")))
        self.assertFalse(payload["complete"])
        self.assertEqual(payload["error"]["type"], "TimeoutError")
        self.assertTrue(saves)  # execute 抛前已 checkpoint。

    def test_E2_health_gate_failure_stops_without_memory_claim(self):
        # FakeAdapter 恒把 unknown（候选末位）排最高 => 可答子集全错 => health_pass False。
        payload = self._payload()
        scorer = FakeScorer()
        execute(self.CONFIG, FakeAdapter(), _encode, scorer, payload, lambda: None)
        self.assertFalse(payload["full_context_summary"]["health_pass"])
        self.assertEqual(payload["complete"], True)
        self.assertEqual(payload["stop_reason"],
                         "short_same_weight_task_unhealthy_no_long_memory_claim")
        self.assertNotIn("streamed_summary", payload)
        self.assertEqual(payload["scientific_scope"], "short_health_not_long_memory")
        self.assertEqual(scorer.rows["streamed"], [])  # 健康门未过就不跑长期臂。

    def test_E2b_healthy_path_runs_all_arms(self):
        # 每候选都排首位（红）以让可答子集全对，验证四臂都真跑且满分。
        payload = self._payload()
        scorer = FakeScorer()
        adapter = FakeAdapter(scores=lambda n: [0.0] + [-9.0] * (n - 1))
        execute(self.CONFIG, adapter, _encode, scorer, payload, lambda: None)
        self.assertTrue(payload["full_context_summary"]["health_pass"])
        for name in ("streamed", "reset", "donor"):
            self.assertIn(name + "_summary", payload)
            self.assertTrue(payload[name + "_summary"]["health_pass"], name)
        self.assertEqual(adapter.ingest_calls, self.CONFIG["dev_streams"] * 3 * 2)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main()
