"""四臂完形口径的 CPU 评分器（协议等价于 tasks.scorer_server，只改完形 query 与臂名）。

为什么另起一个模块而不是直接用 tasks.Scorer：
  tasks.py 的 scorer_server 把 rows 键写死成 (full_context/streamed/reset/donor)，
  且 full_context 文本用 private["query"]（旧问句）。要「只改同一完形 query」又
  「不动原 8 契约文件」，就必须在这里重建同一条消息协议：
    - 只能 import 冻结的 cohort/summarize，不改它们；
    - 文本构建与臂名换成本模块，行/真值/健康门语义与 tasks 完全一致。

隔离保证沿用原设计：本模块在 spawn 子进程里运行，只它持有完整历史与 gold；
模型/驱动进程在全部评分结束前拿不到 gold 或事件标签。dump 只回聚合与逐例
{seed,event,gold,prediction,gold_rank,gold_delta,confidence}，不回 raw token ids。
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
EXP = Path(r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/experiments/20261114-rolling-memory-control")
for _p in (str(EXP), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tasks import cohort, summarize  # noqa: E402  (冻结文件，只读)

FULL_RECORD = "full_record"
REAL_STATE = "real_state"
RESET = "reset"
SOURCE_SWITCH = "source_switch"
ARMS = (FULL_RECORD, REAL_STATE, RESET, SOURCE_SWITCH)
VALS = ("red", "blue", "green", "unknown")

# 唯一的语义改动点：完形句，与 v2 探针 nat_query 逐字一致（"is" 后无空格）。
def cloze(key):
    return f"The current color of {key} is"


def _private(case, arm):
    return case["donor_private"] if arm == SOURCE_SWITCH else case["private"]


def input_text(case, arm, part):
    """按臂/段返回（文本, 候选列表或 None）。与原 scorer_server 分支一一对应。"""
    if arm == FULL_RECORD:
        return "".join(case["chunks"]) + cloze(case["private"]["key"]), case["private"]["candidates"]
    private = _private(case, arm)
    if part == "query":
        return cloze(private["key"]), private["candidates"]
    chunks = case["donor_chunks"] if arm == SOURCE_SWITCH else case["chunks"]
    return chunks[part], None


def record_row(cases, rows, index, arm, scores):
    case = cases[index]
    private = _private(case, arm)
    log_scores = scores["log_scores"]
    best = max(range(len(log_scores)), key=log_scores.__getitem__)
    rows[arm].append({**private, **scores,
                      "prediction": private["candidates"][best],
                      "confidence": scores["closed_probabilities"][best]})


def _gold_positions(row):
    candidates = row["candidates"]
    log_scores = row["log_scores"]
    gold = row["gold"]
    gi = candidates.index(gold)
    order = sorted(range(len(candidates)), key=lambda i: log_scores[i], reverse=True)
    gold_rank = order.index(gi) + 1
    others = [log_scores[i] for i in range(len(candidates)) if i != gi]
    gold_delta = log_scores[gi] - max(others)  # gold 对最强错误候选的 log 优势，全事件都有定义
    return gold_rank, gold_delta


def analyze(rows):
    """分列：可答子集 raw 准确率（summarize 已给）与未知误答（wrong_nonunknown/unknown）。"""
    out = {}
    for arm in ARMS:
        arm_rows = rows[arm]
        summary = summarize(arm_rows)
        examples = []
        for row in arm_rows:
            rank, delta = _gold_positions(row)
            examples.append({"seed": row["seed"], "event": row["event"],
                             "gold": row["gold"], "prediction": row["prediction"],
                             "gold_rank": rank, "gold_delta": delta,
                             "confidence": row["confidence"]})
        out[arm] = {"summary": summary, "examples": examples}
    return out


def _threshold(rows, config):
    accepted = [r for r in rows[REAL_STATE]
                if r["prediction"] != "unknown" and r["confidence"] >= 0]
    choices = []
    for threshold in config["threshold_grid"]:
        picked = [r for r in rows[REAL_STATE]
                  if r["prediction"] != "unknown" and r["confidence"] >= threshold]
        wrong = sum(r["prediction"] != r["gold"] for r in picked)
        if picked and wrong / len(picked) <= config["risk_target_dev_only"]:
            choices.append((len(picked), -threshold, threshold))
    del accepted
    return max(choices)[2] if choices else None


def server(connection, n):
    cases = cohort("dev", n)
    rows = {arm: [] for arm in ARMS}
    while True:
        command, values = connection.recv()
        if command == "close":
            connection.send(True)
            return
        if command == "input":
            index, arm, part = values
            text, candidates = input_text(cases[index], arm, part)
            connection.send({"text": text, "candidates": candidates})
        elif command == "record":
            index, arm, scores = values
            record_row(cases, rows, index, arm, scores)
            connection.send(True)
        elif command == "summary":
            connection.send(summarize(rows[values]))
        elif command == "dump":
            connection.send({"rows": rows, "analysis": analyze(rows)})
        elif command == "threshold":
            connection.send(_threshold(rows, values))
        else:
            raise ValueError(command)


class Scorer:
    """与 tasks.Scorer 同协议，目标换成四臂完形 server。"""

    def __init__(self, n):
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=server, args=(child, n))
        self.process.start()
        child.close()

    def request(self, command, values=None):
        self.connection.send((command, values))
        if not self.connection.poll(120):
            raise TimeoutError("CPU scorer did not answer")
        return self.connection.recv()

    def close(self):
        try:
            self.request("close")
        finally:
            self.process.join(5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(5)
            self.connection.close()
