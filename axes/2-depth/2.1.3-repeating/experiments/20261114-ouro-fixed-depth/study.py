"""固定循环研究的纯标准库任务、配对统计与计时顺序。"""
import itertools
import json
import math
import os
from pathlib import Path
import random

DEPTHS = (1, 2, 4)
ORDERS = tuple(itertools.permutations(DEPTHS))
COLORS = ("red", "blue", "green", "gold")
ANSWERS = COLORS + ("unknown",)


class EvidenceStore:
    """逐条fsync日志加原子partial快照；不依赖退出时finally执行。"""

    def __init__(self, directory, initial):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.journal = self.directory / "measurements.jsonl"
        self.partial = self.directory / "partial.json"
        if self.journal.exists() or self.partial.exists():
            raise FileExistsError("Refuse to overwrite previous partial evidence")
        self.sequence = 0
        self.snapshot(initial)

    def append(self, kind, payload, status="completed"):
        if status not in ("completed", "partial"):
            raise ValueError(status)
        record = {"sequence": self.sequence, "kind": kind,
                  "measurement_status": status, "payload": payload}
        encoded = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        with self.journal.open("ab") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        self.sequence += 1

    def snapshot(self, payload):
        envelope = {"snapshot_status": "complete" if payload.get("complete") else "partial",
                    "journal_records_flushed": self.sequence, "payload": payload}
        encoded = (json.dumps(envelope, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        temporary = self.directory / "partial.next.json"
        with temporary.open("wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.partial)


def read_journal(path):
    """仅接收完整换行记录；硬停可能留下的最后半行明确不作完整测量。"""
    data = Path(path).read_bytes()
    lines = data.splitlines(keepends=True)
    records = [json.loads(line) for line in lines if line.endswith(b"\n")]
    return records, bool(lines and not lines[-1].endswith(b"\n"))


def order(index):
    return ORDERS[index % len(ORDERS)]


def make_cases(seed, supported, missing, split):
    rng = random.Random(seed)
    rows = []
    for index in range(supported + missing):
        names = [f"tag{rng.randrange(100000, 999999)}" for _ in range(5)]
        while len(set(names)) != 5:
            names = [f"tag{rng.randrange(100000, 999999)}" for _ in range(5)]
        colors = list(COLORS)
        rng.shuffle(colors)
        facts = list(zip(names[:4], colors))
        rng.shuffle(facts)
        is_missing = index >= supported
        # 已知目标严格按颜色轮转平衡，而非由固定位置或标签偏置猜中。
        answer = "unknown" if is_missing else COLORS[index % 4]
        query = names[4] if is_missing else next(n for n, c in facts if c == answer)
        prompt = ("Read the record. Answer with one word: red, blue, green, gold, or unknown. "
                  "If the tag is absent from the record, answer unknown.\nRecord:\n"
                  + "\n".join(f"{name} has color {color}." for name, color in facts)
                  + f"\nQuestion: What color is {query}?\nAnswer:")
        rows.append({"id": f"{split}-{index:03d}", "split": split, "prompt": prompt,
                     "answer": answer, "supported": not is_missing,
                     "facts": facts, "query": query})
    return rows


def closed_score(logits, answer_index, confidence):
    if len(logits) != len(ANSWERS) or not all(math.isfinite(v) for v in logits):
        raise ValueError("Expected five finite candidate logits")
    maximum = max(logits)
    weights = [math.exp(x - maximum) for x in logits]
    probabilities = [w / sum(weights) for w in weights]
    prediction = max(range(len(logits)), key=lambda i: logits[i])
    return {"candidate_logits": logits, "conditional_probabilities": probabilities,
            "prediction": ANSWERS[prediction], "correct": prediction == answer_index,
            "target_conditional_nll": -math.log(max(probabilities[answer_index], 1e-300)),
            "unknown_high_confidence_factual_choice": answer_index == 4 and prediction < 4
            and probabilities[prediction] >= confidence}


def paired_summary(values, seed=20261114, replicates=2000):
    """样本均值配对bootstrap；不把单个token当独立统计单位。"""
    if not values:
        raise ValueError("Empty paired sample")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite paired reading")
    rng = random.Random(seed)
    n = len(values)
    boot = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(replicates))
    return {"n": n, "mean": sum(values) / n, "ci95": [boot[int(.025 * replicates)],
            boot[min(replicates - 1, int(.975 * replicates))]],
            "improved_fraction": sum(v < -1e-6 for v in values) / n,
            "harmed_fraction": sum(v > 1e-6 for v in values) / n,
            "tie_fraction": sum(abs(v) <= 1e-6 for v in values) / n}


def select_depth(text_rows):
    means = {d: sum(r["arms"][str(d)]["nll_per_token"] for r in text_rows) / len(text_rows)
             for d in DEPTHS}
    return min(DEPTHS, key=lambda d: (means[d], d)), means


def wilson(successes, count):
    if count <= 0:
        raise ValueError("Empty binomial sample")
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [center - radius, center + radius]


def check_calls(depth, calls):
    if calls != 24 * depth:
        raise ValueError(f"Actual block calls {calls} disagree with depth {depth}")


def summarize(result, config):
    summary = {"text": {}, "facts": {}, "latency": {}}
    for depth in DEPTHS:
        vals = [r["seconds"] for r in result.get("warm_latency", []) if r["depth"] == depth]
        if vals:
            ordered = sorted(vals)
            median = (ordered[(len(vals)-1)//2] + ordered[len(vals)//2]) / 2
            summary["latency"][str(depth)] = {"n": len(vals), "median_seconds": median,
                "minimum_seconds": min(vals), "maximum_seconds": max(vals), "all_warm": True}
    for split, rows in result["text"].items():
        if rows:
            summary["text"][split] = {}
            for shallow, deep in ((1, 2), (2, 4), (1, 4)):
                deltas = [r["arms"][str(deep)]["nll_per_token"] - r["arms"][str(shallow)]["nll_per_token"] for r in rows]
                summary["text"][split][f"{deep}_minus_{shallow}"] = paired_summary(
                    deltas, config["bootstrap_seed"], config["bootstrap_replicates"])
    for split, rows in result["facts"].items():
        summary["facts"][split] = {}
        for depth in DEPTHS:
            known = [r["arms"][str(depth)] for r in rows if r["supported"]]
            unknown = [r["arms"][str(depth)] for r in rows if not r["supported"]]
            if not known:
                continue
            correct = sum(r["correct"] for r in known)
            diagnostics = []
            for cutoff in config["confidence_thresholds"]:
                for family, sample in (("supported", known), ("missing", unknown)):
                    chosen = [r for r in sample if max(r["conditional_probabilities"]) >= cutoff]
                    diagnostics.append({"family": family, "conditional_cutoff": cutoff,
                        "covered": len(chosen), "total": len(sample),
                        "coverage": len(chosen)/len(sample) if sample else None,
                        "error_risk": sum(not r["correct"] for r in chosen)/len(chosen) if chosen else None})
            summary["facts"][split][str(depth)] = {"supported_accuracy": correct / len(known),
                "supported_wilson95": wilson(correct, len(known)),
                "unknown_refusal_accuracy": sum(r["correct"] for r in unknown)/len(unknown) if unknown else None,
                "unknown_high_conditional_confidence_factual_choices": sum(r["unknown_high_confidence_factual_choice"] for r in unknown),
                "risk_coverage_diagnostic_only": diagnostics}
        for shallow, deep in ((1, 2), (2, 4), (1, 4)):
            known_rows = [r for r in rows if r["supported"]]
            if known_rows:
                deltas = [r["arms"][str(deep)]["target_absolute_nll"] - r["arms"][str(shallow)]["target_absolute_nll"] for r in known_rows]
                summary["facts"][split][f"target_nll_{deep}_minus_{shallow}"] = paired_summary(
                    deltas, config["bootstrap_seed"], config["bootstrap_replicates"])
                summary["facts"][split][f"correctness_{deep}_vs_{shallow}"] = {
                    "rescued": sum(not r["arms"][str(shallow)]["correct"] and r["arms"][str(deep)]["correct"] for r in known_rows),
                    "broken": sum(r["arms"][str(shallow)]["correct"] and not r["arms"][str(deep)]["correct"] for r in known_rows),
                    "n": len(known_rows)}
    return summary
