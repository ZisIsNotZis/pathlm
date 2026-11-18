"""G1「同预算少执行」的纯标准库判读：配平分配、阈值选择、重建核对。不 import torch。

所有函数都是确定性的、可单测的；GPU 只在 run_gpu.py 里出现。
判据与 .scratch/2026-11-18-hook-exit/PROTOCOL-gpu.md §2/§3 逐条对应。
"""
import importlib.util
import json
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
# 兄弟切片：同数据口径（enwik8 偏移/事实题模板）与同统计实现，只读、不改。
SIBLING = HERE.parent / "20261118-wide-depth-4v8"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load("wide_depth_study", SIBLING / "study.py")
ANSWERS = base.ANSWERS
COLORS = base.COLORS
make_cases = base.make_cases
read_text_segment = base.read_text_segment
paired_summary = base.paired_summary
classify_saturation = base.classify_saturation
wilson = base.wilson
mcnemar_exact = base.mcnemar_exact


# ---------------------------------------------------------------- G0 判据

EQUIVALENCE_LIMITS = {"max_abs": 2 ** -6, "mean_abs": 2 ** -8}  # 预登记，不事后放宽


def g0_case_passes(max_abs, mean_abs, argmax_equal):
    """单例等价判据。argmax 必须全等；max/mean 必须在预登记阀内。"""
    if not argmax_equal:
        return False, "argmax differs"
    if not math.isfinite(max_abs) or not math.isfinite(mean_abs):
        return False, "non-finite logits delta"
    if max_abs > EQUIVALENCE_LIMITS["max_abs"]:
        return False, f"max_abs {max_abs:.6g} > {EQUIVALENCE_LIMITS['max_abs']:.6g}"
    if mean_abs > EQUIVALENCE_LIMITS["mean_abs"]:
        return False, f"mean_abs {mean_abs:.6g} > {EQUIVALENCE_LIMITS['mean_abs']:.6g}"
    return True, "ok"


def g0_passes(cases, num_layers):
    """整体 G0：所有 samples×stop 深度全过，且 hooked 臂块调用严格少于跑满 8 步。

    cases: [{id, stop_step, max_abs, mean_abs, argmax_equal,
             hooked_block_calls, native_block_calls, full_block_calls}]
    只报 logits 一致而不降块调用，不算通过（预登记要求）。
    """
    failures = []
    for case in cases:
        ok, why = g0_case_passes(case["max_abs"], case["mean_abs"], case["argmax_equal"])
        if not ok:
            failures.append({"id": case["id"], "stop_step": case["stop_step"], "reason": why})
        expect = num_layers * (case["stop_step"] + 1)
        for arm in ("hooked_block_calls", "native_block_calls"):
            if case[arm] != expect:
                failures.append({"id": case["id"], "stop_step": case["stop_step"],
                                 "reason": f"{arm.replace('_', ' ')} {case[arm]} != {expect}"})
        if case["hooked_block_calls"] >= case["full_block_calls"]:
            failures.append({"id": case["id"], "stop_step": case["stop_step"],
                             "reason": "hooked path did not save execution over full depth"})
    return {"passed": not failures, "n_cases": len(cases), "failures": failures,
            "limits": EQUIVALENCE_LIMITS}


# ---------------------------------------------------------------- 数据重建核对

ROOT = HERE.parents[4]


def rebuild_samples(config, encode, split):
    """按 sibling config 的偏移/种子/步长确定性重建 split 的样本（不读 measurements）。

    返回 (text_rows, fact_rows)。调用方必须再用 check_reconstruction 对照已提交读数。
    """
    text_plan = config[split + "_text"]
    text_rows = []
    with (ROOT / ".tmp/enwik8").open("rb") as stream:
        for index in range(text_plan["count"]):
            offset = text_plan["offset"] + text_plan["stride_bytes"] * index
            row = read_text_segment(stream, offset, config["text_read_bytes"], encode,
                                    config["text_target_tokens"])
            row["id"] = f"{split}-text-{index:03d}"
            text_rows.append(row)
    fact_rows = make_cases(**config[split + "_facts"], split=split)
    for case in fact_rows:
        case["input_ids"] = encode(case["prompt"])
        if len(case["input_ids"]) > config["max_fact_prompt_tokens"]:
            raise ValueError(f"fact prompt too long: {case['id']}")
    return text_rows, fact_rows


def load_committed_token_counts(measurements_path):
    """从已提交 measurements.jsonl 读出每个 (kind,split,case_id) 的 input_tokens。

    已核事实：该文件不含 input_ids，只有计数；这里只取计数用于核对重建是否逐例一致。
    """
    counts = {}
    with pathlib.Path(measurements_path).open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            payload = record["payload"]
            if record["kind"] not in ("text_arm", "fact_arm"):
                continue
            key = (record["kind"], payload["split"], payload["case_id"])
            value = payload["metrics"]["input_tokens"]
            previous = counts.setdefault(key, value)
            if previous != value:
                raise ValueError(f"inconsistent input_tokens for {key}: {previous} vs {value}")
    return counts


def check_reconstruction(text_rows, fact_rows, counts, split):
    """逐例核对重建的 len(input_ids) == 已提交 input_tokens。任一不符即判重建错误。"""
    problems = []
    for row in text_rows:
        expected = counts.get(("text_arm", split, row["id"]))
        actual = len(row["input_ids"])
        if expected is None:
            problems.append({"id": row["id"], "reason": "missing in committed measurements"})
        elif expected != actual:
            problems.append({"id": row["id"], "reason": f"token count {actual} != committed {expected}"})
    for case in fact_rows:
        expected = counts.get(("fact_arm", split, case["id"]))
        actual = len(case["input_ids"])
        if expected is None:
            problems.append({"id": case["id"], "reason": "missing in committed measurements"})
        elif expected != actual:
            problems.append({"id": case["id"], "reason": f"token count {actual} != committed {expected}"})
    return {"passed": not problems, "n_text": len(text_rows), "n_facts": len(fact_rows),
            "problems": problems}


# ---------------------------------------------------------------- G1 策略与配平

THRESHOLDS = (0.5, 0.75, 0.9, 0.95, 0.99)  # 预登记候选，事后不得加
MIN_STOP_STEP = 1
MAX_STOP_STEP = 4          # = 训练循环数，不在 8 步上重复


def stop_step_from_gate(step_gate_logits, threshold):
    """S-gate：从第 MIN_STOP_STEP 步起，一旦 sigmoid(gate) >= threshold 就停。

    step_gate_logits[s] = 第 s 步 early_exit_gate 的原始 logit。
    停在第 s 步（0-based ⇒ 已执行 s+1 步）。无步满足则跑到 MAX_STOP_STEP。
    """
    sig = [1.0 / (1.0 + math.exp(-float(g))) for g in step_gate_logits]
    for step in range(MIN_STOP_STEP, min(MAX_STOP_STEP, len(sig) - 1) + 1):
        if sig[step] >= threshold:
            return step
    return MAX_STOP_STEP


def paired_fixed_assignment(steps):
    """把对照臂配成「平均实际块调用与策略臂相等（容差 0）」的确定性混合固定深度。

    策略臂总步数 S = sum(steps_i)。对照臂只用 floor(C)/ceil(C) 两档
    （C = 平均步数），按确定性索引划分，使两档之和恰好 == S。
    返回 (per_case_depths, info)；无法精确配平返回 (None, {'pairable': False, ...})。
    """
    n = len(steps)
    total = sum(steps)
    low, high = total // n, total // n + 1
    k = total - low * n              # 需要 high 档的样本数，使 low*(n-k)+high*k == total
    if not 0 <= k <= n:
        return None, {"pairable": False, "reason": "arithmetic mismatch", "total": total}
    # 确定性划分：前 k 个索引用 high；不随机、不按策略臂停深排序（避免相关）。
    depths = [high if index < k else low for index in range(n)]
    if sum(depths) != total:
        return None, {"pairable": False, "reason": "sum mismatch after assignment", "total": total}
    # 只有实际用到的档位才必须在范围内；k==0 时 high 根本不出现在分配里。
    used = {low} | ({high} if k else set())
    if min(used) < MIN_STOP_STEP or max(used) > MAX_STOP_STEP:
        return None, {"pairable": False,
                      "reason": f"fixed depths {sorted(used)} outside "
                                f"[{MIN_STOP_STEP},{MAX_STOP_STEP}]",
                      "low": low, "high": high}
    return depths, {"pairable": True, "low": low, "high": high, "n_low": n - k, "n_high": k,
                    "total_steps": total, "n": n, "mean_steps": total / n}


def choose_threshold(dev_metrics_by_threshold):
    """DEV 上 NLL 最优的阈值；平局取更大 t（更迟停）。只用于 DEV，不留 holdout。"""
    if not dev_metrics_by_threshold:
        raise ValueError("no threshold candidates")
    best = min(dev_metrics_by_threshold.values())
    tied = [t for t, v in dev_metrics_by_threshold.items() if abs(v - best) <= 1e-12]
    return max(tied)


def same_budget_summary(strategy_nll, control_nll, config):
    """配对 Δ = NLL(策略) - NLL(同预算对照)，逐例；负 = 策略更好。预登记分类。"""
    if len(strategy_nll) != len(control_nll):
        raise ValueError("paired arrays differ in length")
    deltas = [s - c for s, c in zip(strategy_nll, control_nll)]
    block = paired_summary(deltas, config["bootstrap_seed"], config["bootstrap_replicates"])
    block["verdict"] = classify_saturation(block["ci95"], block["mean"],
                                           config["marginal_nats_per_token"],
                                           block["degenerate_all_equal"])
    return block
