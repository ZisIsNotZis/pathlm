"""G1 自适应停深的纯标准库判读层：路由位置、深度选择、与协议语义的对齐。不 import torch。

## 为什么需要这一层

`.scratch/2026-11-18-hook-exit/PROTOCOL-gpu.md` §3 用 **0-based 步号** `s` 描述停点（`s ∈ {0,1,2,3}`，
`hooked(s)` 对应 `native(s+1)`）。`study_gpu.stop_step_from_gate` 沿用该 0-based 语义，其注释写
「停在第 s 步（0-based ⇒ 已执行 s+1 步）」，但**回退值是 `MAX_STOP_STEP = 4`**，按同一映射实践为
「已执行 5 步」，即 depth 5 —— 超出协议 §3 白纸黑字的「最多跑到 4 步（恰等于训练循环数）」。

`study_gpu.py` 的 sha 已绑进 `gate-frozen-20261118-binding.json`（G0 的实测记录），**本切片不改它**。
本文件改在 **1-based depth** 上操作：depth `d` 表示实际跑了 `d` 次层循环，块调用 `= num_layers * d`。
`MAX_DEPTH = 4` 因此字面等于「最多 4 步」，与协议一致。两者的差异由 `test_adaptive.py` 显式回归。

## 为什么路由位置要显式规定（审查意见 09:33Z）

若用「整段各步 gate 的最大值」来决定停深，再拿同一趟前向给**整段** NLL 打分，则早位置的读数
用到了它当时看不见的后续 token —— 后验路由，读数虚高。因此本文件强制：

- 路由只用**单个已可见位置**的 gate 值；
- `text` 题：路由位置 = **位置 0**（只见过第一个 token），对整段 NLL 打分 ⇒ 无泄漏；
- `fact` 题：路由位置 = **末位**（只见过完整 prompt，不含待预测的目标 token），对末位 target NLL 打分。

`routing_uses_future_tokens` 恒为 `False`，逐例落盘以便复核。
"""
import math

import study_gpu

# 与协议 §3 / config.json 对齐（此处只做常量映射，不新增可调项）
MIN_DEPTH = study_gpu.MIN_STOP_STEP + 1   # 协议「不早于 s=1 停」= 0-based step 1 = depth 2
MAX_DEPTH = study_gpu.MAX_STOP_STEP       # 协议「最多跑到 4 步」= depth 4（不是 5）

ROUTE_FIRST = "first_token"
ROUTE_LAST = "last_prompt_token"


def sigmoid(value):
    """数值稳定的 logistic；只用于把 gate logit 转成概率。"""
    value = float(value)
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def route_position(kind):
    """按题目类型给出路由位置策略。只接受本切片实际存在的两种类型。"""
    if kind == "text":
        return ROUTE_FIRST
    if kind == "fact":
        return ROUTE_LAST
    raise ValueError(f"unknown case kind: {kind!r}")


def route_index(kind, sequence_length):
    """把策略解析成具体位置下标；越界即报错而不是静默夹取。"""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    policy = route_position(kind)
    return 0 if policy == ROUTE_FIRST else sequence_length - 1


def adaptive_depth(route_gate_probs, threshold, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """S-gate 策略：从 min_depth 起，一旦该深度的 gate 概率 >= threshold 就停在那个深度。

    route_gate_probs[d - 1] = 跑到第 d 步（1-based depth d）时，**路由位置上**的 gate sigmoid 最大值。
    没有任何深度满足则跑满 max_depth。返回值是 1-based depth，可直接作为块调用倍数。
    """
    if not 1 <= min_depth <= max_depth:
        raise ValueError(f"bad depth window [{min_depth},{max_depth}]")
    if len(route_gate_probs) < max_depth:
        raise ValueError(f"need gate probs for {max_depth} depths, got {len(route_gate_probs)}")
    threshold = float(threshold)
    for depth in range(min_depth, max_depth + 1):
        if float(route_gate_probs[depth - 1]) >= threshold:
            return depth
    return max_depth


def depth_from_step_logits(step_gate_logits, threshold, step_index=0):
    """从**单个路由位置**的逐步 gate logit 求 depth；`step_index` 只用于文档化位置来源。"""
    probs = [sigmoid(value) for value in step_gate_logits]
    return adaptive_depth(probs, threshold)


def stop_step_from_gate_depth_value(step_gate_logits, threshold):
    """`study_gpu.stop_step_from_gate` 的 0-based 结果换算成实际执行步数（= depth）。

    仅用于在结果里并列报出「两种语义各自会停在哪」，便于复核分歧；本切片的路由不用它。
    """
    stop_step = study_gpu.stop_step_from_gate(step_gate_logits, threshold)
    return stop_step + 1, stop_step


def evaluate_thresholds(per_threshold_nll):
    """DEV 上按 NLL 选阈值（平局取更大 t = 更迟停），复用 study_gpu.choose_threshold。"""
    return study_gpu.choose_threshold(per_threshold_nll)


def pair_depths(depths):
    """把策略臂每例实际 depth 配成同预算的混合固定深度，复用 study_gpu.paired_fixed_assignment。

    该函数断言的窗口是 `[MIN_STOP_STEP, MAX_STOP_STEP] == [1, 4]`，正好也是本文件的 depth 窗口。
    """
    for depth in depths:
        if not isinstance(depth, int) or isinstance(depth, bool):
            raise ValueError(f"depths must be ints, got {depth!r}")
    return study_gpu.paired_fixed_assignment(list(depths))


def same_budget(strategy_nll, control_nll, config):
    """配对 Δ NLL（策略 − 对照，负 = 策略更好）与预登记判词。"""
    return study_gpu.same_budget_summary(strategy_nll, control_nll, config)


def static_claim_limits():
    """随结果落盘的诚实性声明，避免下游只读数字不读上下文。"""
    return {
        "routing_uses_future_tokens": False,
        "route_policy": {"text": ROUTE_FIRST, "fact": ROUTE_LAST},
        "depth_semantics": "1-based steps executed; block_calls == num_hidden_layers * depth",
        "depth_window": [MIN_DEPTH, MAX_DEPTH],
        "dev_selects_and_reports": True,
        "scientific_scope": "optimistic_upper_bound_not_generalization",
        "not_human_acceptance": True,
    }
