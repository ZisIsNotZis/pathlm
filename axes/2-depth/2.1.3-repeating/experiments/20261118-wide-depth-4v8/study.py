"""超训练循环数（4 vs 8）判读的纯标准库统计与样本构造；不 import torch。

与 20261114-ouro-fixed-depth/study.py 分开，因为本协议是新的 depths 集合 = 新的干预臂，
不能改旧实验的任何已落盘读数。数据口径与旧实验逐字一致（同一 enwik8 偏移、同一随机事实模板），
以便 depth=4 在同次运行内充当锚点。
"""
import hashlib
import math
import random

COLORS = ("red", "blue", "green", "gold")
ANSWERS = COLORS + ("unknown",)


def read_text_segment(stream, offset, read_bytes, tokenizer_encode, target_tokens):
    stream.seek(offset)
    raw = stream.read(read_bytes)
    text = raw.decode("utf-8", errors="replace")
    ids = tokenizer_encode(text)[: target_tokens + 1]
    if len(ids) != target_tokens + 1:
        raise ValueError(f"segment at {offset} gave {len(ids)} tokens")
    return {"offset": offset, "read_sha256": hashlib.sha256(raw).hexdigest(), "input_ids": ids}


def make_cases(seed, supported, missing, split):
    """与 20261114 study.make_cases 逐字同构：5 个随机 tag、4 条记录、颜色严格轮转。"""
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


def paired_summary(values, seed, replicates):
    """样本均值配对 bootstrap；不把单个 token 当独立统计单位。

    退化输入（全部 Δ 完全相等）必须显式报出：此时 bootstrap 宽度恒为 0，会伪造“显著”。
    """
    if not values:
        raise ValueError("Empty paired sample")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite paired reading")
    rng = random.Random(seed)
    n = len(values)
    boot = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(replicates))
    return {"n": n, "mean": sum(values) / n,
            "ci95": [boot[int(.025 * replicates)], boot[min(replicates - 1, int(.975 * replicates))]],
            "improved_fraction": sum(v < -1e-6 for v in values) / n,
            "harmed_fraction": sum(v > 1e-6 for v in values) / n,
            "tie_fraction": sum(abs(v) <= 1e-6 for v in values) / n,
            "degenerate_all_equal": len(set(values)) == 1,
            "tiny_sample": n < 12}


def wilson(successes, count):
    if count <= 0:
        raise ValueError("Empty binomial sample")
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [center - radius, center + radius]


def mcnemar_exact(rescued, broken):
    """精确二项双尾 p；rescued=8 对 4 错，broken=4 对 8 错。"""
    total = rescued + broken
    if total == 0:
        return 1.0
    k = min(rescued, broken)
    tail = sum(math.comb(total, i) for i in range(k + 1)) / (2 ** total)
    return min(1.0, 2 * tail)


def classify_saturation(ci95, mean, marginal_threshold, degenerate=False):
    """预登记分类；ci 是配对 Δ = NLL(deep) - NLL(anchor)，负 = 更深更好。

    degenerate=True（所有 Δ 完全相等）时 bootstrap 区间无信息，不得判方向。
    """
    if degenerate:
        return "degenerate_undecidable"
    low, high = ci95
    if high < 0:
        if abs(mean) >= marginal_threshold:
            return "continues_to_pay"
        return "improves_but_marginal"
    if low > 0:
        return "reversed"
    return "indistinguishable"


def summarize(text_rows, fact_rows, config):
    """只用本协议 depths（8 - 4）。text_rows/fact_rows 各自含 arms[str(depth)]。"""
    shallow, deep = config["depths"]
    depth_key = f"{deep}_minus_{shallow}"
    summary = {"text": {}, "facts": {}}
    for split, rows in text_rows.items():
        if not rows:
            continue
        deltas = [r["arms"][str(deep)]["nll_per_token"] - r["arms"][str(shallow)]["nll_per_token"]
                  for r in rows]
        block = paired_summary(deltas, config["bootstrap_seed"], config["bootstrap_replicates"])
        block["verdict"] = classify_saturation(block["ci95"], block["mean"],
                                               config["marginal_nats_per_token"],
                                               block["degenerate_all_equal"])
        block["mean_nll"] = {str(d): sum(r["arms"][str(d)]["nll_per_token"] for r in rows) / len(rows)
                              for d in config["depths"]}
        summary["text"][split] = {depth_key: block}
    for split, rows in fact_rows.items():
        if not rows:
            continue
        known = [r for r in rows if r["supported"]]
        missing = [r for r in rows if not r["supported"]]
        out = {"n_supported": len(known), "n_missing": len(missing), str(shallow): {}, str(deep): {}}
        for depth in config["depths"]:
            correct = sum(r["arms"][str(depth)]["correct"] for r in known)
            out[str(depth)] = {
                "supported_accuracy": correct / len(known) if known else None,
                "supported_wilson95": wilson(correct, len(known)) if known else None,
                "unknown_refusal_accuracy": (sum(r["arms"][str(depth)]["correct"] for r in missing)
                                             / len(missing)) if missing else None}
        if known:
            deltas = [r["arms"][str(deep)]["target_absolute_nll"]
                      - r["arms"][str(shallow)]["target_absolute_nll"] for r in known]
            block = paired_summary(deltas, config["bootstrap_seed"], config["bootstrap_replicates"])
            block["verdict"] = classify_saturation(block["ci95"], block["mean"],
                                                   config["marginal_nats_per_token"],
                                                   block["degenerate_all_equal"])
            rescued = sum((not r["arms"][str(shallow)]["correct"])
                          and r["arms"][str(deep)]["correct"] for r in known)
            broken = sum(r["arms"][str(shallow)]["correct"]
                         and (not r["arms"][str(deep)]["correct"]) for r in known)
            block["flips"] = {"rescued": rescued, "broken": broken, "n": len(known), "changed": rescued + broken,
                              "mcnemar_exact_p": mcnemar_exact(rescued, broken),
                              "alpha": config["mcnemar_alpha"]}
            out["target_nll_" + depth_key] = block
        summary["facts"][split] = out
    return summary


def anchor_reproduced(current_nll, old_nll, tolerance):
    """depth=4 同次运行必须复现旧实验 anchor；不复现就必须判无效而非继续解释 8。"""
    if set(current_nll) != set(old_nll):
        missing = sorted(set(old_nll) - set(current_nll))[:5]
        extra = sorted(set(current_nll) - set(old_nll))[:5]
        return {"pass": False, "reason": "case id set differs from old anchor",
                "missing_ids": missing, "extra_ids": extra}
    diffs = {k: abs(current_nll[k] - old_nll[k]) for k in current_nll}
    worst = max(diffs, key=diffs.get) if diffs else None
    max_abs = diffs[worst] if diffs else float("inf")
    mean_abs = sum(diffs.values()) / len(diffs) if diffs else float("inf")
    passed = max_abs <= tolerance["max_abs_nats"] and mean_abs <= tolerance["mean_abs_nats"]
    return {"pass": passed, "max_abs": max_abs, "worst_case": worst, "mean_abs": mean_abs,
            "tolerance": tolerance, "n_cases": len(diffs)}
