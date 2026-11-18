"""用 20261114 已落盘的质量调用实测耗时，线性拟合每 token 成本随 depth 的变化，
外推 depths={4,8,16} 在本协议样本量下的墙钟。纯标准库、只读旧结果。

拟合用“质量调用”而非暖计时：质量调用是 batch1、100~129 token、完整前缀无 cache，
与 8/16 质量臂同构；暖计时含固定 launch 开销按 64 token 摊，斜率会偏低。
"""
import collections
import json
from pathlib import Path

ROOT = Path(r"D:/vibe/pathlm")
RESULT = ROOT / "axes/2-depth/2.1.3-repeating/experiments/20261114-ouro-fixed-depth/results.json"
data = json.loads(RESULT.read_text(encoding="utf-8"))

# 实测：各 (split, kind, depth) 的单次前向秒数均值与 token 数
per_token = collections.defaultdict(list)
for split in ("dev", "test"):
    for kind in ("text", "facts"):
        for row in data[kind][split]:
            for depth, arm in row["arms"].items():
                per_token[(kind, int(depth))].append(arm["seconds"] / arm["input_tokens"])

fit = {}
print("== 每 token 秒（质量调用实测均值）==")
for kind in ("text", "facts"):
    means = {d: sum(v) / len(v) for (k, d), v in per_token.items() if k == kind}
    print(kind, {d: round(means[d] * 1e6, 3) for d in sorted(means)}, "(microseconds/token)")
    ds = sorted(means)
    n = len(ds)
    sx = sum(ds)
    sy = sum(means[d] for d in ds)
    sxx = sum(d * d for d in ds)
    sxy = sum(d * means[d] for d in ds)
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    intercept = (sy - slope * sx) / n
    fit[kind] = {"slope_s_per_token_per_depth": slope, "intercept_s_per_token": intercept,
                 "observed_mean_s_per_token": {str(d): means[d] for d in ds}}
    print("  fit: per_token = %.12f + %.12f * depth" % (intercept, slope))
    for d in ds:
        pred = intercept + slope * d
        print("  depth %d: pred %.3f us/token, observed %.3f, resid %+.2f%%"
              % (d, pred * 1e6, means[d] * 1e6, (pred - means[d]) / means[d] * 100))

# 本协议样本：沿用 20261114 口径
SAMPLE = {"dev_text": ("text", 8, 129), "test_text": ("text", 16, 129),
          "dev_facts": ("facts", 24, 100), "test_facts": ("facts", 48, 100)}
TARGET = (4, 8, 16)
plan = {}
print("\n== depths={4,8,16} 墙钟外推（仅前向，不含加载）==")
for depth in TARGET:
    total = 0.0
    rows = {}
    for name, (kind, count, tokens) in SAMPLE.items():
        pt = fit[kind]["intercept_s_per_token"] + fit[kind]["slope_s_per_token_per_depth"] * depth
        seconds = count * tokens * pt
        rows[name] = {"cases": count, "tokens": tokens, "seconds": seconds,
                      "per_case_seconds": seconds / count}
        total += seconds
    plan[depth] = {"rows": rows, "forward_seconds_total": total}
    print(" depth %2d: %s 合计 %.1f s" % (depth, "  ".join(
        "%s=%.1fs" % (k, v["seconds"]) for k, v in rows.items()), total))

# 加载/准备开销：20261114 整段 30.344s，减去质量前向与暖计时
measured_quality = 0.0
for split in ("dev", "test"):
    for kind in ("text", "facts"):
        for row in data[kind][split]:
            for arm in row["arms"].values():
                measured_quality += arm["seconds"]
warm = sum(r["seconds"] for r in data["warm_latency"])
equiv = data["equivalence_gate"]["four_then_first"]["seconds"] + data["equivalence_gate"]["true_one"]["seconds"]
overhead = data["elapsed_seconds"] - measured_quality - warm - equiv
print("\n== 开销分解（20261114 实测）==")
print(" 质量前向 %.2fs  暖计时 %.2fs  等价门 %.2fs  ⇒ 加载/准备/落盘 %.2fs"
      % (measured_quality, warm, equiv, overhead))
print(" 整段 %.2fs" % data["elapsed_seconds"])
for depth in TARGET:
    est = plan[depth]["forward_seconds_total"] + overhead
    print(" depth %2d: 前向 %.1fs + 开销 %.1fs = 预计整段 %.1fs" % (
        depth, plan[depth]["forward_seconds_total"], overhead, est))
all_three = sum(plan[d]["forward_seconds_total"] for d in TARGET) + overhead
print(" 三臂同一次运行合计 ≈ %.1f s" % all_three)

payload = {"source": "axes/2-depth/2.1.3-repeating/experiments/20261114-ouro-fixed-depth/results.json",
           "source_elapsed_seconds": data["elapsed_seconds"],
           "fit": fit, "plan": {str(k): v for k, v in plan.items()},
           "overhead_seconds": overhead, "three_arm_total_estimate_seconds": all_three,
           "sample": {k: {"kind": v[0], "cases": v[1], "tokens": v[2]} for k, v in SAMPLE.items()}}
out = Path(__file__).with_name("cost-extrapolation.json")
out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
print("\nwrote", out)
