"""从 matched-8-64-s<seed>.json 生成盲化件、密钥和重复代理表。

只读取与排版，不做任何数值计算以外的改动：正文逐字节保留（含替换字符）。
按 PREREG §4：每组内随机定 A/B 档位，随机种子写入密钥文件。

用法：python -X utf8 -u make_blind_8_64.py
"""
import hashlib
import json
import os
import random

BASE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [101, 102, 103, 104]
RNG_SEED = 20261118


def sha(b):
  return hashlib.sha256(b).hexdigest()


def load(seed):
  p = os.path.join(BASE, f"matched-8-64-s{seed}.json")
  b = open(p, "rb").read()
  return p, b, json.loads(b.decode("utf-8"))


def main():
  rng = random.Random(RNG_SEED)
  blind_parts = [
    "# 盲化样本：L128 / B1 / 线程1 / 同 seed 匹配两档步数",
    "",
    "四组 P1–P4。每组两个样本 A 与 B，来自**同一 seed**、仅步数不同。",
    "哪一档是 A 见 `_blind-key.json`（请先别打开）。",
    "",
    "评判时只看四组内部 A 与 B 哪个更可读/更像自然英文；两档好坏均可，不确定就写“不确定”。",
    "",
    "文本**未做任何清洗**：个别位置可见替换字符（U+FFFD），那是模型吐出的字节本身不合法 utf-8，",
    "属被观察现象，不是我转写时的损坏。",
    "",
  ]
  key = {"rng_seed": RNG_SEED, "groups": {}}
  rows = []

  for si, seed in enumerate(SEEDS, 1):
    path, raw, rec = load(seed)
    by_steps = {r["num_steps"]: r for r in rec["results"]}
    if sorted(by_steps) != [8, 64]:
      raise SystemExit(f"seed {seed} 档位不符: {sorted(by_steps)}")
    tiers = [8, 64]
    rng.shuffle(tiers)
    label = {tiers[0]: "A", tiers[1]: "B"}
    group = f"P{si}"
    blind_parts.append(f"## {group}")
    blind_parts.append("")
    for t in tiers:
      lab = label[t]
      text = by_steps[t]["decoded"][0]["text"]
      blind_parts.append(f"### {group}-{lab}")
      blind_parts.append("")
      blind_parts.append("```")
      blind_parts.append(text)
      blind_parts.append("```")
      blind_parts.append("")
    key["groups"][group] = {
      "seed": seed,
      "A": {"num_steps": [t for t in tiers if label[t] == "A"][0]},
      "B": {"num_steps": [t for t in tiers if label[t] == "B"][0]},
      "source_file": os.path.basename(path),
      "source_sha256": sha(raw),
      "source_bytes": len(raw),
    }
    for t in (8, 64):
      r = by_steps[t]
      rep = r["repetition"][0]
      rows.append({
        "group": group, "arm": label[t], "seed": seed, "num_steps": t,
        "fwd": r["forward_calls_measured"],
        "fwd_expected": r["forward_calls_expected"],
        "wall_s": r["seconds"], "cpu_s": r["cpu_seconds"],
        "chars": len(r["decoded"][0]["text"]),
        "byte_exact": r["decoded"][0]["byte_exact"],
        "unknown_ids": len(r["decoded"][0]["unknown_ids"]),
        "distinct_1": rep["distinct_1_ratio"],
        "distinct_2": rep["distinct_2_ratio"],
        "distinct_3": rep["distinct_3_ratio"],
        "longest_repeat_tokens": rep["longest_repeat_tokens"],
        "longest_identical_run": rep["longest_identical_run"],
      })

  blind = "\n".join(blind_parts) + "\n"
  bp = os.path.join(BASE, "BLIND-matched-8-64-20261118.md")
  with open(bp, "w", encoding="utf-8", newline="\n") as f:
    f.write(blind)
  kp = os.path.join(BASE, "_blind-key.json")
  with open(kp, "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(key, indent=2, ensure_ascii=False) + "\n")

  # 盲化自查：正文里不能出现步数/seed 字样
  for bad in ("num_steps", "64 步", "8 步", "101", "102", "103", "104"):
    if bad in blind:
      raise SystemExit(f"盲化件泄露了 {bad!r}")

  print(f"[blind] {bp} {len(blind.encode('utf-8'))} B {sha(blind.encode('utf-8'))}")
  kb = open(kp, "rb").read()
  print(f"[key]   {kp} {len(kb)} B {sha(kb)}")

  print("\n| 组 | 臂 | seed | 步数 | fwd | 墙钟s | cpu s | 字符 | byte_exact | distinct_1 | distinct_2 | distinct_3 | longest_repeat | longest_run |")
  print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
  for r in rows:
    print("| {group} | {arm} | {seed} | {num_steps} | {fwd} | {wall_s} | {cpu_s} | {chars} | {byte_exact} | {distinct_1} | {distinct_2} | {distinct_3} | {longest_repeat_tokens} | {longest_identical_run} |".format(**r))

  print("\n=== 配对方向（distinct_3 越小越重复；longest_repeat 越大越重复）===")
  by_seed = {}
  for r in rows:
    by_seed.setdefault(r["seed"], {})[r["num_steps"]] = r
  for seed in SEEDS:
    a, b = by_seed[seed][8], by_seed[seed][64]
    d1 = "64更重复" if b["distinct_3"] < a["distinct_3"] else ("8更重复" if b["distinct_3"] > a["distinct_3"] else "相等")
    d2 = "64更长重复" if b["longest_repeat_tokens"] > a["longest_repeat_tokens"] else ("8更长重复" if b["longest_repeat_tokens"] < a["longest_repeat_tokens"] else "相等")
    print(f"seed {seed}: distinct_3 8={a['distinct_3']} 64={b['distinct_3']} -> {d1}; "
          f"longest_repeat 8={a['longest_repeat_tokens']} 64={b['longest_repeat_tokens']} -> {d2}; "
          f"longest_run 8={a['longest_identical_run']} 64={b['longest_identical_run']}")
  print("\nfwd 全部 == 步数+1:", all(r["fwd"] == r["fwd_expected"] for r in rows))
  print("byte_exact 不全为 true 的条目:", [(r["seed"], r["num_steps"]) for r in rows if not r["byte_exact"]])
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
