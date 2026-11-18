"""4 seed × 匹配 8/64 步小对照的编排器：只循环 seed，不含任何数值逻辑。

设计要点（见 PREREG-MATCHED-8-64-20261118.md）：
  - 每个 seed 是一个**独立子进程**的 `sample_text.py` CLI 调用，与基线 seed=0 同形态；
    不在同一进程里重复调 sample_text.main()，因为 main() 会在 sm.backbone_forward 上
    套计数层——同进程多次调用会让计数层重叠加倍，前向次数就不可信了。
  - 除 --seed 外参数全同：--length 128 --batch 1 --threads 1 --num-steps 8,64。
  - 输出 matched-8-64-s<seed>.json，**不覆盖**任何既有文件（存在则拒绝运行）。
  - 纯 CPU；无 GPU、无锁、无网络、无安装。

用法：
  python -X utf8 -u run_matched_8_64.py [--seeds 101,102,103,104]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

SEEDS_DEFAULT = "101,102,103,104"
BASE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(BASE, "weights", "model.safetensors")


def sha256_file(path):
  h = hashlib.sha256()
  n = 0
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
      n += len(chunk)
  return h.hexdigest(), n


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--seeds", default=SEEDS_DEFAULT)
  args = ap.parse_args(argv)
  seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

  script = os.path.join(BASE, "sample_text.py")
  script_sha, script_bytes = sha256_file(script)
  w_sha, w_bytes = sha256_file(WEIGHTS)
  print(f"[frozen] sample_text.py {script_bytes} B {script_sha}", flush=True)
  print(f"[frozen] weights {w_bytes} B {w_sha}", flush=True)

  outcomes = []
  for seed in seeds:
    out_name = f"matched-8-64-s{seed}.json"
    out_path = os.path.join(BASE, out_name)
    if os.path.exists(out_path):
      print(f"[refuse] {out_name} 已存在：不覆盖既有读数，跳过该 seed", flush=True)
      outcomes.append({"seed": seed, "out": out_name, "returncode": None,
                       "skipped": "output_already_exists"})
      continue
    cmd = [sys.executable, "-X", "utf8", "-u", script,
           "--weights", WEIGHTS,
           "--num-steps", "8,64",
           "--length", "128",
           "--batch", "1",
           "--threads", "1",
           "--seed", str(seed),
           "--out", out_path]
    print(f"[run] seed={seed} -> {out_name}", flush=True)
    rc = subprocess.run(cmd, cwd=BASE).returncode
    got = {"seed": seed, "out": out_name, "returncode": rc}
    if rc == 0 and os.path.exists(out_path):
      b = open(out_path, "rb").read()
      rec = json.loads(b.decode("utf-8"))
      got["bytes"] = len(b)
      got["sha256"] = hashlib.sha256(b).hexdigest()
      got["weights_sha256_ok"] = (rec.get("weights_sha256") == w_sha)
      got["tiers"] = [r["num_steps"] for r in rec.get("results", [])]
      got["fwd"] = [r["forward_calls_measured"] for r in rec.get("results", [])]
      got["seconds"] = [r["seconds"] for r in rec.get("results", [])]
    print(f"[done] seed={seed} rc={rc} {got}", flush=True)
    outcomes.append(got)

  print("\n=== 汇总 ===", flush=True)
  for o in outcomes:
    print(json.dumps(o, ensure_ascii=False), flush=True)
  bad = [o for o in outcomes if o.get("returncode") != 0]
  print(f"\n失败/跳过: {len(bad)}/{len(outcomes)}", flush=True)
  return 0 if not bad else 1


if __name__ == "__main__":
  raise SystemExit(main())
