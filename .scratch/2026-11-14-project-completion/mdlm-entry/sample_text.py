"""真实权重 + 可读文本采样：两档 num_steps、同权重、原始 token id + 解码文本。

为什么是**新文件**：gpu-authorization-draft.json 的 contract_sha256 绑了 7 个文件，
其中 sample_mdlm.py 哈希 b2f05905… 不可改。本文件只 import 它，不改它一个字节。

复用了什么（均来自 sample_mdlm.py，逐行复刻 diffusion.py 的冻结实现）：
  Sampler.model_output / get_score / _analytic_update / _denoiser_update
  load_safetensors_into / LogLinearNoise / NEG_INFINITY
本文件**自己写**的部分：
  1) 采样循环（照抄 sample() 的 658-698 口径，但逐步快照 x 以做 POST-UNMASK 校验）
  2) 前向次数**实测计数**（运行时给 sample_mdlm.backbone_forward 套一层计数器，不改文件）
  3) gpt2 byte-level BPE 的 id→文本解码（只用 vocab.json，纯 python，不装 transformers）
  4) 重复/退化指标

解码口径：GPT-2 vocab.json 的 key 是 bytes_to_unicode(b) 后的串，逐 token 逆映射回字节、
整条序列拼接后 utf-8 解码 ⇒ 这是**无损**还原（不是近似）；仅当 token 把某个多字节字符
从中间切开时，整串解码仍然正确，因为拼接后才解码。异常只在最后残留不完整字节时出现。

本脚本运行后产出的任何文本都**不是质量结论**：模型自测，不是真人验收。

用法：
  python -X utf8 sample_text.py --tiny --num-steps 4 --length 64 --batch 1 --out t.json
  python -X utf8 sample_text.py --weights weights/model.safetensors \
      --num-steps 8,64 --length 256 --batch 1 --seed 0 --repeats 2 --out sample-text.json
"""
import argparse
import hashlib
import json
import os
import time

# CPU 限载：OpenMP/MKL 等 BLAS 线程数只有在 import torch 之前写进环境才生效。
# 只在本进程没有显式指定时给默认值，不覆盖外部已有设置；运行时的真正开关是
# main() 里的 torch.set_num_threads(args.threads)。
_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS")
for _v in _THREAD_ENV_VARS:
  os.environ.setdefault(_v, "1")

import torch

import parameter_reconciliation as pr
import sample_mdlm as sm

MASK_INDEX = 50257  # 由 cfg['vocab_size']-1 推出，运行时再断言一次


# ---------------------------------------------------------------- 前向计数
class _Counter:
  def __init__(self):
    self.n = 0
    self.real = None


_counter = _Counter()


def _counting_forward(*a, **kw):
  _counter.n += 1
  return _counter.real(*a, **kw)


# ------------------------------------------------- gpt2 byte-level 解码（纯 python）
def _bytes_to_unicode():
  """GPT-2 官方 bytes_to_unicode()，逐字复刻（transformers 的 tokenization_gpt2.py）。"""
  bs = (list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1)))
  cs = bs[:]
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  return dict(zip(bs, (chr(c) for c in cs)))


class Gpt2Vocab:
  """只用 vocab.json：id -> token 串 -> 原字节。"""

  def __init__(self, vocab_path):
    with open(vocab_path, encoding="utf-8") as f:
      self.token_to_id = json.load(f)
    self.n_vocab = len(self.token_to_id)
    self.id_to_token = {v: k for k, v in self.token_to_id.items()}
    if len(self.id_to_token) != self.n_vocab:
      raise RuntimeError("vocab.json 的 id 不是一一映射，拒绝继续")
    self.byte_encoder = _bytes_to_unicode()
    self.byte_decoder = {c: b for b, c in self.byte_encoder.items()}

  def token_bytes(self, token):
    return bytes(self.byte_decoder[c] for c in token)

  def decode(self, ids):
    """整条序列拼接字节后一次 utf-8 解码 ⇒ 无损。

    返回 (text, exact)：exact=False 表示拼接后仍有不完整字节序列（此时才是有损）。
    """
    buf = bytearray()
    unknown = []
    for i in ids:
      tok = self.id_to_token.get(int(i))
      if tok is None:
        unknown.append(int(i))
        continue
      buf += self.token_bytes(tok)
    exact = True
    try:
      text = bytes(buf).decode("utf-8")
    except UnicodeDecodeError:
      text = bytes(buf).decode("utf-8", errors="replace")
      exact = False
    return text, exact, unknown


# ------------------------------------------------------------ 重复/退化指标
def repetition_metrics(ids):
  n = len(ids)
  out = {"length": n, "distinct_ids": len(set(ids))}
  for k in (1, 2, 3):
    grams = [tuple(ids[i:i + k]) for i in range(n - k + 1)]
    out[f"distinct_{k}_ratio"] = (round(len(set(grams)) / len(grams), 4) if grams else None)

  # 最长重复子串（token 级，O(n^2)，L<=1024 够用）
  best = 0
  for i in range(n):
    for j in range(i + 1, n):
      k = 0
      while j + k < n and ids[i + k] == ids[j + k]:
        k += 1
      if k > best:
        best = k
      if best >= n - j:
        break
  out["longest_repeat_tokens"] = best

  # 最长同 token 连续run
  run = 1
  best_run = 1
  for a, b in zip(ids, ids[1:]):
    run = run + 1 if a == b else 1
    best_run = max(best_run, run)
  out["longest_identical_run"] = best_run if n else 0

  # 高频三元组 top5
  from collections import Counter
  tri = Counter(tuple(ids[i:i + 3]) for i in range(n - 2))
  out["top_trigrams"] = [[list(g), c] for g, c in tri.most_common(5)]
  return out


# ---------------------------------------------------------------- 采样主循环
def run_once(sampler, *, batch, length, num_steps, eps, seed, track_steps=False):
  """照抄 sample_mdlm.Sampler.sample 的口径，但逐步快照 x 以做 POST-UNMASK 校验。

  返回 dict：token 快照、mask 计数、POST-UNMASK 违例、实际前向次数、墙钟。
  """
  mask_index = sampler.mask_index
  torch.manual_seed(seed)
  x = mask_index * torch.ones(batch, length, dtype=torch.int64)
  timesteps = torch.linspace(1, eps, num_steps + 1)
  dt = (1 - eps) / num_steps

  _counter.n = 0
  started = time.time()
  cpu_started = time.process_time()
  mask_counts = [int((x == mask_index).sum())]
  snapshots = [x.tolist()] if track_steps else []
  unmask_order = []  # 每步新 unmask 的位置（每 batch 行）
  post_unmask_violations = []

  def step(next_x, label):
    nonlocal x
    prev = x
    x = next_x
    mask_counts.append(int((x == mask_index).sum()))
    if track_steps:
      snapshots.append(x.tolist())
    newly = []
    for r in range(batch):
      added = [c for c in range(length)
               if prev[r, c] == mask_index and x[r, c] != mask_index]
      if added:
        newly.append({"row": r, "count": len(added)})
        unmask_order.append({"step": label, "row": r, "positions": added})
      # 已 unmask 的位置必须逐位保持
      for c in range(length):
        if prev[r, c] != mask_index and x[r, c] != prev[r, c]:
          post_unmask_violations.append(
            {"step": label, "row": r, "col": c,
             "before": int(prev[r, c]), "after": int(x[r, c])})

  for i in range(num_steps):
    t = timesteps[i] * torch.ones(batch, 1)
    step(sampler._analytic_update(x, t, dt), f"analytic_{i}")

  t = timesteps[-1] * torch.ones(batch, 1)
  step(sampler._denoiser_update(x, t), "denoiser_final")

  return {
    "token_ids": x.tolist(),
    "snapshots": snapshots,
    "mask_counts_per_step": mask_counts,
    "mask_counts_monotone_nonincreasing": all(
      b <= a for a, b in zip(mask_counts, mask_counts[1:])),
    "final_mask_count": mask_counts[-1],
    "unmask_events": unmask_order,
    "post_unmask_violations": post_unmask_violations,
    "forward_calls_measured": _counter.n,
    "forward_calls_expected": num_steps + 1,
    "seconds": round(time.time() - started, 3),
    "cpu_seconds": round(time.process_time() - cpu_started, 3),
  }


# -------------------------------------------------------------------- CLI
def main(argv=None):
  ap = argparse.ArgumentParser(description="MDLM 真实权重两档采样 + 可读文本")
  ap.add_argument("--weights", default=None)
  ap.add_argument("--tiny", action="store_true")
  ap.add_argument("--num-steps", default="8,64", help="逗号分隔，如 8,64")
  ap.add_argument("--batch", type=int, default=1)
  ap.add_argument("--length", type=int, default=256)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--eps", type=float, default=1e-5)
  ap.add_argument("--repeats", type=int, default=1,
                  help=">1 时同档同 seed 再跑一次逐位比对")
  ap.add_argument("--threads", type=int, default=1,
                  help="CPU 线程上限；默认 1 以遵守 CPU 限载")
  ap.add_argument("--vocab-json", default="captures/gpt2/vocab.json")
  ap.add_argument("--out", default=None)
  args = ap.parse_args(argv)

  tiers = [int(s) for s in args.num_steps.split(",") if s.strip()]
  device = "cpu"

  # 线程封顶必须在任何张量运算之前生效。
  torch.set_num_threads(args.threads)
  try:
    torch.set_num_interop_threads(args.threads)
  except RuntimeError:
    pass  # interop 线程池只能在并行工作开始前设定一次；已初始化就沿用

  torch.manual_seed(args.seed)
  if args.tiny:
    cfg = sm.tiny_config()
    model = pr.Backbone(cfg)
    loaded = 0
    time_conditioning = False
    weights_sha = None
    weights_bytes = None
  else:
    if not args.weights:
      ap.error("需要 --weights 或 --tiny")
    cfg = pr.load_config()
    model = pr.Backbone(cfg)
    loaded = len(sm.load_safetensors_into(model, args.weights))
    time_conditioning = bool(cfg.get("time_conditioning", False))
    h = hashlib.sha256()
    total = 0
    with open(args.weights, "rb") as f:
      for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
        total += len(chunk)
    weights_sha = h.hexdigest()
    weights_bytes = total

  model.eval()
  vocab_size = int(cfg["vocab_size"])
  mask_index = vocab_size - 1

  sampler = sm.Sampler(model, time_conditioning=time_conditioning,
                       mask_index=mask_index, vocab_size=vocab_size)

  # 运行时套计数层（不改 sample_mdlm.py 字节）
  _counter.real = sm.backbone_forward
  sm.backbone_forward = _counting_forward

  vocab = Gpt2Vocab(args.vocab_json)
  tokenizer_matches = (vocab.n_vocab == mask_index)
  if not tokenizer_matches:
    if args.tiny:
      print(f"[warn] tiny 模型 vocab_size={vocab_size} 与 gpt2 tokenizer "
            f"{vocab.n_vocab} 不配套；tiny 只验代码路径，解码结果不具语义")
    else:
      raise RuntimeError(
        f"tokenizer vocab={vocab.n_vocab} != mask_index={mask_index}，"
        f"模型与 tokenizer 不配套，拒绝继续")

  results = []
  started_all = time.time()
  cpu_started_all = time.process_time()
  for tier in tiers:
    rec = run_once(sampler, batch=args.batch, length=args.length,
                   num_steps=tier, eps=args.eps, seed=args.seed,
                   track_steps=True)
    texts = []
    for row in rec["token_ids"]:
      text, exact, unknown = vocab.decode(row)
      texts.append({"text": text, "byte_exact": exact, "unknown_ids": unknown})
    rec["decoded"] = texts
    rec["repetition"] = [repetition_metrics(row) for row in rec["token_ids"]]
    rec["outputs_in_tokenizer_vocab"] = bool(
      all(0 <= t < vocab.n_vocab for row in rec["token_ids"] for t in row))
    rec["num_steps"] = tier

    if args.repeats > 1:
      again = run_once(sampler, batch=args.batch, length=args.length,
                       num_steps=tier, eps=args.eps, seed=args.seed,
                       track_steps=False)
      rec["reproducibility"] = {
        "same_seed_reruns": args.repeats - 1,
        "bitwise_identical": again["token_ids"] == rec["token_ids"],
        "rerun_forward_calls_measured": again["forward_calls_measured"],
      }
    results.append(rec)

  sm.backbone_forward = _counter.real
  wall = round(time.time() - started_all, 3)

  record = {
    "script": "sample_text.py",
    "relationship_to_frozen_file": (
      "新文件；sample_mdlm.py 字节未改（契约 7 文件之一）。采样循环为本文件复制，"
      "数值算子全部调用 sample_mdlm.Sampler 的原方法。"),
    "model_source": "tiny-random" if args.tiny else args.weights,
    "weights_loaded_tensors": loaded,
    "weights_bytes": weights_bytes,
    "weights_sha256": weights_sha,
    "config": cfg,
    "time_conditioning": time_conditioning,
    "mask_index": mask_index,
    "vocab_size": vocab_size,
    "parameterization": "subs",
    "sampler": "analytic",
    "noise": {"type": "loglinear", "eps": sm.NOISE_EPS},
    "attention": "torch.nn.functional.scaled_dot_product_attention(is_causal=False)",
    "flash_attn_imported": False,
    "gpu_used": False,
    "device_used_by_this_run": device,
    "torch_version": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "tokenizer": {
      "source": "gpt2 (vocab.json only, byte-level BPE, 纯 python 逆映射)",
      "vocab_json": args.vocab_json,
      "n_vocab": vocab.n_vocab,
      "matches_model_vocab": tokenizer_matches,
      "note_if_unmatched": (
        None if tokenizer_matches else
        "tiny 模型 vocab 与 gpt2 tokenizer 不配套：本记录中的文本不具语义，只验代码路径"),
      "decode_is_lossless": "拼接字节后 utf-8 解码；byte_exact=False 才是有损",
      "transformers_imported": False,
    },
    "batch": args.batch,
    "length": args.length,
    "seed": args.seed,
    "eps": args.eps,
    "tiers": tiers,
    "wall_seconds_total": wall,
    "process_cpu_seconds_total": round(time.process_time() - cpu_started_all, 3),
    "thread_control": {
      "requested_threads": args.threads,
      "torch_num_threads": torch.get_num_threads(),
      "torch_num_interop_threads": torch.get_num_interop_threads(),
      "env": {k: os.environ.get(k) for k in _THREAD_ENV_VARS},
      "note": ("/proc 级 CPU 时间用 time.process_time()；env 在 import torch 前写入，"
               "运行时用 torch.set_num_threads 兜底"),
    },
    "results": results,
    "quality_claim": False,
    "self_score_used_as_quality": False,
    "not_human_acceptance": True,
    "note": ("模型自测，不是真人验收。文本仅用于人工可读性与退化观察；"
             "本记录不含任何质量/能力结论。"),
  }

  text = json.dumps(record, indent=2, ensure_ascii=False)
  if args.out:
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
      f.write(text + "\n")
    print(f"[out] {args.out}")
  for rec in results:
    print(f"[tier={rec['num_steps']:>4d}] fwd={rec['forward_calls_measured']} "
          f"mask {rec['mask_counts_per_step'][0]}->{rec['final_mask_count']} "
          f"monotone={rec['mask_counts_monotone_nonincreasing']} "
          f"post_unmask_violations={len(rec['post_unmask_violations'])} "
          f"{rec['seconds']}s wall / {rec['cpu_seconds']}s cpu")
    for t in rec["decoded"]:
      print("  " + repr(t["text"][:300]))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
