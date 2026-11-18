"""MDLM 入口前置硬门（全 CPU）。对应 ASSIGNMENT.md 的 D2 + D3。

五道门：
  G1 结构门      参数量 / 张量名 / 形状与 config.json 对齐
  G2 前向门      全 mask 输入能跑通，logits 形状 = (B, L, vocab)，全 finite
  G3 确定性门    同 seed 同输入两次采样逐位相等（PREREG §0.2 的自校验门）
  G4 SDPA 后端门 记录实际可见的后端开关状态（CPU 上只算记录）
  G5 time_conditioning:false 门  sigma 被置零，否则「扫 num_steps」的解释是错的

两种模式：
  --tiny              随机小拓扑（不需要权重），门 1 只作拓扑自洽，不算权重结构证明
  --weights <path>    真权重（需下载完成），门 1 才包含 tensor 名/形状/元素总数

  --smoke-out <path>  额外写 D3 的 cpu-smoke.json（num_steps∈{2,4}, B=2, L=64）

本脚本不宣称任何质量或能力结论。
"""
import argparse
import hashlib
import json
import time

import torch

import parameter_reconciliation as pr
from safetensors_loadcheck import EXPECT_BYTES, EXPECT_ELEMENTS, EXPECT_SHA256
from sample_mdlm import Sampler, load_safetensors_into, parse_safetensors_header
from sdpa_forward import forward as backbone_forward

def sha256_of(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
      h.update(chunk)
  return h.hexdigest()


def gate_structure(cfg, weights_path):
  """G1：参数总量 169,627,250（含 rotary_inv_freq buffer）与张量名/形状。"""
  torch.manual_seed(0)
  model = pr.Backbone(cfg)
  params = sum(p.numel() for p in model.parameters())
  buffers = {k: v.numel() for k, v in model.named_buffers()}
  total = params + sum(buffers.values())

  out = {
    "reconstructed_parameters": params,
    "reconstructed_buffers": buffers,
    "reconstructed_total": total,
    "weights_checked": False,
  }
  if weights_path is None:
    out["verdict"] = "TOPOLOGY_ONLY"
    out["note"] = "无权重：只证明拓扑自洽，不是权重结构证明"
    return out, model

  header_bytes = EXPECT_BYTES
  import os
  actual_bytes = os.path.getsize(weights_path)
  digest = sha256_of(weights_path)
  out["weights_checked"] = True
  out["weights_path"] = weights_path
  out["weights_bytes"] = actual_bytes
  out["weights_bytes_expected"] = header_bytes
  out["weights_sha256"] = digest
  out["weights_sha256_expected"] = EXPECT_SHA256
  out["weights_sha256_matches"] = digest == EXPECT_SHA256

  _, header = parse_safetensors_header(weights_path)
  header.pop("__metadata__", None)
  renames = {
    'backbone.vocab_embed.embedding': 'vocab_embed.weight',
    'backbone.rotary_emb.inv_freq': 'rotary_inv_freq',
  }

  def mapname(k):
    return renames.get(k, k[len('backbone.'):] if k.startswith('backbone.') else k)

  ref = model.state_dict()
  file_names = {mapname(k): k for k in header}
  missing = sorted(set(ref) - set(file_names))
  unexpected = sorted(k for k in header if mapname(k) not in ref)
  shape_mismatch = [
    {"weights": k, "shape_weights": info["shape"],
     "shape_model": list(ref[mapname(k)].shape)}
    for k, info in header.items()
    if mapname(k) in ref and tuple(info["shape"]) != tuple(ref[mapname(k)].shape)]
  elems = 0
  for info in header.values():
    n = 1
    for d in info["shape"]:
      n *= d
    elems += n
  out["n_weight_tensors"] = len(header)
  out["elements_total"] = elems
  out["elements_expected"] = EXPECT_ELEMENTS
  out["missing_in_weights"] = missing
  out["unexpected_in_weights"] = unexpected
  out["shape_mismatches"] = shape_mismatch
  ok = (out["weights_sha256_matches"] and elems == EXPECT_ELEMENTS
        and not missing and not unexpected and not shape_mismatch
        and actual_bytes == header_bytes)
  out["verdict"] = "PASS" if ok else "FAIL"
  return out, model


def gate_forward(model, cfg, batch=2, length=16):
  """G2：全 mask 输入前向能跑通，logits (B,L,vocab) 全 finite。"""
  vocab = int(cfg["vocab_size"])
  mask_index = vocab - 1
  ids = torch.full((batch, length), mask_index, dtype=torch.int64)
  sigma = torch.zeros(batch)
  with torch.no_grad():
    logits = backbone_forward(model, ids, sigma,
                              time_conditioning=bool(cfg.get("time_conditioning", False)))
  return {
    "verdict": "PASS" if (tuple(logits.shape) == (batch, length, vocab)
                          and bool(torch.isfinite(logits).all())) else "FAIL",
    "input": f"all-mask (B={batch}, L={length}, mask_index={mask_index})",
    "logits_shape": list(logits.shape),
    "expected_shape": [batch, length, vocab],
    "logits_all_finite": bool(torch.isfinite(logits).all()),
  }


def gate_determinism(make_sampler, *, num_steps, batch, length, seed):
  """G3：同 seed 两次采样逐位相等；同时校前向 logits 逐位相等。"""
  runs = []
  for _ in range(2):
    torch.manual_seed(seed)
    sampler = make_sampler()
    tokens, mask_counts = sampler.sample(batch, length, num_steps, record_mask_counts=True)
    runs.append((tokens, mask_counts))
  same = bool(torch.equal(runs[0][0], runs[1][0]))

  torch.manual_seed(seed)
  model = make_sampler().model
  vocab = model.output_layer.linear.out_features
  ids = torch.full((1, 8), vocab - 1, dtype=torch.int64)
  with torch.no_grad():
    a = backbone_forward(model, ids, torch.zeros(1), time_conditioning=False).clone()
    b = backbone_forward(model, ids, torch.zeros(1), time_conditioning=False).clone()
  return {
    "verdict": "PASS" if (same and torch.equal(a, b)) else "FAIL",
    "sample_bitwise_equal_across_two_runs": same,
    "forward_bitwise_equal_across_two_calls": bool(torch.equal(a, b)),
    "num_steps": num_steps,
    "seed": seed,
    "note": "PREREG-CANDIDATES §0.2 的自校验门；不过则实验作废",
  }


def gate_sdpa_backend():
  """G4：记录 SDPA 后端开关。CPU 上只算记录，不算验证 GPU 后端。"""
  info = {
    "torch_version": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
  }
  for name in ["flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled"]:
    fn = getattr(torch.backends.cuda, name, None)
    info[name] = bool(fn()) if callable(fn) else None
  info["device_used_by_this_gate"] = "cpu"
  info["verdict"] = "RECORDED_CPU_ONLY"
  info["does_not_prove"] = "GPU 上的 flash / mem-efficient 后端实际选中路径"
  return info


def gate_time_conditioning(make_sampler):
  """G5：time_conditioning=false 时 sigma 被置零，不同 sigma 必须逐位同结果。"""
  sampler = make_sampler()
  vocab = sampler.vocab_size
  ids = torch.tensor([[1, 3, 5, 7], [2, 4, 6, 8]][:2]) % max(vocab - 1, 1)
  with torch.no_grad():
    low = sampler.model_output(ids, torch.full((2, 1), 0.1)).clone()
    high = sampler.model_output(ids, torch.full((2, 1), 9.0)).clone()
  return {
    "verdict": "PASS" if torch.equal(low, high) else "FAIL",
    "time_conditioning_flag": sampler.time_conditioning,
    "sigma_zeroed": bool(not sampler.time_conditioning),
    "outputs_identical_for_sigma_0p1_and_9p0": bool(torch.equal(low, high)),
    "note": "time_conditioning:false ⇒ 扫 num_steps 才是对采样步数的解释，而非隐式条件化",
  }


def run_smoke(make_sampler, vocab_size, mask_index, *, batch=2, length=64,
              steps_list=(2, 4), seed=0):
  """D3 cpu-smoke.json。"""
  rows = []
  all_ok = True
  for steps in steps_list:
    torch.manual_seed(seed)
    sampler = make_sampler()
    started = time.time()
    tokens, mask_counts = sampler.sample(batch, length, steps, record_mask_counts=True)
    seconds = time.time() - started

    torch.manual_seed(seed)
    tokens2, _ = make_sampler().sample(batch, length, steps)
    repeat = bool(torch.equal(tokens, tokens2))

    monotone = all(b <= a for a, b in zip(mask_counts, mask_counts[1:]))
    in_vocab = bool(((tokens >= 0) & (tokens < vocab_size)).all())
    no_mask_left = bool(not (tokens == mask_index).any())
    ok = monotone and in_vocab and repeat and seconds > 0
    all_ok = all_ok and ok
    rows.append({
      "num_steps": steps,
      "batch": batch,
      "length": length,
      "seed": seed,
      "mask_counts_per_step": mask_counts,
      "mask_counts_monotone_nonincreasing": monotone,
      "final_mask_count": mask_counts[-1],
      "no_mask_token_in_output": no_mask_left,
      "outputs_in_vocab_range": in_vocab,
      "same_seed_repeat_bitwise_equal": repeat,
      "seconds": round(seconds, 3),
      "verdict": "PASS" if ok else "FAIL",
    })
  return {
    "script": "health_mdlm.py --smoke",
    "gate": "D3 CPU 冒烟",
    "verdict": "PASS" if all_ok else "FAIL",
    "cpu_only": True,
    "gpu_used": False,
    "quality_claim": False,
    "claim": "CPU 结构证据：采样循环走完、mask 数单调下降、输出在词表内、同 seed 可复现。",
    "does_not_prove": ["任何生成质量", "GPU 后端或墙钟性能", "真权重下的数值行为（tiny 模式下）"],
    "runs": rows,
  }


def main(argv=None):
  ap = argparse.ArgumentParser(description="MDLM 前置硬门（CPU）")
  ap.add_argument("--tiny", action="store_true")
  ap.add_argument("--weights", default=None)
  ap.add_argument("--out", default=None, help="health-mdlm.json 路径")
  ap.add_argument("--smoke-out", default=None, help="cpu-smoke.json 路径")
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args(argv)

  if not args.tiny and not args.weights:
    ap.error("需要 --tiny 或 --weights")

  if args.tiny:
    cfg = {"vocab_size": 64, "hidden_dim": 24, "n_heads": 3, "cond_dim": 8,
           "n_blocks": 2, "dropout": 0.1, "time_conditioning": False}
  else:
    cfg = pr.load_config()

  torch.manual_seed(args.seed)
  g1, model = gate_structure(cfg, args.weights if not args.tiny else None)
  loaded_tensors = 0
  if not args.tiny:
    model.eval()
    loaded_tensors = len(load_safetensors_into(model, args.weights))
  model.eval()

  vocab_size = int(cfg["vocab_size"])
  mask_index = vocab_size - 1
  time_conditioning = bool(cfg.get("time_conditioning", False))

  def make_sampler():
    return Sampler(model, time_conditioning=time_conditioning,
                   mask_index=mask_index, vocab_size=vocab_size)

  record = {
    "script": "health_mdlm.py",
    "mode": "tiny-random" if args.tiny else "real-weights",
    "weights_loaded_tensors": loaded_tensors,
    "config": cfg,
    "cpu_only": True,
    "gpu_used": False,
    "quality_claim": False,
    "flash_attn_imported": False,
    "gates": {
      "G1_structure": g1,
      "G2_forward": gate_forward(model, cfg),
      "G3_determinism": gate_determinism(make_sampler, num_steps=4, batch=2, length=16, seed=args.seed),
      "G4_sdpa_backend": gate_sdpa_backend(),
      "G5_time_conditioning": gate_time_conditioning(make_sampler),
    },
  }

  hard_fails = [name for name, g in record["gates"].items() if g.get("verdict") == "FAIL"]
  record["verdict"] = "PASS" if not hard_fails else "FAIL"
  record["hard_fails"] = hard_fails
  record["note"] = "模型自测，不是真人验收。G4 在 CPU 上只记录，不等于验证 GPU 后端。"

  text = json.dumps(record, indent=2, ensure_ascii=False)
  if args.out:
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
      f.write(text + "\n")
    print(f"[out] {args.out}")
  print(json.dumps({k: v.get("verdict") for k, v in record["gates"].items()},
                   ensure_ascii=False, indent=2))
  print(f"overall={record['verdict']} hard_fails={hard_fails}")

  if args.smoke_out:
    smoke = run_smoke(make_sampler, vocab_size, mask_index, seed=args.seed)
    smoke["mode"] = record["mode"]
    with open(args.smoke_out, "w", encoding="utf-8", newline="\n") as f:
      f.write(json.dumps(smoke, indent=2, ensure_ascii=False) + "\n")
    print(f"[out] {args.smoke_out} verdict={smoke['verdict']}")
    if smoke["verdict"] != "PASS":
      record["verdict"] = "FAIL"

  return 0 if record["verdict"] == "PASS" else 1


if __name__ == "__main__":
  raise SystemExit(main())
