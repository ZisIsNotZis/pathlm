"""kuleshov-group/mdlm-owt 的 CPU 采样入口（analytic + subs 参数化）。

口径逐行复刻冻结源码：
  - 采样循环   captures/repo/diffusion.py:658-698  _sample
  - 参数化     captures/repo/diffusion.py:261-277  _subs_parameterization
  - 分数/转移  captures/repo/diffusion.py:721-798  get_score / _staggered_score
               / _analytic_update / _denoiser_update / _transp_transition
  - 噪声表     captures/repo/noise_schedule.py:126-144 LogLinearNoise(eps=1e-3)
  - 分类采样   captures/repo/diffusion.py:24-28  _sample_categorical

唯一的替换：注意力用 torch.nn.functional.scaled_dot_product_attention(is_causal=False)
替掉 flash_attn_varlen（见 sdpa_forward.py）。这是结构等价替换，不是数值等价证明。

环境事实：本 venv 没有 transformers / safetensors 包，所以权重加载走手工
safetensors 头解析 + mmap。

用法：
  python -X utf8 sample_mdlm.py --tiny --num-steps 4 --batch 2 --length 64 \
      --seed 0 --out tiny-4.json
  python -X utf8 sample_mdlm.py --weights weights/model.safetensors \
      --num-steps 128 --batch 4 --length 1024 --seed 0 --device cpu --out real.json

本脚本不宣称任何质量或能力结论；它只证明这条采样路径能跑、可复现。
"""
import argparse
import json
import mmap
import struct
import time

import torch

import parameter_reconciliation as pr
from sdpa_forward import forward as backbone_forward

NEG_INFINITY = -1000000.0  # diffusion.py: diffusion.neg_infinity
NOISE_EPS = 1e-3           # noise_schedule.LogLinearNoise.__init__ 默认值

DTYPE_MAP = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
}


# ---------------------------------------------------------------- 噪声表
class LogLinearNoise(torch.nn.Module):
  """noise_schedule.py:126-144 —— total_noise(t) = -log(1 - (1-eps) t)。"""

  def __init__(self, eps=NOISE_EPS):
    super().__init__()
    self.eps = eps

  def total_noise(self, t):
    return -torch.log1p(-(1 - self.eps) * t)

  def rate_noise(self, t):
    return (1 - self.eps) / (1 - (1 - self.eps) * t)

  def forward(self, t):
    return self.total_noise(t), self.rate_noise(t)


# ------------------------------------------------------- diffusion.py 小工具
def _sample_categorical(categorical_probs):
  """diffusion.py:24-28 —— Gumbel 化 argmax 采样。"""
  gumbel_norm = 1e-10 - (torch.rand_like(categorical_probs) + 1e-10).log()
  return (categorical_probs / gumbel_norm).argmax(dim=-1)


def _unsqueeze(x, reference):
  return x.view(*x.shape, *((1,) * (len(reference.shape) - len(x.shape))))


# ------------------------------------------------------------------ 采样器
class Sampler:
  """把 Diffusion 里与采样相关的那几条方法搬出来，参数显式化。"""

  def __init__(self, model, *, time_conditioning, mask_index, vocab_size):
    self.model = model
    self.time_conditioning = time_conditioning
    self.mask_index = mask_index
    self.vocab_size = vocab_size
    self.noise = LogLinearNoise()
    self.neg_infinity = NEG_INFINITY

  # --- diffusion.py:312-327 forward + 261-277 _subs_parameterization
  def model_output(self, x, sigma):
    sigma_1d = sigma.squeeze(-1) if sigma.ndim > 1 else sigma
    if not self.time_conditioning:
      sigma_1d = torch.zeros_like(sigma_1d)
    logits = backbone_forward(
      self.model, x, sigma_1d, time_conditioning=self.time_conditioning).clone()
    logits[:, :, self.mask_index] += self.neg_infinity
    logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    unmasked = x != self.mask_index
    logits[unmasked] = self.neg_infinity
    logits[unmasked, x[unmasked]] = 0
    return logits

  # --- diffusion.py:721-764 get_score（subs 分支）
  def get_score(self, x, sigma):
    model_output = self.model_output(x, sigma)
    log_k = -torch.log(torch.expm1(sigma)).squeeze(-1)

    masked_score = model_output + log_k[:, None, None]
    masked_score[:, :, self.mask_index] = 0

    unmasked_score = self.neg_infinity * torch.ones_like(model_output)
    unmasked_score = torch.scatter(
      unmasked_score, -1, x[..., None],
      torch.zeros_like(unmasked_score[..., :1]))
    unmasked_score[:, :, self.mask_index] = -(log_k[:, None] * torch.ones_like(x))

    masked_indices = (x == self.mask_index).to(model_output.dtype)[:, :, None]
    return (masked_score * masked_indices
            + unmasked_score * (1 - masked_indices)).exp()

  # --- diffusion.py:766-771 _staggered_score
  def _staggered_score(self, score, dsigma):
    score = score.clone()
    extra_const = (1 - dsigma.exp()) * score.sum(dim=-1)
    score *= dsigma.exp()[:, None]
    score[..., self.mask_index] += extra_const
    return score

  # --- diffusion.py:791-798 _transp_transition
  def _transp_transition(self, i, sigma):
    sigma = _unsqueeze(sigma, reference=i[..., None])
    edge = torch.exp(-sigma) * torch.nn.functional.one_hot(
      i, num_classes=self.vocab_size)
    edge += torch.where(i == self.mask_index,
                        1 - torch.exp(-sigma).squeeze(-1), 0)[..., None]
    return edge

  # --- diffusion.py:773-780 _analytic_update
  def _analytic_update(self, x, t, step_size):
    curr_sigma, _ = self.noise(t)
    next_sigma, _ = self.noise(t - step_size)
    dsigma = curr_sigma - next_sigma
    score = self.get_score(x, curr_sigma)
    stag_score = self._staggered_score(score, dsigma)
    probs = stag_score * self._transp_transition(x, dsigma)
    return _sample_categorical(probs)

  # --- diffusion.py:782-789 _denoiser_update
  def _denoiser_update(self, x, t):
    sigma, _ = self.noise(t)
    score = self.get_score(x, sigma)
    stag_score = self._staggered_score(score, sigma)
    probs = stag_score * self._transp_transition(x, sigma)
    probs[..., self.mask_index] = 0
    return _sample_categorical(probs)

  @torch.no_grad()
  def sample(self, batch, length, num_steps, eps=1e-5, record_mask_counts=False):
    """diffusion.py:658-698 _sample，sampler == 'analytic'。"""
    x = self.mask_index * torch.ones(batch, length, dtype=torch.int64)
    timesteps = torch.linspace(1, eps, num_steps + 1)
    dt = (1 - eps) / num_steps
    mask_counts = [int((x == self.mask_index).sum())]

    for i in range(num_steps):
      t = timesteps[i] * torch.ones(batch, 1)
      x = self._analytic_update(x, t, dt)
      if record_mask_counts:
        mask_counts.append(int((x == self.mask_index).sum()))

    t = timesteps[-1] * torch.ones(batch, 1)
    x = self._denoiser_update(x, t)
    if record_mask_counts:
      mask_counts.append(int((x == self.mask_index).sum()))
    return x, mask_counts


# ------------------------------------------------------------- 权重加载
def parse_safetensors_header(path):
  with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n).decode("utf-8"))
    return n + 8, header


def load_safetensors_into(model, path, verbose=True):
  """把 hub 的 'backbone.*' 权重装进 parameter_reconciliation.Backbone。

  renames 与 safetensors_loadcheck.py 保持同一套映射（vocab_embed.embedding、
  rotary_emb.inv_freq）。返回 (loaded, skipped) 名字清单。
  """
  hdr_bytes, header = parse_safetensors_header(path)
  header.pop("__metadata__", None)
  renames = {
    'backbone.vocab_embed.embedding': 'vocab_embed.weight',
    'backbone.rotary_emb.inv_freq': 'rotary_inv_freq',
  }
  target = dict(model.state_dict())
  missing = sorted(set(target) - {renames.get(k, k[9:] if k.startswith('backbone.') else k)
                                  for k in header})
  if missing:
    raise RuntimeError(f"权重缺键：{missing}")

  loaded = []
  with open(path, "rb") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
      with torch.no_grad():
        for key, info in header.items():
          name = renames.get(key, key[9:] if key.startswith('backbone.') else key)
          tensor = target[name]
          if tuple(info["shape"]) != tuple(tensor.shape):
            raise RuntimeError(
              f"形状不符 {key}: 权重 {info['shape']} vs 模型 {list(tensor.shape)}")
          beg, end = info["data_offsets"]
          raw = bytearray(mm[hdr_bytes + beg:hdr_bytes + end])
          value = torch.frombuffer(raw, dtype=DTYPE_MAP[info["dtype"]])
          tensor.copy_(value.reshape(info["shape"]).to(tensor.dtype))
          loaded.append(key)
    finally:
      mm.close()
  if verbose:
    print(f"[weights] loaded {len(loaded)} tensors from {path}")
  return loaded


# -------------------------------------------------------------------- CLI
def tiny_config(vocab_size=64, hidden_dim=24, n_heads=3, cond_dim=8, n_blocks=2):
  return {"vocab_size": vocab_size, "hidden_dim": hidden_dim, "n_heads": n_heads,
          "cond_dim": cond_dim, "n_blocks": n_blocks, "dropout": 0.1}


def main(argv=None):
  ap = argparse.ArgumentParser(description="MDLM analytic sampler (CPU, torch SDPA)")
  ap.add_argument("--weights", default=None, help="model.safetensors 路径")
  ap.add_argument("--tiny", action="store_true", help="随机小拓扑，不需要权重")
  ap.add_argument("--num-steps", type=int, default=4)
  ap.add_argument("--batch", type=int, default=2)
  ap.add_argument("--length", type=int, default=64)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--eps", type=float, default=1e-5)
  ap.add_argument("--out", default=None)
  args = ap.parse_args(argv)

  if args.device != "cpu":
    print(f"[warn] --device={args.device}: 本脚本只在 CPU 上被验证过")

  torch.manual_seed(args.seed)
  if args.tiny:
    cfg = tiny_config()
    model = pr.Backbone(cfg)
    loaded = 0
    time_conditioning = False
  else:
    if not args.weights:
      ap.error("需要 --weights 或 --tiny")
    cfg = pr.load_config()
    model = pr.Backbone(cfg)
    loaded = len(load_safetensors_into(model, args.weights))
    time_conditioning = bool(cfg.get("time_conditioning", False))

  model.eval().to(args.device)
  vocab_size = int(cfg["vocab_size"])
  mask_index = vocab_size - 1  # tokenizer.vocab_size；mask 是追加的最后一维

  sampler = Sampler(model, time_conditioning=time_conditioning,
                    mask_index=mask_index, vocab_size=vocab_size)

  torch.manual_seed(args.seed)
  started = time.time()
  tokens, mask_counts = sampler.sample(
    args.batch, args.length, args.num_steps, eps=args.eps,
    record_mask_counts=True)
  seconds = time.time() - started

  ids = tokens.tolist()
  in_vocab = bool(((tokens >= 0) & (tokens < vocab_size)).all())
  monotone = all(b <= a for a, b in zip(mask_counts, mask_counts[1:]))

  record = {
    "script": "sample_mdlm.py",
    "model_source": "tiny-random" if args.tiny else args.weights,
    "weights_loaded_tensors": loaded,
    "config": cfg,
    "time_conditioning": time_conditioning,
    "mask_index": mask_index,
    "vocab_size": vocab_size,
    "parameterization": "subs",
    "sampler": "analytic",
    "noise": {"type": "loglinear", "eps": NOISE_EPS},
    "attention": "torch.nn.functional.scaled_dot_product_attention(is_causal=False)",
    "flash_attn_imported": False,
    "gpu_used": args.device != "cpu",
    "num_steps": args.num_steps,
    "batch": args.batch,
    "length": args.length,
    "seed": args.seed,
    "eps": args.eps,
    "seconds": round(seconds, 3),
    "mask_counts_per_step": mask_counts,
    "mask_counts_monotone_nonincreasing": monotone,
    "final_mask_count": mask_counts[-1],
    "outputs_in_vocab_range": in_vocab,
    "token_ids": ids,
    "quality_claim": False,
    "note": "模型自测，不是真人验收；这是结构/可复现证据，不是质量结论。",
  }

  text = json.dumps(record, indent=2, ensure_ascii=False)
  if args.out:
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
      f.write(text + "\n")
    print(f"[out] {args.out}")
  print(f"[steps={args.num_steps} b={args.batch} l={args.length} seed={args.seed}] "
        f"mask {mask_counts[0]} -> {mask_counts[-1]} monotone={monotone} "
        f"in_vocab={in_vocab} {seconds:.2f}s")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
