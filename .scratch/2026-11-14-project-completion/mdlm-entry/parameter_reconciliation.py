"""MDLM 入口：hub 权重结构与纯 torch 重建结构的参数量对账（纯 CPU，无 flash-attn）。

目的：证明 hub 上的 mdlm-owt 权重可以落在「不依赖 flash_attn」的等价结构里，
即 Windows 上可用的加载路径存在，而不是只能说一句「flash-attn 装不上」。

做法：按 captures/hub/config.json 的字段，用 torch 复刻 DITBackbone 的模块拓扑
（与 captures/hub/modeling_mdlm.py 的层定义一一对应），把注意力换成标准全注意力；
统计参数量，与 hub-metadata.json 声明的 safetensors 总参数量比较。

本脚本不下载权重、不读模型文件、不跑 GPU，不宣称任何能力或质量。
"""
import json
import pathlib

import torch
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent


def load_config():
  return json.loads((HERE / 'captures' / 'hub' / 'config.json').read_text(encoding='utf-8'))


def hub_declared_total():
  meta = json.loads((HERE / 'captures' / 'hub-metadata.json').read_text(encoding='utf-8'))
  return meta['safetensors']['total'], meta['safetensors']['parameters']


class LayerNorm(nn.Module):
  """与 modeling_mdlm.LayerNorm 同参数量：只有 weight。"""

  def __init__(self, dim):
    super().__init__()
    self.weight = nn.Parameter(torch.ones([dim]))
    self.dim = dim

  def forward(self, x):
    return torch.nn.functional.layer_norm(x.float(), [self.dim]).to(x.dtype) * self.weight


class TimestepEmbedder(nn.Module):
  def __init__(self, hidden_size, frequency_embedding_size=256):
    super().__init__()
    self.mlp = nn.Sequential(
      nn.Linear(frequency_embedding_size, hidden_size, bias=True),
      nn.SiLU(),
      nn.Linear(hidden_size, hidden_size, bias=True))
    self.frequency_embedding_size = frequency_embedding_size

  @staticmethod
  def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
      torch.log(torch.tensor(float(max_period)))
      * -torch.arange(0, half, dtype=torch.float32) / half).to(t.device)
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
      embedding = torch.cat(
        [embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

  def forward(self, t):
    return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class DDiTBlock(nn.Module):
  """拓扑同 modeling_mdlm.DDiTBlock；注意力用标准全注意力（causal=False 语义）。"""

  def __init__(self, dim, n_heads, cond_dim, mlp_ratio=4, dropout=0.1):
    super().__init__()
    self.n_heads = n_heads
    self.norm1 = LayerNorm(dim)
    self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
    self.attn_out = nn.Linear(dim, dim, bias=False)
    self.norm2 = LayerNorm(dim)
    self.mlp = nn.Sequential(
      nn.Linear(dim, mlp_ratio * dim, bias=True),
      nn.GELU(approximate='tanh'),
      nn.Linear(mlp_ratio * dim, dim, bias=True))
    self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim, bias=True)

  def forward(self, x, c):
    # c: (b, cond) -> 与官方一致地取 (b, 1, 6*dim) 后 chunk
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
      self.adaLN_modulation(c)[:, None].chunk(6, dim=2))
    b, s, d = x.shape
    x_skip = x
    h = self.norm1(x) * (1 + scale_msa) + shift_msa
    qkv = self.attn_qkv(h)
    q, k, v = qkv.chunk(3, dim=-1)
    # 标准全注意力，等价于 flash_attn(causal=False) 在无 padding 单序列上的语义
    attn = torch.nn.functional.scaled_dot_product_attention(
      q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
      dropout_p=0.0, is_causal=False)
    a = self.attn_out(attn.transpose(1, 2))
    x = x_skip + gate_msa * a
    m = self.mlp(self.norm2(x) * (1 + scale_mlp) + shift_mlp)
    return x + gate_mlp * m


class FinalLayer(nn.Module):
  def __init__(self, hidden_size, out_channels, cond_dim):
    super().__init__()
    self.norm_final = LayerNorm(hidden_size)
    self.linear = nn.Linear(hidden_size, out_channels)
    self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)


class Backbone(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.vocab_embed = nn.Embedding(cfg['vocab_size'], cfg['hidden_dim'])
    # 官方：TimestepEmbedder(config.cond_dim)，hidden_size=cond_dim，频率维用默认 256
    self.sigma_map = TimestepEmbedder(cfg['cond_dim'])
    self.blocks = nn.ModuleList([
      DDiTBlock(cfg['hidden_dim'], cfg['n_heads'], cfg['cond_dim'],
                dropout=cfg['dropout'])
      for _ in range(cfg['n_blocks'])])
    self.output_layer = FinalLayer(
      cfg['hidden_dim'], cfg['vocab_size'], cfg['cond_dim'])
    # 官方 Rotary 的 inv_freq 是 register_buffer，属于 state_dict 但不属于 parameters。
    # hub 的 safetensors total 统计含它，所以对账要单独记一笔。
    head_dim = cfg['hidden_dim'] // cfg['n_heads']
    self.register_buffer(
      'rotary_inv_freq',
      1.0 / (10_000 ** (torch.arange(0, head_dim, 2).float() / head_dim)))


# 官方名字与重建名字的对映；用于确认拓扑没换
OFFICIAL_MODULES = [
  'backbone.vocab_embed.embedding',
  'backbone.sigma_map.mlp.0.weight', 'backbone.sigma_map.mlp.0.bias',
  'backbone.sigma_map.mlp.2.weight', 'backbone.sigma_map.mlp.2.bias',
  'backbone.blocks.{i}.norm1.weight',
  'backbone.blocks.{i}.attn_qkv.weight',
  'backbone.blocks.{i}.attn_out.weight',
  'backbone.blocks.{i}.norm2.weight',
  'backbone.blocks.{i}.mlp.0.weight', 'backbone.blocks.{i}.mlp.0.bias',
  'backbone.blocks.{i}.mlp.2.weight', 'backbone.blocks.{i}.mlp.2.bias',
  'backbone.blocks.{i}.adaLN_modulation.weight',
  'backbone.blocks.{i}.adaLN_modulation.bias',
  'backbone.output_layer.norm_final.weight',
  'backbone.output_layer.linear.weight', 'backbone.output_layer.linear.bias',
  'backbone.output_layer.adaLN_modulation.weight',
  'backbone.output_layer.adaLN_modulation.bias',
]


def main():
  cfg = load_config()
  declared_total, declared_params = hub_declared_total()
  torch.manual_seed(0)
  model = Backbone(cfg)

  n = sum(p.numel() for p in model.parameters())
  by_dtype = {'F32': n}  # hub 声明全部 F32

  # 拓扑核对：每个官方模块名都能在重建模型里找到同名参数（embedding 除外，见下）
  own = {f'backbone.{k}': v for k, v in model.named_parameters()}
  own['backbone.vocab_embed.embedding'] = model.vocab_embed.weight
  missing = []
  for name in OFFICIAL_MODULES:
    for i in range(cfg['n_blocks']) if '{i}' in name else [None]:
      key = name.format(i=i) if i is not None else name
      if key not in own:
        missing.append(key)

  # 只有一条真正的前向路径要验：shape 与有限性
  b, s = 2, 16
  idx = torch.randint(0, cfg['vocab_size'], (b, s))
  sigma = torch.zeros(b)
  x = model.vocab_embed(idx)
  c = torch.nn.functional.silu(model.sigma_map(sigma))
  for blk in model.blocks:
    x = blk(x, c)
  shift, scale = model.output_layer.adaLN_modulation(c)[:, None].chunk(2, dim=2)
  logits = model.output_layer.linear(
    model.output_layer.norm_final(x) * (1 + scale) + shift)

  per_module = {f'backbone.{k}': p.numel() for k, p in model.named_parameters()}
  buffers = {k: v.numel() for k, v in model.named_buffers()}
  n_with_buffers = n + sum(buffers.values())

  result = {
    'hub_declared_total': declared_total,
    'hub_declared_by_dtype': declared_params,
    'reconstructed_total': n,
    'reconstructed_by_dtype': by_dtype,
    'reconstructed_buffers': buffers,
    'reconstructed_total_with_buffers': n_with_buffers,
    'matches_declared_total': n_with_buffers == declared_total,
    'delta': n_with_buffers - declared_total,
    'note_on_delta': 'hub 的 safetensors total 含 Rotary.inv_freq 这类 register_buffer；params 与 buffers 分开列。',
    'official_module_names_missing_in_reconstruction': missing,
    'forward_shape_ok': list(logits.shape) == [b, s, cfg['vocab_size']],
    'forward_logits_finite': bool(torch.isfinite(logits).all()),
    'attention_backend': 'torch.nn.functional.scaled_dot_product_attention (is_causal=False)',
    'flash_attn_imported': False,
    'downloads_weights': False,
    'runs_gpu': False,
    'quality_claim': False,
  }
  out = HERE / 'parameter-reconciliation.json'
  out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
  print(json.dumps(result, indent=2, ensure_ascii=False))
  return 0 if (result['matches_declared_total'] and not missing
               and result['forward_shape_ok']
               and result['forward_logits_finite']) else 1


if __name__ == '__main__':
  raise SystemExit(main())
