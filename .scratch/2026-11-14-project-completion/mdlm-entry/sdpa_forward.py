"""Evaluation forward for the fixed MDLM checkpoint, using PyTorch SDPA.

The parameter topology is shared with parameter_reconciliation. This forward
preserves the captured author's packed head layout and rotates Q/K only.
"""

import torch
from torch.nn import functional as F


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def token_attention(projected, n_heads, cos, sin):
    batch, length, width = projected.shape
    packed = projected.reshape(batch, length, 3, n_heads, width // (3 * n_heads))
    query, key, value = packed.unbind(dim=2)
    query = query * cos + rotate_half(query) * sin
    key = key * cos + rotate_half(key) * sin
    result = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        dropout_p=0.0,
        is_causal=False,
    )
    return result.transpose(1, 2).reshape(batch, length, width // 3)


def forward(model, token_ids, sigma, *, time_conditioning):
    """Return raw logits for unpadded token sequences in evaluation mode."""
    if model.training:
        raise ValueError("Call model.eval() before using the inference forward.")
    if not time_conditioning:
        sigma = torch.zeros_like(sigma)
    x = model.vocab_embed(token_ids)
    condition = F.silu(model.sigma_map(sigma))
    positions = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
    angles = torch.outer(positions, model.rotary_inv_freq.float())
    angles = torch.cat((angles, angles), dim=-1)
    cos = angles.cos()[None, :, None, :].to(x.dtype)
    sin = angles.sin()[None, :, None, :].to(x.dtype)

    for block in model.blocks:
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            block.adaLN_modulation(condition)[:, None].chunk(6, dim=-1)
        )
        projected = block.attn_qkv(block.norm1(x) * (1 + scale_attn) + shift_attn)
        attended = token_attention(projected, block.n_heads, cos, sin)
        x = x + gate_attn * block.attn_out(attended)
        x = x + gate_mlp * block.mlp(block.norm2(x) * (1 + scale_mlp) + shift_mlp)

    final = model.output_layer
    shift, scale = final.adaLN_modulation(condition)[:, None].chunk(2, dim=-1)
    return final.linear(final.norm_final(x) * (1 + scale) + shift)
