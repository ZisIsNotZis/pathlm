import math
import unittest

import torch

from parameter_reconciliation import Backbone
from sdpa_forward import forward, token_attention


class AttentionTest(unittest.TestCase):
    def test_packed_heads_and_rotary_match_explicit_attention(self):
        torch.manual_seed(4)
        projected = torch.randn(2, 5, 3 * 3 * 4, dtype=torch.float64)
        phase = torch.arange(5, dtype=torch.float64)[:, None] * torch.tensor([1.0, 0.01])
        cos = torch.cat([phase.cos()] * 2, dim=-1)[None, :, None, :]
        sin = torch.cat([phase.sin()] * 2, dim=-1)[None, :, None, :]
        actual = token_attention(projected, 3, cos, sin)

        transform = torch.zeros(5, 4, 4, dtype=torch.float64)
        for i in range(2):
            transform[:, i, i] = transform[:, i + 2, i + 2] = phase[:, i].cos()
            transform[:, i, i + 2] = -phase[:, i].sin()
            transform[:, i + 2, i] = phase[:, i].sin()

        def rotate(x):
            return torch.einsum("sij,bhsj->bhsi", transform, x)

        query, key, value = projected.reshape(2, 5, 3, 3, 4).permute(2, 0, 3, 1, 4)
        weights = (rotate(query) @ rotate(key).transpose(-1, -2) / math.sqrt(4)).softmax(dim=-1)
        expected = (weights @ value).transpose(1, 2).reshape(2, 5, 12)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_tiny_forward_respects_disabled_time_conditioning(self):
        model = Backbone({"vocab_size": 13, "hidden_dim": 12, "n_heads": 3,
                          "cond_dim": 8, "n_blocks": 2, "dropout": 0.1}).eval()
        ids = torch.tensor([[1, 3, 6, 7], [6, 7, 2, 1]])
        with torch.inference_mode():
            actual = forward(model, ids, torch.tensor([0.2, 4.0]), time_conditioning=False)
            zero = forward(model, ids, torch.zeros(2), time_conditioning=True)
        self.assertEqual(actual.shape, (2, 4, 13))
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual, zero, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
