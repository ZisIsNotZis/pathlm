import math
import unittest

import torch

from sample_mdlm import Sampler


class FixedDistributionSampler(Sampler):
    def model_output(self, tokens, sigma):
        log_probs = torch.tensor([math.log(0.25), math.log(0.75), -1e6])
        return log_probs.expand(*tokens.shape, -1)


class SamplingTransitionTest(unittest.TestCase):
    def setUp(self):
        self.sampler = FixedDistributionSampler(
            None, time_conditioning=False, mask_index=2, vocab_size=3,
        )

    def test_analytic_weights_match_absorbing_mask_step(self):
        tokens = torch.tensor([[2, 0, 1]])
        t, next_t = torch.tensor([[0.8]]), torch.tensor([[0.2]])
        sigma, _ = self.sampler.noise(t)
        next_sigma, _ = self.sampler.noise(next_t)
        dsigma = sigma - next_sigma
        score = self.sampler.get_score(tokens, sigma)
        actual = self.sampler._staggered_score(score, dsigma) * (
            self.sampler._transp_transition(tokens, dsigma)
        )
        # In log-linear masking, remaining-mask probability is next_t / t.
        expected = torch.tensor([[[0.1875, 0.5625, 0.25],
                                  [1.0, 0.0, 0.0],
                                  [0.0, 1.0, 0.0]]])
        torch.testing.assert_close(actual / actual.sum(-1, keepdim=True), expected)

    def test_terminal_step_preserves_existing_tokens_and_fills_mask(self):
        tokens = torch.tensor([[2, 0, 1, 2], [0, 2, 1, 2]])
        torch.manual_seed(18)
        result = self.sampler._denoiser_update(tokens, torch.full((2, 1), 1e-5))
        self.assertTrue((result != 2).all().item())
        self.assertTrue(torch.equal(result[tokens != 2], tokens[tokens != 2]))


if __name__ == "__main__":
    unittest.main()
