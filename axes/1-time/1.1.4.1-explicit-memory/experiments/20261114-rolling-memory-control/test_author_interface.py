"""原作者OPT小随机模型验证适配接线，不加载checkpoint，不代表质量。"""
from pathlib import Path
import sys
import unittest
import torch
from rolling import Adapter, digest

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / ".scratch/2026-11-14-project-completion/memory-runtime"))
from opt_adapter import load_opt
from transformers import OPTConfig


class AuthorInterface(unittest.TestCase):
    def test_same_segment_schedule_and_query_reference(self):
        torch.manual_seed(41)
        module, proof = load_opt()
        self.assertTrue(proof["retained_nodes_identical"])
        cfg = OPTConfig(vocab_size=64, hidden_size=16, word_embed_proj_dim=16,
                        ffn_dim=32, num_hidden_layers=1, num_attention_heads=2,
                        max_position_embeddings=128, dropout=0., attention_dropout=0.,
                        summary_length=3, accumulate_summary=False,
                        segment_gradient_checkpointing=False)
        model = module.OPTAutoCompressorModel(cfg).eval()
        model.requires_grad_(False)
        adapter = Adapter(model, summary_length=3)
        chunks = [[4, 5, 6], [7, 8, 9]]
        with torch.inference_mode():
            native = model(torch.tensor([sum(chunks, [])]), segment_lengths=3,
                           output_softprompt=True, use_cache=False, return_dict=True)
            expected = native.softprompt.clone()
            del native
        state = adapter.reset("tiny")
        for ids in chunks:
            state, audit = adapter.ingest(ids, state)
            self.assertEqual(audit["old_storages_alive"], 0)
        self.assertTrue(torch.equal(state.summary, expected))
        before = digest(state.summary)
        actual = adapter.score([10, 11], [[12], [13]], state)
        with torch.inference_mode():
            native = model(torch.tensor([[10, 11, 12]]), softprompt=expected,
                           output_softprompt=False, use_cache=False, return_dict=True)
            expected_score = torch.log_softmax(native.logits[0, 1].float(), -1)[12].item()
        self.assertAlmostEqual(actual["log_scores"][0], expected_score, places=6)
        self.assertEqual(before, digest(state.summary))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main()
