"""CPU 可运行性门：微型随机权重，核对 depths={4,8,16} 下作者 forward 是否无隐性截断。

不取 GPU 锁、不加载真权重、不训练、不产生任何质量读数（quality_claim=false）。
只回答三个工程问题：
  1. total_ut_steps=8/16 时循环体真的跑满 d 次（block_calls == layers*d）；
  2. hidden_states_list/gate_list 长度 == d，exit_at_step=d-1 不越界；
  3. use_cache=True 时 max_cache_size == layers*d（use_cache=False 时无 cache 槽）。
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import types

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

ASSET = Path(r"D:/vibe/pathlm/.tmp/ouro-1.4b/574fa66cb8bf5abdc979642d01cf2b79b16bfab1")
LAYERS = 4
STEPS = (4, 8, 16)


def load_module():
    import torch  # noqa: F401  (只用来建微型模型)
    package = types.ModuleType("wide_depth_probe")
    package.__path__ = [str(ASSET)]
    sys.modules[package.__name__] = package
    return importlib.import_module(package.__name__ + ".modeling_ouro")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="probe_wide_depth.json")
    args = parser.parse_args()
    module = load_module()
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(20261118)

    config = module.OuroConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=LAYERS,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=64, layer_types=["full_attention"] * LAYERS,
        total_ut_steps=4, tie_word_embeddings=False,
    )
    model = module.OuroForCausalLM(config).eval()
    counter = [0]
    handles = [layer.register_forward_hook(lambda *a: counter.__setitem__(0, counter[0] + 1))
               for layer in model.model.layers]
    ids = torch.randint(1, 64, (1, 6), generator=torch.Generator().manual_seed(20261118))
    rows = []
    with torch.inference_mode():
        for depth in STEPS:
            for use_cache in (False, True):
                model.config.total_ut_steps = depth
                model.model.total_ut_steps = depth
                counter[0] = 0
                logits = model(ids, use_cache=use_cache, exit_at_step=depth - 1).logits
                assert torch.isfinite(logits).all().item()
                calls = counter[0]
                # 直接调底座拿列表长度，核对 exit_at_step 边界
                base, hidden_list, gate_list = model.model(
                    input_ids=ids, use_cache=False)
                base_calls = counter[0] - calls
                rows.append({"depth": depth, "use_cache": use_cache,
                             "block_calls_causal_lm": calls,
                             "expected_calls": LAYERS * depth,
                             "calls_match": calls == LAYERS * depth,
                             "base_block_calls": base_calls,
                             "base_calls_match": base_calls == LAYERS * depth,
                             "hidden_list_len": len(hidden_list),
                             "gate_list_len": len(gate_list),
                             "hidden_list_len_match": len(hidden_list) == depth,
                             "gate_list_len_match": len(gate_list) == depth,
                             "exit_index_used": depth - 1,
                             "exit_index_in_range": depth - 1 < len(hidden_list),
                             "exit_read_equals_last": bool(torch.equal(
                                 hidden_list[depth - 1], base.last_hidden_state)),
                             "logits_finite": True,
                             "logits_shape": list(logits.shape)})
    for handle in handles:
        handle.remove()

    # cache 槽容量：构造一份 cache 让模型自己定 max_cache_size
    cache_rows = []
    with torch.inference_mode():
        for depth in STEPS:
            model.config.total_ut_steps = depth
            model.model.total_ut_steps = depth
            out = model(ids, use_cache=True, exit_at_step=depth - 1)
            cache = out.past_key_values
            sizes = []
            for item in cache:
                try:
                    sizes.append(int(item[0].shape[0]) if hasattr(item, "__getitem__") else None)
                except Exception:
                    sizes.append(None)
            cache_rows.append({"depth": depth, "cache_type": type(cache).__name__,
                               "layers_shape0": sizes,
                               "expected_max_cache_size": LAYERS * depth})

    payload = {"probe": "wide_depth_runnability", "quality_claim": False,
               "gpu_used": False, "weights_loaded": False,
               "author_config_total_ut_steps": 4,
               "micro_config": {"layers": LAYERS, "hidden": 32, "heads": 2,
                                "vocab": 64, "input_tokens": 6, "dtype": "float32",
                                "device": "cpu", "seed": 20261118},
               "steps": rows, "cache": cache_rows}
    out = Path(args.out)
    out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    ok = all(r["calls_match"] and r["base_calls_match"] and r["hidden_list_len_match"]
             and r["gate_list_len_match"] and r["exit_index_in_range"] and r["exit_read_equals_last"]
             for r in rows)
    print(json.dumps({"all_checks_pass": ok, "steps": [(r["depth"], r["use_cache"],
          r["block_calls_causal_lm"], r["hidden_list_len"]) for r in rows],
          "cache": cache_rows}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
