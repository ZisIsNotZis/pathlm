"""CPU 控制流门：'算满再挑读出' vs '真在第 s 步停' 是否数值等价、块调用/缓存槽各差多少。

纯 CPU、微型随机权重、无权重文件、无 CUDA、不开锁。只回答代码执行语义，
不产生任何质量/科学结论。
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ASSET = Path("D:/vibe/pathlm/.tmp/ouro-1.4b/574fa66cb8bf5abdc979642d01cf2b79b16bfab1")
import types

# 与 experiments/20261114-ouro-fixed-depth/run.py:100-103 同样的做法：把 asset 目录
# 伪装成一个包，让 modeling_ouro.py 里的相对 import 能解析。
PKG = "probe_ouro_assets"
_pkg = types.ModuleType(PKG)
_pkg.__path__ = [str(ASSET)]
sys.modules[PKG] = _pkg

import importlib  # noqa: E402

importlib.invalidate_caches()
cfgmod = importlib.import_module(PKG + ".configuration_ouro")
modmod = importlib.import_module(PKG + ".modeling_ouro")
OuroConfig = cfgmod.OuroConfig
OuroForCausalLM = modmod.OuroForCausalLM
UniversalTransformerCache = modmod.UniversalTransformerCache


def make_config(steps):
    return OuroConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, head_dim=16,
        max_position_embeddings=128, hidden_act="silu", rms_norm_eps=1e-6,
        rope_theta=10000.0, tie_word_embeddings=False, attention_dropout=0.0,
        use_cache=False, use_sliding_window=False,
        layer_types=["full_attention"] * 4, total_ut_steps=steps,
        early_exit_threshold=1.0, torch_dtype="float32",
    )


def count_blocks(model, counter):
    handles = [layer.register_forward_hook(lambda *a: counter.__setitem__(0, counter[0] + 1))
               for layer in model.model.layers]
    return handles


def kv_stats(past):
    if past is None:
        return {"slots_filled": 0, "elements": 0, "bytes_fp32": 0}
    filled = sum(1 for k in past.key_cache if k is not None)
    elements = sum(int(k.numel()) for k in past.key_cache if k is not None)
    return {"slots_filled": filled, "slots_capacity": len(past.key_cache),
            "max_cache_size": past.max_cache_size, "elements": elements,
            "bytes_fp32": elements * 4}


def run_full_then_select(model, ids, depth, read_step):
    """原生路径：循环跑满 depth，只从 hidden_states_list[read_step] 读出。"""
    model.config.total_ut_steps = depth
    model.model.total_ut_steps = depth
    out = model(ids, use_cache=False, exit_at_step=read_step)
    return out.logits, out.past_key_values


def run_true_stop(model, ids, stop_step):
    """真正在第 stop_step 步后停：与 modeling_ouro.py:585-617 的循环同构，
    只是把 range 换成 range(stop_step + 1) 并取出该步 hidden。
    这一段是复制品，必须由下面的等价断言证明它与原生路径一致。"""
    cfg = model.config
    core = model.model
    input_ids = ids
    inputs_embeds = core.embed_tokens(input_ids)                      # :536
    cache_position = torch.arange(0, inputs_embeds.shape[1], device=inputs_embeds.device)  # :551-559
    position_ids = cache_position.unsqueeze(0)                        # :561-562
    from transformers.masking_utils import create_causal_mask
    mask = {"full_attention": create_causal_mask(config=cfg, input_embeds=inputs_embeds,
                                                attention_mask=None, cache_position=cache_position,
                                                past_key_values=None, position_ids=position_ids)}  # :565-583
    hidden = inputs_embeds                                             # :585
    position_embeddings = core.rotary_emb(hidden, position_ids)        # :588
    for current_ut in range(stop_step + 1):                            # :592 唯一改动
        for layer in core.layers[: cfg.num_hidden_layers]:             # :593
            hidden = layer(hidden, attention_mask=mask[layer.attention_type],
                           position_ids=position_ids, past_key_value=None, use_cache=False,
                           cache_position=cache_position,
                           position_embeddings=position_embeddings, current_ut=current_ut)
        hidden = core.norm(hidden)                                     # :606 每步内部都归一，下一步吃归一后的值
    logits = model.lm_head(hidden)                                     # :779/806 同构
    return logits, None


def main():
    torch.manual_seed(20261118)
    torch.set_num_threads(1)
    ids = torch.tensor([[7, 11, 13, 17, 19, 23]], dtype=torch.long)
    results = {"device": "cpu", "dtype": "float32", "python": sys.version.split()[0],
               "torch": torch.__version__, "platform": platform.platform(),
               "modeling_ouro_sha256": hashlib.sha256((ASSET / "modeling_ouro.py").read_bytes()).hexdigest(),
               "config": {"num_hidden_layers": 4, "hidden_size": 64, "total_ut_steps_max": 4,
                          "note": "微型随机权重，仅测控制流"},
               "arms": {}, "equivalence": {}, "cache": {}}
    model = OuroForCausalLM(make_config(4)).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    counter = [0]
    handles = count_blocks(model, counter)
    with torch.inference_mode():
        for depth in (1, 2, 4):
            for read in (0, depth - 1):
                counter[0] = 0
                tick = time.perf_counter()
                logits, _ = run_full_then_select(model, ids, depth, read)
                results["arms"][f"full_depth{depth}_read{read}"] = {
                    "block_calls": counter[0], "seconds": time.perf_counter() - tick,
                    "logits_sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest()}
        for stop in (0, 1, 3):
            counter[0] = 0
            logits, _ = run_true_stop(model, ids, stop)
            results["arms"][f"true_stop{stop}"] = {
                "block_calls": counter[0],
                "logits_sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest()}
        # 等价断言：真停 s 步 == 算满 s+1 步挑第 s 步读出（逐位）
        for stop in (0, 1, 3):
            a, _ = run_true_stop(model, ids, stop)
            b, _ = run_full_then_select(model, ids, stop + 1, stop)
            results["equivalence"][f"true_stop{stop}_vs_full_depth{stop + 1}_read{stop}"] = {
                "bitwise_equal": bool(torch.equal(a, b)),
                "max_abs": float((a - b).abs().max().item()),
                "argmax_equal": bool(torch.equal(a.argmax(-1), b.argmax(-1)))}
        # 缓存语义：算满 4 步时每个 (ut, layer) 各写一份 KV，共 layers*steps 槽
        for depth in (2, 4):
            model.config.total_ut_steps = depth
            model.model.total_ut_steps = depth
            model.config.use_cache = True
            out = model(ids, use_cache=True, exit_at_step=depth - 1)
            results["cache"][f"depth{depth}"] = kv_stats(out.past_key_values)
            model.config.use_cache = False
    for h in handles:
        h.remove()
    results["reading"] = {
        "full_loop_always_runs_total_ut_steps": "modeling_ouro.py:592",
        "exit_at_step_only_selects_readout": "modeling_ouro.py:775-779",
        "readout_never_shortens_loop_or_cache": "modeling_ouro.py:592,610-617",
        "cache_index_is_ut_times_layers_plus_layer": "modeling_ouro.py:320",
        "cache_capacity_layers_times_steps": "modeling_ouro.py:543-546",
        "quality_claim": False,
        "note": "只证本地代码里'选出口'不省块/不省 KV；要省必须少跑循环（如 run.py:146-147 改 total_ut_steps）",
    }
    (HERE / "probe_exit_execution.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"equivalence": results["equivalence"],
                      "arms": {k: v["block_calls"] for k, v in results["arms"].items()},
                      "cache": results["cache"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
