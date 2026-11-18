"""钩子式真早停：不改作者 decoder，靠 forward_pre_hook 在 early_exit_gate 处判停并带走 hidden。

纯 CPU、微型随机权重、无权重文件、无 CUDA、不开锁、不训练。
只回答"执行语义"：固定停深时，钩子提前跳出得到的 logits 是否与原生浅层跑法逐位一致；
以及块调用是否真的按实际步数下降。不产生任何质量/科学结论（quality_claim=false）。

为什么钩子挂在 early_exit_gate（modeling_ouro.py）
  :513  self.early_exit_gate = nn.Linear(hidden_size, 1)
  :592  for current_ut in range(self.total_ut_steps):
  :593-604  for decoder_layer in self.layers[: num_hidden_layers]: ...
  :606  hidden_states = self.norm(hidden_states)
  :607  hidden_states_list.append(hidden_states)
  :608  gate_list.append(self.early_exit_gate(hidden_states))
  :775-779 exit_at_step 只在循环跑完后从 hidden_states_list 里挑一份去算 logits

=> 每步结束必调一次 gate，且 gate 的入参就是"当前步归一化后的 hidden"，正是早停时需要
   交给 lm_head 的那一份。把 pre-hook 挂在 gate 上，就能在作者代码内部、不重写循环的前提下
   按当下已算出的状态判停；抛出自定义信号跳出，再经 :806 同构的 lm_head 读出。
"""
import hashlib
import importlib
import json
import platform
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ASSET = Path("D:/vibe/pathlm/.tmp/ouro-1.4b/574fa66cb8bf5abdc979642d01cf2b79b16bfab1")

PKG = "probe_ouro_assets_hook"
_pkg = types.ModuleType(PKG)
_pkg.__path__ = [str(ASSET)]
sys.modules[PKG] = _pkg
importlib.invalidate_caches()
cfgmod = importlib.import_module(PKG + ".configuration_ouro")
modmod = importlib.import_module(PKG + ".modeling_ouro")
OuroConfig = cfgmod.OuroConfig
OuroForCausalLM = modmod.OuroForCausalLM

MAX_STEPS = 8  # 与 2.1.3 关注的 8 步同量级；微型模型上纯控制流验证


class EarlyExitSignal(Exception):
    """在 early_exit_gate 的 pre-hook 里抛出，携带该步归一化后的 hidden。"""

    def __init__(self, hidden, step):
        super().__init__(f"early exit at step {step}")
        self.hidden = hidden
        self.step = step


def make_config():  # noqa: D401
    return OuroConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, head_dim=16,
        max_position_embeddings=128, hidden_act="silu", rms_norm_eps=1e-6,
        rope_theta=10000.0, tie_word_embeddings=False, attention_dropout=0.0,
        use_cache=False, use_sliding_window=False,
        layer_types=["full_attention"] * 4, total_ut_steps=MAX_STEPS,
        early_exit_threshold=1.0, torch_dtype="float32",
    )


def block_counter(model):
    state = {"calls": 0}
    handles = [layer.register_forward_hook(lambda *a: state.__setitem__("calls", state["calls"] + 1))
               for layer in model.model.layers]
    return state, handles


def native_forward(model, ids, depth):
    """原生路径：total_ut_steps=depth，循环跑满，从最后一步读出（exit_at_step=depth-1）。"""
    model.config.total_ut_steps = depth
    model.model.total_ut_steps = depth
    out = model(ids, use_cache=False, exit_at_step=depth - 1)
    return out.logits, out.past_key_values


def hooked_forward(model, ids, stop_step, gate_value_log):
    """钩子路径：保持 total_ut_steps=MAX_STEPS（循环上限不变），
    在 early_exit_gate 的第 stop_step 次调用处判停，带走 hidden，再经原 lm_head 读出。

    判停条件写死为"已算步数达到 stop_step+1"，即固定停深；自适应策略只是把同一个
    比较换成对 gate 值/entropy 的比较，执行路径完全一样。
    """
    model.config.total_ut_steps = MAX_STEPS
    model.model.total_ut_steps = MAX_STEPS
    state = {"seen": 0}

    def pre_hook(module, args):
        hidden = args[0]
        index = state["seen"]          # 0-based 步号：第 index 次调用 gate 就是第 index 步结束
        state["seen"] += 1
        # 不能在 hook 里再 module(hidden)，会重新触发本 hook 造成无限递归。
        # early_exit_gate 是 nn.Linear(hidden,1)（:513），用 F.linear 取同一份权重等价计算。
        prob = float(torch.sigmoid(
            torch.nn.functional.linear(hidden, module.weight, module.bias)).max())
        gate_value_log.append({"step": index, "gate_sigmoid_max": prob})
        if index == stop_step:
            raise EarlyExitSignal(hidden, index)

    handle = model.model.early_exit_gate.register_forward_pre_hook(pre_hook)
    try:
        try:
            model(ids, use_cache=False, exit_at_step=MAX_STEPS - 1)
        except EarlyExitSignal as signal:
            # 与 :806 `logits = self.lm_head(_select_token_positions(hidden_states))` 同构；
            # logits_to_keep=0 时 _select_token_positions 是 slice(0, None)，即整段保留。
            hidden = signal.hidden
            return model.lm_head(hidden), None, signal.step
        raise AssertionError(f"expected early exit at step {stop_step}, loop ran to completion")
    finally:
        handle.remove()


def main():
    torch.manual_seed(20261118)
    torch.set_num_threads(1)
    ids = torch.tensor([[7, 11, 13, 17, 19, 23]], dtype=torch.long)
    model = OuroForCausalLM(make_config()).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    counter, layer_handles = block_counter(model)

    results = {
        "device": "cpu", "dtype": "float32",
        "python": sys.version.split()[0], "torch": torch.__version__,
        "platform": platform.platform(),
        "modeling_ouro_sha256": hashlib.sha256((ASSET / "modeling_ouro.py").read_bytes()).hexdigest(),
        "config": {"num_hidden_layers": 4, "hidden_size": 64, "max_steps": MAX_STEPS,
                   "note": "微型随机权重，只测控制流；logits 无质量含义"},
        "arms": {}, "equivalence": {}, "gate_trace": {},
        "quality_claim": False,
    }

    with torch.inference_mode():
        # A) 原生：真少跑循环（这是"原生浅层"的定义，来自 run.py 改 total_ut_steps 的老做法）
        for depth in range(1, MAX_STEPS + 1):
            counter["calls"] = 0
            logits, _ = native_forward(model, ids, depth)
            results["arms"][f"native_depth{depth}"] = {
                "block_calls": counter["calls"],
                "expected_block_calls": 4 * depth,
                "logits_sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest()}

        # B) 钩子：循环上限固定 MAX_STEPS，第 s 步判停 → 块调用应只有 4*(s+1)
        hooked = {}
        for stop in range(MAX_STEPS):
            counter["calls"] = 0
            trace = []
            logits, _, reached = hooked_forward(model, ids, stop, trace)
            assert reached == stop, (reached, stop)
            results["arms"][f"hooked_stop{stop}"] = {
                "block_calls": counter["calls"],
                "expected_block_calls": 4 * (stop + 1),
                "logits_sha256": hashlib.sha256(logits.numpy().tobytes()).hexdigest()}
            results["gate_trace"][f"stop{stop}"] = trace
            hooked[stop] = logits

        # C) 等价断言：钩子停 s == 原生浅层 s+1 步
        for stop in range(MAX_STEPS - 1):
            native_logits, _ = native_forward(model, ids, stop + 1)
            a, b = hooked[stop], native_logits
            results["equivalence"][f"hooked_stop{stop}_vs_native_depth{stop + 1}"] = {
                "bitwise_equal": bool(torch.equal(a, b)),
                "max_abs": float((a - b).abs().max().item()),
                "argmax_equal": bool(torch.equal(a.argmax(-1), b.argmax(-1)))}

        # D) 附加诊断：钩子停 s 与"跑满 MAX_STEPS 再挑第 s 步读出"是否一致（后者的代价高得多）
        for stop in range(MAX_STEPS - 1):
            full, _ = native_forward(model, ids, MAX_STEPS)
            model.config.total_ut_steps = MAX_STEPS
            model.model.total_ut_steps = MAX_STEPS
            selected = model(ids, use_cache=False, exit_at_step=stop).logits
            results.setdefault("readout_selection", {})[f"stop{stop}"] = {
                "equals_hooked": bool(torch.equal(hooked[stop], selected)),
                "full_depth_block_calls": 4 * MAX_STEPS,
                "hooked_block_calls": 4 * (stop + 1),
                "max_abs_vs_hooked": float((hooked[stop] - selected).abs().max().item())}
            del full, selected

    for h in layer_handles:
        h.remove()

    results["reading"] = {
        "gate_called_once_per_step_after_norm": "modeling_ouro.py:606,608",
        "hook_site_carries_normalized_hidden": "modeling_ouro.py:608 args[0]",
        "loop_bound_untouched_by_hook": "modeling_ouro.py:592 (仍 range(total_ut_steps), 靠异常跳出)",
        "readout_matches_native_lm_head": "modeling_ouro.py:806 (logits=self.lm_head(_select_token_positions(hidden)))",
        "saved_execution_is_real": "block_calls 由层 forward hook 实测, hooked_stop{s} == 4*(s+1) < 4*MAX_STEPS",
        "quality_claim": False,
    }
    (HERE / "probe_hook_exit.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "block_calls": {k: v["block_calls"] for k, v in results["arms"].items()},
        "equivalence": results["equivalence"],
        "readout_selection": {k: {"equals_hooked": v["equals_hooked"],
                                  "max_abs": v["max_abs_vs_hooked"]}
                              for k, v in results["readout_selection"].items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
