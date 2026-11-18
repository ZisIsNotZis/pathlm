"""Check whether the authored exit gate can sort real DEV inputs by depth."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from gate_frozen import ADAPTIVE, GpuLock, GPT2TokenizerFast, load_author_assets, rebuild_samples, torch
from probe_hook_exit import block_counter, native_forward
from study_gpu import ANSWERS, choose_threshold, same_budget_summary


class StopWithHidden(Exception):
    def __init__(self, hidden, depth):
        super().__init__(depth)
        self.hidden = hidden
        self.depth = depth


def actually_stop(model, ids, position, threshold, maximum):
    depth = 0

    def maybe_stop(_module, args, output):
        nonlocal depth
        depth += 1
        gate = torch.sigmoid(output[0, position, 0].float()).item()
        if depth == maximum or (depth >= 2 and gate >= threshold):
            raise StopWithHidden(args[0], depth)

    handle = model.model.early_exit_gate.register_forward_hook(maybe_stop)
    try:
        model.model(ids, use_cache=False)
    except StopWithHidden as stopped:
        return model.lm_head(stopped.hidden), stopped.depth
    finally:
        handle.remove()
    raise AssertionError("Early-exit gate did not run")


def loss(logits, ids, case, answer_tokens):
    if "answer" not in case:
        return torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, 1:]).item()
    target = answer_tokens[case["answer"]]
    return -logits[0, -1].float().log_softmax(dim=-1)[target].item()


def estimate_depth(probabilities, threshold):
    return next((depth for depth in range(2, len(probabilities) + 1)
                 if probabilities[depth - 1] >= threshold), len(probabilities))


def compare_dev(model, cases, answer_tokens, config, counter, deadline):
    maximum = config["trained_total_ut_steps"]
    thresholds = config["g1_thresholds"]
    inputs, replay = [], []
    for case in cases:
        if time.monotonic() >= deadline:
            raise TimeoutError("DEV preparation exceeded the shared GPU budget")
        ids = torch.tensor([case["input_ids"]], device="cuda")
        position = ids.shape[1] - 1 if "answer" in case else 0
        model.config.total_ut_steps = model.model.total_ut_steps = maximum
        _, hidden, gate = model.model(ids, use_cache=False)
        probabilities = [torch.sigmoid(value[0, position, 0].float()).item() for value in gate]
        losses = [loss(model.lm_head(value), ids, case, answer_tokens) for value in hidden]
        inputs.append((case, ids, position))
        replay.append((probabilities, losses))
    per_threshold = {}
    for threshold in thresholds:
        per_threshold[threshold] = sum(
            losses[estimate_depth(probs, threshold) - 1] for probs, losses in replay
        ) / len(replay)
    selected = choose_threshold(per_threshold)
    estimated = [estimate_depth(probs, selected) for probs, _ in replay]
    low, high_count = divmod(sum(estimated), len(estimated))
    order = list(range(len(inputs)))
    random.Random(config["bootstrap_seed"]).shuffle(order)
    high = set(order[:high_count])
    rows = []
    for index, (case, ids, position) in enumerate(inputs):
        if time.monotonic() >= deadline:
            raise TimeoutError("DEV live comparison exceeded the shared GPU budget")
        model.config.total_ut_steps = model.model.total_ut_steps = maximum
        counter["calls"] = 0
        logits, depth = actually_stop(model, ids, position, selected, maximum)
        strategy_calls = counter["calls"]
        assert depth == estimated[index] and strategy_calls == config["num_hidden_layers"] * depth
        strategy_loss = loss(logits, ids, case, answer_tokens)
        assert abs(strategy_loss - replay[index][1][depth - 1]) <= config["anchor_tolerance"]["max_abs_nats"]
        fixed_depth = low + (index in high)
        counter["calls"] = 0
        fixed, _ = native_forward(model, ids, fixed_depth)
        fixed_calls = counter["calls"]
        assert fixed_calls == config["num_hidden_layers"] * fixed_depth
        rows.append({"id": case["id"], "routing_position": position, "prompt_tokens": ids.shape[1],
                     "strategy_depth": depth, "fixed_depth": fixed_depth,
                     "strategy_block_calls": strategy_calls, "fixed_block_calls": fixed_calls,
                     "strategy_nll": strategy_loss, "fixed_nll": loss(fixed, ids, case, answer_tokens),
                     "route_gate_probabilities": replay[index][0]})
    strategy_blocks = sum(r["strategy_block_calls"] for r in rows)
    fixed_blocks = sum(r["fixed_block_calls"] for r in rows)
    assert strategy_blocks == fixed_blocks
    summary = same_budget_summary([r["strategy_nll"] for r in rows], [r["fixed_nll"] for r in rows], config)
    return {"selected_threshold": selected, "threshold_nll": per_threshold,
            "strategy_block_calls": strategy_blocks, "fixed_block_calls": fixed_blocks,
            "depth_counts": Counter(estimated), "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    started = time.monotonic()
    deadline = started + 120
    torch.set_num_threads(1)
    path = ADAPTIVE / "config.json"
    config = json.loads(path.read_bytes())
    asset, author, verified_assets = load_author_assets(config)
    tokenizer = GPT2TokenizerFast.from_pretrained(str(asset), local_files_only=True)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    answers = {name: encode(" " + name) for name in ANSWERS}
    assert all(len(ids) == 1 for ids in answers.values())
    text, facts = rebuild_samples(config, encode, "dev")
    answers = {name: ids[0] for name, ids in answers.items()}
    with GpuLock(timeout=20), torch.inference_mode():
        model = author.OuroForCausalLM.from_pretrained(
            str(asset), local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).eval().to("cuda")
        counter, hooks = block_counter(model)
        try:
            panels = {
                "text": compare_dev(model, text, answers, config, counter, deadline),
                "supported_facts": compare_dev(model, [r for r in facts if r["supported"]],
                                               answers, config, counter, deadline),
            }
        finally:
            for handle in hooks:
                handle.remove()
    result = {"split": "dev", "held_out_test_accessed": False, "compute_match": "block_calls_only",
              "use_cache": False, "minimum_depth": 2, "maximum_depth": config["trained_total_ut_steps"],
              "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "verified_assets": verified_assets, "elapsed_seconds": time.monotonic() - started,
              "panels": panels}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({name: {key: panel[key] for key in ("selected_threshold", "depth_counts", "summary")}
                      for name, panel in panels.items()}))


if __name__ == "__main__":
    main()
