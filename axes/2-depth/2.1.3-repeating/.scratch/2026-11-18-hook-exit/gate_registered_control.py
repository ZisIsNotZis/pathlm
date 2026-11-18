"""Evaluate the registered fixed comparator against the saved DEV policy run."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from gate_policy_dev import ADAPTIVE, ANSWERS, GpuLock, GPT2TokenizerFast, block_counter
from gate_policy_dev import load_author_assets, loss, native_forward, rebuild_samples, torch
from study_gpu import paired_fixed_assignment, same_budget_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    started = time.monotonic()
    torch.set_num_threads(1)
    config_bytes = (ADAPTIVE / "config.json").read_bytes()
    config = json.loads(config_bytes)
    pilot_bytes = args.pilot.read_bytes()
    pilot = json.loads(pilot_bytes)
    assert not pilot["held_out_test_accessed"] and pilot["split"] == "dev"
    assert pilot["used_hashes"]["config.json"] == hashlib.sha256(config_bytes).hexdigest()
    asset, author, _ = load_author_assets(config)
    tokenizer = GPT2TokenizerFast.from_pretrained(str(asset), local_files_only=True)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    decoded = {name: encode(" " + name) for name in ANSWERS}
    assert all(len(ids) == 1 for ids in decoded.values())
    targets = {name: ids[0] for name, ids in decoded.items()}
    text, facts = rebuild_samples(config, encode, "dev")
    lookup = {row["id"]: row for row in text + facts}
    panels = {}
    with GpuLock(timeout=20), torch.inference_mode():
        model = author.OuroForCausalLM.from_pretrained(
            str(asset), local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).eval().to("cuda")
        counter, hooks = block_counter(model)
        try:
            for name, panel in pilot["panels"].items():
                prior = panel["rows"]
                baseline, match = paired_fixed_assignment([r["strategy_depth"] for r in prior])
                assert match["pairable"]
                rows = []
                for old, depth in zip(prior, baseline):
                    if time.monotonic() - started >= 120:
                        raise TimeoutError("GPU budget")
                    case = lookup[old["id"]]
                    ids = torch.tensor([case["input_ids"]], device="cuda")
                    assert ids.shape[1] == old["prompt_tokens"]
                    counter["calls"] = 0
                    logits, cache = native_forward(model, ids, depth)
                    assert cache is None and counter["calls"] == config["num_hidden_layers"] * depth
                    comparator = loss(logits, ids, case, targets)
                    if depth == old["fixed_depth"]:
                        assert abs(comparator - old["fixed_nll"]) < 1e-6
                    rows.append({"id": old["id"], "strategy_depth": old["strategy_depth"],
                                 "strategy_block_calls": old["strategy_block_calls"], "fixed_depth": depth,
                                 "fixed_block_calls": counter["calls"], "strategy_nll": old["strategy_nll"],
                                 "fixed_nll": comparator})
                assert sum(r["strategy_block_calls"] for r in rows) == sum(r["fixed_block_calls"] for r in rows)
                panels[name] = {"rows": rows, "budget": match, "summary": same_budget_summary(
                    [r["strategy_nll"] for r in rows], [r["fixed_nll"] for r in rows], config)}
        finally:
            for handle in hooks:
                handle.remove()
    output = {"split": "dev", "held_out_test_accessed": False,
              "pilot_sha256": hashlib.sha256(pilot_bytes).hexdigest(), "registered_control": "index_order",
              "calibration": "same_dev_set; exploratory result only",
              "elapsed_seconds": time.monotonic() - started, "panels": panels}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({key: panel["summary"] for key, panel in panels.items()}))


if __name__ == "__main__":
    main()
