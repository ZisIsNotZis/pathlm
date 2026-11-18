"""Run the DEV-only native-gate policy using the independently frozen grid."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from gate_policy_dev import ADAPTIVE, ANSWERS, GpuLock, GPT2TokenizerFast
from gate_policy_dev import block_counter, compare_dev, load_author_assets, rebuild_samples, torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    started = time.monotonic()
    config_path = ADAPTIVE / "config.json"
    grid_path = ADAPTIVE / "thresholds-g1.json"
    config = json.loads(config_path.read_bytes())
    grid = json.loads(grid_path.read_bytes())
    source = ADAPTIVE.parents[4] / grid["source"]
    if grid["split"] != "dev" or sha(source) != grid["source_sha256"] or not grid["frozen"]:
        raise ValueError("The frozen DEV grid is missing its calibration evidence")
    config["g1_thresholds"] = grid["thresholds"]
    torch.set_num_threads(1)
    asset, author, manifest = load_author_assets(config)
    tokenizer = GPT2TokenizerFast.from_pretrained(str(asset), local_files_only=True)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    answers = {name: encode(" " + name) for name in ANSWERS}
    assert all(len(ids) == 1 for ids in answers.values())
    answers = {name: ids[0] for name, ids in answers.items()}
    text, facts = rebuild_samples(config, encode, "dev")
    cohorts = {"text": text, "supported_facts": [row for row in facts if row["supported"]],
               "missing_facts": [row for row in facts if not row["supported"]]}
    with GpuLock(timeout=20), torch.inference_mode():
        model = author.OuroForCausalLM.from_pretrained(
            str(asset), local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).eval().to("cuda")
        counter, hooks = block_counter(model)
        try:
            panels = {name: compare_dev(model, cases, answers, config, counter, started + 120)
                      for name, cases in cohorts.items()}
            facts = panels["supported_facts"]
            expected = grid["expected_depth_counts"][str(facts["selected_threshold"])]
            assert all(facts["depth_counts"].get(d, 0) == expected[f"depth{d}"] for d in (2, 3, 4))
        finally:
            for handle in hooks:
                handle.remove()
    result = {"split": "dev", "held_out_test_accessed": False, "compute_match": "per_panel_block_calls",
              "used_hashes": {path.name: sha(path) for path in (config_path, grid_path, source)},
              "calibration": "same_dev_set; exploratory result only",
              "elapsed_seconds": time.monotonic() - started, "verified_assets": manifest, "panels": panels}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    for name, panel in panels.items():
        print(name, panel["selected_threshold"], dict(panel["depth_counts"]), panel["summary"])


if __name__ == "__main__":
    main()
