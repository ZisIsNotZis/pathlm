"""Run the fixed-stop equivalence gate on the locally verified Ouro weights.

Only developer-set inputs are used. No adaptive policy or quality metric is
decided by this gate.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
AXIS = HERE.parents[1]
ROOT = HERE.parents[4]
EXPERIMENT = AXIS / "experiments" / "20261118-wide-depth-4v8"
ADAPTIVE = AXIS / "experiments" / "20261118-hook-exit-gpu"
sys.path[:0] = [str(EXPERIMENT), str(ADAPTIVE),
                str(ROOT / ".scratch/2026-11-13-gpu-resume/environment")]

import torch
from transformers import GPT2TokenizerFast

from gpu_lock import GpuLock
from probe_hook_exit import block_counter, hooked_forward, native_forward
from run import load_author_assets
from study_gpu import g0_passes, rebuild_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    started = time.monotonic()
    deadline = started + 120
    torch.set_num_threads(1)
    config = json.loads((ADAPTIVE / "config.json").read_bytes())
    asset, author, verified_assets = load_author_assets(config)
    tokenizer = GPT2TokenizerFast.from_pretrained(str(asset), local_files_only=True)
    text, facts = rebuild_samples(config, lambda s: tokenizer.encode(s, add_special_tokens=False), "dev")
    cases = text[:config["g0_text_count"]] + facts[:config["g0_fact_count"]]
    rows = []
    with GpuLock(timeout=20), torch.inference_mode():
        model = author.OuroForCausalLM.from_pretrained(
            str(asset), local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).eval().to("cuda")
        counter, hooks = block_counter(model)
        try:
            for case in cases:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Budget expired before next developer-set input")
                ids = torch.tensor([case["input_ids"]], device="cuda")
                counter["calls"] = 0
                _, full_cache = native_forward(model, ids, config["full_ut_steps"])
                full_blocks = counter["calls"]
                if full_cache is not None or full_blocks != config["full_ut_steps"] * len(hooks):
                    raise AssertionError("Full-depth path did not match its declared execution")
                for stop in config["g0_stop_steps"]:
                    counter["calls"] = 0
                    native, cache = native_forward(model, ids, stop + 1)
                    native_blocks = counter["calls"]
                    counter["calls"] = 0
                    hooked, hook_cache, reached = hooked_forward(model, ids, stop, [])
                    if cache is not None or hook_cache is not None or reached != stop:
                        raise AssertionError("Fixed hook failed to stop at the requested depth")
                    diff = (native.float() - hooked.float()).abs()
                    rows.append({"id": case["id"], "stop_step": reached,
                                 "max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
                                 "argmax_equal": torch.equal(native.argmax(-1), hooked.argmax(-1)),
                                 "native_block_calls": native_blocks, "hooked_block_calls": counter["calls"],
                                 "full_block_calls": full_blocks})
        finally:
            for handle in hooks:
                handle.remove()
        result = g0_passes(rows, len(hooks))
        result.update({"rows": rows, "verified_assets": verified_assets, "quality_claim": False,
                       "gpu_name": torch.cuda.get_device_name(), "use_cache": False,
                       "config_sha256": hashlib.sha256((ADAPTIVE / "config.json").read_bytes()).hexdigest(),
                       "train": False, "elapsed_seconds": time.monotonic() - started})
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({key: result[key] for key in ("passed", "n_cases", "elapsed_seconds")}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
