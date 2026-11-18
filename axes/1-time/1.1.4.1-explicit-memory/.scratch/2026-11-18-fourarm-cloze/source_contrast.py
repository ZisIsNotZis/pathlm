"""Measure same-query source switching without a fixed candidate-color prior.

Use all four unchanged DEV cases and no confirmation data. The contrast is
log-odds for the original color minus the donor color, differenced across the
two sources. Full text is the positive control, reset is the negative control.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
AXIS = HERE.parents[1]
ROOT = HERE.parents[4]
EXPERIMENT = AXIS / "experiments/20261114-rolling-memory-control"
RUNTIME = ROOT / ".scratch/2026-11-14-project-completion/memory-runtime"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path[:0] = [str(EXPERIMENT), str(RUNTIME), str(ROOT / ".scratch/2026-11-13-gpu-resume/environment")]

import torch
import transformers
from transformers import AutoTokenizer

from gpu_lock import GpuLock
from opt_adapter import ASSET
from rolling import Adapter
from safe_loader import load_rmt
from tasks import cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if transformers.__version__ != "4.28.1":
        raise RuntimeError("Use the verified RMT runtime")
    started = time.monotonic()

    def budget():
        if time.monotonic() - started > 120:
            raise TimeoutError("Source-contrast budget exceeded")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(str(ASSET), local_files_only=True)

    def encode(text, special=True):
        return tokenizer.encode(text, add_special_tokens=special)

    cases = [item for item in cohort("dev", 16) if item["private"]["event"] == "unchanged"]
    assert len(cases) == 4
    rows = []
    with GpuLock(timeout=20), torch.inference_mode():
        model, loader = load_rmt(torch.bfloat16)
        model = model.to("cuda").eval()
        model.tie_weights()
        adapter = Adapter(model, deadline=budget)
        for item in cases:
            ids = item["private"]
            original, donor = ids["gold"], item["donor_private"]["gold"]
            assert original != donor
            candidates = [encode(" " + color, False) for color in (original, donor)]
            assert len(candidates[0]) == len(candidates[1]) == 1
            query = f"The current color of {ids['key']} is"
            row = {"seed": ids["seed"], "labels": [original, donor], "sources": {}}
            for name, chunks in (("original", item["chunks"]), ("donor", item["donor_chunks"])):
                scores = {}
                for arm in ("full", "streamed", "reset"):
                    state = adapter.reset(f"{name}/{arm}")
                    prefix = query
                    if arm == "full":
                        prefix = "".join(chunks) + query
                    else:
                        for segment in chunks if arm == "streamed" else chunks[-1:]:
                            state, audit = adapter.ingest(encode(segment), state)
                            assert audit["old_tensors_alive"] == audit["old_storages_alive"] == 0
                    scores[arm] = adapter.score(encode(prefix), candidates, state)["log_scores"]
                    del state
                row["sources"][name] = scores
            row["contrast"] = {}
            for arm in ("full", "streamed", "reset"):
                original_scores = row["sources"]["original"][arm]
                donor_scores = row["sources"]["donor"][arm]
                a, b = original_scores
                c, d = donor_scores
                row["contrast"][arm] = (a - b) - (c - d)
            assert abs(row["contrast"]["reset"]) < 1e-6
            rows.append(row)
    payload = {"cases": rows, "split": "dev", "test_split_accessed": False, "confirmatory": False,
               "positive_control_pass": all(row["contrast"]["full"] > 0 for row in rows),
               "loader": loader, "seconds": time.monotonic() - started}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps([row["contrast"] for row in rows]))


if __name__ == "__main__":
    main()
