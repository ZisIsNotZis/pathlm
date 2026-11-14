"""冻结Ouro同模型循环研究；必须先绑定、提交并由root给唯一执行信号。"""
import argparse
import datetime
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

from study import ANSWERS, DEPTHS, EvidenceStore, check_calls, closed_score, make_cases, order, select_depth, summarize, wilson

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
os.environ.update(TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def authorize(path):
    authorization = json.loads(Path(path).read_bytes())
    rel = HERE.relative_to(ROOT).as_posix()
    assert authorization["allow_gpu"] is True and authorization["experiment"] == rel
    assert 0 < authorization["max_seconds"] <= 600
    binding = json.loads((HERE / "prereg_binding.json").read_bytes())
    assert binding["bound_at"] != "unbound"
    for name, expected in authorization["contract_sha256"].items():
        assert sha(HERE / name) == expected, name
    required = {"README.md", "config.json", "run.py", "study.py", "test_study.py", ".gitattributes", "runtime-inputs.json"}
    assert required <= set(authorization["contract_sha256"])
    assert required <= set(binding["contract_files"])
    for name in required:
        assert sha(HERE / name) == binding["contract_files"][name], name
    # root提交必须真实存在且每份事前源码blob等于当前文件，不能仅传一个标签。
    commit = authorization["source_commit"]
    for name in sorted(required):
        blob = subprocess.check_output(["git", "show", f"{commit}:{rel}/{name}"], cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest() == sha(HERE / name), name
    return authorization


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorization", required=True)
    args = parser.parse_args()
    auth = authorize(args.authorization)
    config = json.loads((HERE / "config.json").read_bytes())
    dependencies = json.loads((HERE / "runtime-inputs.json").read_bytes())
    for path, expected in dependencies.items():
        assert sha(ROOT / path) == expected, path
    assert tuple(config["depths"]) == DEPTHS and config["use_cache"] is False
    result_path = HERE / "results.json"
    assert not result_path.exists(), "Refuse to overwrite an existing experiment result"
    store = EvidenceStore(HERE / "evidence", {"complete": False, "phase": "preparing",
        "code_hash_run_py": sha(HERE / "run.py"), "source_commit": auth["source_commit"]})
    runtime = ROOT / config["runtime_dir"]
    asset = ROOT / config["asset_dir"]
    assets = json.loads((runtime / "asset-manifest.json").read_bytes())["assets"]
    for a in assets:
        assert sha(asset / a["file"]) == a["sha256"], a["file"]
    package = types.ModuleType("fixed_ouro_study")
    package.__path__ = [str(asset)]
    sys.modules[package.__name__] = package
    module = importlib.import_module(package.__name__ + ".modeling_ouro")
    import torch
    from transformers import GPT2TokenizerFast
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(ROOT / ".scratch/2026-11-13-gpu-resume/environment"))
    from gpu_lock import GpuLock
    tokenizer = GPT2TokenizerFast.from_pretrained(str(asset), local_files_only=True)
    candidate_ids = []
    for answer in ANSWERS:
        ids = tokenizer.encode(" " + answer, add_special_tokens=False)
        assert len(ids) == 1, (answer, ids)  # 不用首token替代多token答案概率。
        candidate_ids.append(ids[0])
    assert len(set(candidate_ids)) == 5
    fact_sets = {split: make_cases(**config[split + "_facts"], split=split) for split in ("dev", "test")}
    assert not ({c["prompt"] for c in fact_sets["dev"]} & {c["prompt"] for c in fact_sets["test"]})
    text_sets = {}
    raw_path = ROOT / ".tmp/enwik8"
    with raw_path.open("rb") as stream:
        for split in ("dev", "test"):
            plan = config[split + "_text"]
            rows = []
            for i in range(plan["count"]):
                offset = plan["offset"] + plan["stride_bytes"] * i
                stream.seek(offset)
                raw = stream.read(config["text_read_bytes"])
                text = raw.decode("utf-8", errors="replace")
                ids = tokenizer.encode(text, add_special_tokens=False)[:config["text_target_tokens"] + 1]
                assert len(ids) == config["text_target_tokens"] + 1
                rows.append({"id": f"{split}-text-{i:03d}", "offset": offset,
                             "read_sha256": hashlib.sha256(raw).hexdigest(), "input_ids": ids})
            text_sets[split] = rows
    for cases in fact_sets.values():
        for case in cases:
            case["input_ids"] = tokenizer.encode(case["prompt"], add_special_tokens=False)
            assert len(case["input_ids"]) <= config["max_fact_prompt_tokens"]
    started = time.monotonic()
    deadline = started + min(auth["max_seconds"], config["max_seconds"])
    result = {"started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "code_hash_run_py": sha(HERE / "run.py"),
              "code_hashes": {n: sha(HERE / n) for n in ["run.py", "study.py", "config.json", "test_study.py"]},
              "source_commit": auth["source_commit"], "resolved_config": config,
              "revision": config["revision"], "authorization_sha256": sha(args.authorization),
              "runtime_dependency_sha256": dependencies, "verified_assets": assets,
              "model_run": True, "trained": False, "data_pretraining_contamination_unknown": True,
              "candidate_ids": candidate_ids, "text": {}, "facts": {}, "warm_latency": [], "complete": False}
    store.snapshot(result)
    write(HERE / "evidence/resolved-inputs.json", {"text": text_sets, "facts": fact_sets})
    counter = [0]

    def checkpoint(label):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Budget exhausted before {label}")
        write(HERE / "evidence/progress.json", {"phase": label, "elapsed_seconds": time.monotonic() - started})

    try:
        with GpuLock(timeout=20):
            model = module.OuroForCausalLM.from_pretrained(str(asset), local_files_only=True,
                use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation=config["attention"]).eval().to("cuda")
            assert not model.training
            for p in model.parameters():
                p.requires_grad_(False)
            def hook(*unused):
                counter[0] += 1
            handles = [layer.register_forward_hook(hook) for layer in model.model.layers]

            def forward(ids, depth, exit_at_step=None, timed=False):
                checkpoint("forward")
                model.config.total_ut_steps = depth
                model.model.total_ut_steps = depth
                counter[0] = 0
                tensor = torch.tensor([ids], dtype=torch.long, device="cuda")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tick = time.perf_counter()
                logits = model(tensor, use_cache=False,
                    exit_at_step=depth - 1 if exit_at_step is None else exit_at_step).logits
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                check_calls(depth, counter[0])
                assert torch.isfinite(logits).all().item()
                record = {"actual_block_calls": counter[0], "input_tokens": len(ids),
                          "seconds": seconds, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                          "use_cache": False, "timing_role": "warm_microbenchmark" if timed else "descriptive_only"}
                store.append("forward", {"depth": depth, "exit_at_step": depth - 1 if exit_at_step is None else exit_at_step, **record})
                return logits, record

            with torch.inference_mode():
                gate_ids = text_sets["dev"][0]["input_ids"][:32]
                selected, a = forward(gate_ids, 4, exit_at_step=0)
                actual, b = forward(gate_ids, 1)
                maximum = (selected.float() - actual.float()).abs().max().item()
                same = torch.equal(selected, actual)
                argmax_same = torch.equal(selected.argmax(-1), actual.argmax(-1))
                result["equivalence_gate"] = {"four_then_first": a, "true_one": b,
                    "max_abs": maximum, "bitwise_equal": same, "argmax_equal": argmax_same}
                store.append("equivalence_gate", result["equivalence_gate"])
                store.snapshot(result)
                torch.testing.assert_close(selected, actual, atol=config["equivalence_atol"], rtol=config["equivalence_rtol"])
                assert same and argmax_same
                del selected, actual
                latency_ids = text_sets["dev"][0]["input_ids"][:config["latency_tokens"]]
                for depth in DEPTHS:
                    for _ in range(config["warmups_per_depth"]):
                        logits, _record = forward(latency_ids, depth)
                        del logits
                timings = result["warm_latency"]
                for round_index in range(config["latency_rounds"]):
                    for depth in order(round_index):
                        logits, cost = forward(latency_ids, depth, timed=True)
                        timings.append({"round": round_index, "depth": depth, **cost})
                        store.append("warm_latency", timings[-1])
                        store.snapshot(result)
                        del logits
                for split in ("dev", "test"):
                    result["text"][split] = []
                    for index, case in enumerate(text_sets[split]):
                        row = {k: v for k, v in case.items() if k != "input_ids"}
                        row["arms"] = {}
                        for depth in order(index):
                            logits, cost = forward(case["input_ids"], depth)
                            labels = torch.tensor(case["input_ids"][1:], device="cuda")
                            losses = torch.nn.functional.cross_entropy(logits[0, :-1].float(), labels, reduction="none")
                            row["arms"][str(depth)] = {"nll_per_token": losses.mean().item(),
                                                       "target_count": labels.numel(), **cost}
                            store.append("text_arm", {"split": split, "case_id": case["id"],
                                "depth": depth, "metrics": row["arms"][str(depth)]})
                            del logits, losses
                        result["text"][split].append(row)
                        store.append("text_case", row)
                        store.snapshot(result)
                    result["facts"][split] = []
                    for index, case in enumerate(fact_sets[split]):
                        row = {k: v for k, v in case.items() if k != "input_ids"}
                        row["arms"] = {}
                        for depth in order(index):
                            logits, cost = forward(case["input_ids"], depth)
                            log_probs = torch.log_softmax(logits[0, -1].float(), dim=-1)
                            candidate_logits = logits[0, -1, candidate_ids].float().tolist()
                            metrics = closed_score(candidate_logits, ANSWERS.index(case["answer"]), config["unknown_conditional_confidence"])
                            absolute = log_probs[candidate_ids].exp().tolist()
                            chosen = ANSWERS.index(metrics["prediction"])
                            metrics.update(candidate_absolute_probabilities=absolute,
                                candidate_total_probability=sum(absolute),
                                absolute_max_probability=log_probs.max().exp().item(),
                                selected_candidate_absolute_probability=absolute[chosen],
                                target_absolute_nll=-log_probs[candidate_ids[ANSWERS.index(case["answer"])]].item(),
                                full_vocab_prediction_id=log_probs.argmax().item())
                            row["arms"][str(depth)] = {**metrics, **cost}
                            store.append("fact_arm", {"split": split, "case_id": case["id"],
                                "depth": depth, "metrics": row["arms"][str(depth)]})
                            del logits, log_probs
                        result["facts"][split].append(row)
                        store.append("fact_case", row)
                        store.snapshot(result)
                    if split == "dev":
                        known = [r for r in result["facts"]["dev"] if r["supported"]]
                        successes = sum(r["arms"]["4"]["correct"] for r in known)
                        null = max(sum(r["answer"] == label for r in known) for label in ANSWERS) / len(known)
                        interval = wilson(successes, len(known))
                        health = interval[0] > null
                        result["dev_supported_health"] = {"correct": successes, "n": len(known),
                            "accuracy": successes / len(known), "wilson95": interval,
                            "empirical_majority_null": null, "passed": health}
                        selected_depth, means = select_depth(result["text"]["dev"])
                        result["dev_fixed_depth_selection"] = {"depth": selected_depth, "mean_text_nll": means,
                            "rule": "minimum dev text NLL, ties choose fewer loops; never test-based"}
                        write(HERE / "evidence/dev-stage.json", result)
                        store.append("dev_decision", {"health": result["dev_supported_health"],
                            "fixed_selection": result["dev_fixed_depth_selection"]})
                        store.snapshot(result)
                        if not health:
                            result["stopped_reason"] = "supported DEV health failed; TEST not executed; inspect template/tokenizer/readout without TEST selection"
                            break
                for handle in handles:
                    handle.remove()
            del model
            torch.cuda.empty_cache()
        result["complete"] = "test" in result["facts"] and len(result["facts"]["test"]) == config["test_facts"]["supported"] + config["test_facts"]["missing"]
    except Exception as error:
        result["error"] = repr(error)
        raise
    finally:
        result["summary"] = summarize(result, config)
        result["elapsed_seconds"] = time.monotonic() - started
        result["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        store.snapshot(result)
        write(result_path, result)
    print(json.dumps({"complete": result["complete"], "elapsed_seconds": result["elapsed_seconds"],
                      "health": result.get("dev_supported_health")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
