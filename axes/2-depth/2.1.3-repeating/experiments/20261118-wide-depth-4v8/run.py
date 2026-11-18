"""超训练循环数（4 vs 8）真 GPU 探针。必须先绑定、提交并由 root 放唯一授权。

与 20261114-ouro-fixed-depth 的关系：
- 复用同一作者资产（revision 固定、sha 核验）、同一 enwik8 偏移与 tokenizer、同一事实题模板；
- depth=4 作为同次运行内的锚点，必须复现旧实验的逐例 NLL，否则判无效（不继续解释 8）；
- 本协议不改旧实验任何已落盘读数，结果写本目录自己。

顺序纪律：DEV 全部完成 -> DEV 健康门 -> DEV 锚点 -> 仅当两者通过才读 TEST。
硬预算 120 s；一次一个 GPU；同进程 GpuLock；拒绝覆盖已有 results/evidence。
"""
import argparse
import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

from study import ANSWERS, anchor_reproduced, make_cases, read_text_segment, summarize, wilson

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
OLD_RESULT = ROOT / "axes/2-depth/2.1.3-repeating/experiments/20261114-ouro-fixed-depth/results.json"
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
    assert 0 < authorization["max_seconds"] <= 120
    binding = json.loads((HERE / "prereg_binding.json").read_bytes())
    assert binding["bound_at"] != "unbound"
    required = {"PROTOCOL.md", "config.json", "run.py", "study.py", "test_study.py"}
    for name, expected in authorization["contract_sha256"].items():
        assert sha(HERE / name) == expected, name
    assert required <= set(authorization["contract_sha256"])
    assert required <= set(binding["contract_files"])
    for name in required:
        assert sha(HERE / name) == binding["contract_files"][name], name
    commit = authorization["source_commit"]
    for name in sorted(required):
        blob = subprocess.check_output(["git", "show", f"{commit}:{rel}/{name}"], cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest() == sha(HERE / name), name
    return authorization


def load_author_assets(config):
    asset = ROOT / config["asset_dir"]
    runtime = ROOT / config["runtime_dir"]
    assets = json.loads((runtime / "asset-manifest.json").read_bytes())["assets"]
    for entry in assets:
        assert sha(asset / entry["file"]) == entry["sha256"], entry["file"]
    package = types.ModuleType("wide_depth_probe")
    package.__path__ = [str(asset)]
    sys.modules[package.__name__] = package
    module = importlib.import_module(package.__name__ + ".modeling_ouro")
    return asset, module, assets


def read_text_set(config, encode, split):
    plan = config[split + "_text"]
    rows = []
    with (ROOT / ".tmp/enwik8").open("rb") as stream:
        for index in range(plan["count"]):
            offset = plan["offset"] + plan["stride_bytes"] * index
            row = read_text_segment(stream, offset, config["text_read_bytes"], encode,
                                    config["text_target_tokens"])
            row["id"] = f"{split}-text-{index:03d}"
            rows.append(row)
    return rows


def build_dev_samples(config, encode):
    """只读 DEV。TEST 段字节与 TEST 事实题 token 化都留到两道门通过之后（见 build_test_samples）。

    这里出现的 TEST 只有 make_cases 由种子纯生成的问题字符串，不读 enwik8 TEST 段、
    不调用 tokenizer；唯一用途是断言 DEV/TEST 提示不相交。
    """
    dev_facts = make_cases(**config["dev_facts"], split="dev")
    test_prompts = {c["prompt"] for c in make_cases(**config["test_facts"], split="test")}
    assert not ({c["prompt"] for c in dev_facts} & test_prompts)
    for case in dev_facts:
        case["input_ids"] = encode(case["prompt"])
        assert len(case["input_ids"]) <= config["max_fact_prompt_tokens"]
    return read_text_set(config, encode, "dev"), dev_facts


def build_test_samples(config, encode):
    """TEST 侧构建：只允许在 DEV 健康门与 DEV 锚点门都通过后调用。"""
    test_facts = make_cases(**config["test_facts"], split="test")
    for case in test_facts:
        case["input_ids"] = encode(case["prompt"])
        assert len(case["input_ids"]) <= config["max_fact_prompt_tokens"]
    return read_text_set(config, encode, "test"), test_facts


def ensure_within(deadline, stage):
    """全阶段共用同一个墙钟 deadline：加载、建样本、每个前向都过这里，超时即抛。"""
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError(f"time budget exhausted before {stage}")
    return left


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorization", required=True)
    args = parser.parse_args()
    # 计时起点前移到进程入口：120 s 必须覆盖授权核验、加载、建样本与每个前向。
    started = time.monotonic()
    auth = authorize(args.authorization)
    config = json.loads((HERE / "config.json").read_bytes())
    assert config["use_cache"] is False
    assert config["health_gate_depth"] in config["depths"]
    assert config["trained_total_ut_steps"] == 4
    assert sorted(config["depths"]) == [4, 8]
    deadline = started + min(auth["max_seconds"], config["max_seconds"])

    result_path = HERE / "results.json"
    assert not result_path.exists(), "Refuse to overwrite an existing experiment result"
    evidence = HERE / "evidence"
    assert not (evidence / "measurements.jsonl").exists(), "Refuse to overwrite previous evidence"

    ensure_within(deadline, "load_author_assets")
    asset, module, assets = load_author_assets(config)
    ensure_within(deadline, "tokenizer")
    import torch
    from transformers import GPT2TokenizerFast
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / ".scratch/2026-11-13-gpu-resume/environment"))
    from gpu_lock import GpuLock

    tokenizer = GPT2TokenizerFast.from_pretrained(str(asset), local_files_only=True)
    candidate_ids = []
    for answer in ANSWERS:
        ids = tokenizer.encode(" " + answer, add_special_tokens=False)
        assert len(ids) == 1, (answer, ids)
        candidate_ids.append(ids[0])
    assert len(set(candidate_ids)) == 5

    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    ensure_within(deadline, "build_dev_samples")
    dev_text, dev_facts = build_dev_samples(config, encode)
    text_sets, fact_sets = {"dev": dev_text}, {"dev": dev_facts}
    old = json.loads(OLD_RESULT.read_bytes())
    old_anchor = {split: {r["id"]: r["arms"]["4"]["nll_per_token"] for r in old["text"][split]}
                  for split in ("dev", "test")}

    evidence.mkdir(parents=True, exist_ok=True)
    journal = (evidence / "measurements.jsonl").open("ab")

    def record(kind, payload):
        line = json.dumps({"kind": kind, "payload": payload}, ensure_ascii=False, allow_nan=False)
        journal.write((line + "\n").encode("utf-8"))
        journal.flush()
        os.fsync(journal.fileno())

    result = {"started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "experiment": HERE.relative_to(ROOT).as_posix(),
              "code_hashes": {n: sha(HERE / n) for n in
                              ["run.py", "study.py", "config.json", "test_study.py", "PROTOCOL.md"]},
              "source_commit": auth["source_commit"], "resolved_config": config,
              "authorization_sha256": sha(args.authorization),
              "verified_assets": assets, "candidate_ids": candidate_ids,
              "model_run": True, "trained": False,
              "data_pretraining_contamination_unknown": True,
              "text": {}, "facts": {}, "complete": False}
    write(evidence / "partial.json", result)

    counter = [0]

    try:
        with GpuLock(timeout=20):
            ensure_within(deadline, "model load")
            model = module.OuroForCausalLM.from_pretrained(
                str(asset), local_files_only=True, use_safetensors=True,
                torch_dtype=torch.bfloat16, attn_implementation=config["attention"]).eval().to("cuda")
            assert not model.training
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            handles = [layer.register_forward_hook(lambda *a: counter.__setitem__(0, counter[0] + 1))
                       for layer in model.model.layers]

            def forward(ids, depth):
                ensure_within(deadline, f"forward depth={depth}")
                model.config.total_ut_steps = depth
                model.model.total_ut_steps = depth
                counter[0] = 0
                tensor = torch.tensor([ids], dtype=torch.long, device="cuda")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tick = time.perf_counter()
                logits = model(tensor, use_cache=False, exit_at_step=depth - 1).logits
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                calls = counter[0]
                expected = config["num_hidden_layers"] * depth
                if calls != expected:
                    raise ValueError(f"block calls {calls} != {expected} at depth {depth}")
                if not torch.isfinite(logits).all().item():
                    raise ValueError(f"non-finite logits at depth {depth}")
                return logits, {"actual_block_calls": calls, "expected_block_calls": expected,
                                "input_tokens": len(ids), "seconds": seconds,
                                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                                "use_cache": False}

            def run_split(split):
                result["text"][split] = []
                for case in text_sets[split]:
                    row = {"id": case["id"], "offset": case["offset"],
                           "read_sha256": case["read_sha256"], "arms": {}}
                    for depth in config["depths"]:
                        logits, cost = forward(case["input_ids"], depth)
                        labels = torch.tensor(case["input_ids"][1:], device="cuda")
                        losses = torch.nn.functional.cross_entropy(
                            logits[0, :-1].float(), labels, reduction="none")
                        row["arms"][str(depth)] = {"nll_per_token": losses.mean().item(),
                                                   "target_count": labels.numel(), **cost}
                        record("text_arm", {"split": split, "case_id": case["id"],
                                            "depth": depth, "metrics": row["arms"][str(depth)]})
                        del logits, losses
                    result["text"][split].append(row)
                result["facts"][split] = []
                for case in fact_sets[split]:
                    row = {"id": case["id"], "answer": case["answer"],
                           "supported": case["supported"], "arms": {}}
                    for depth in config["depths"]:
                        logits, cost = forward(case["input_ids"], depth)
                        log_probs = torch.log_softmax(logits[0, -1].float(), dim=-1)
                        candidate_logits = logits[0, -1, candidate_ids].float().tolist()
                        prediction = max(range(5), key=lambda i: candidate_logits[i])
                        answer_index = ANSWERS.index(case["answer"])
                        row["arms"][str(depth)] = {
                            "candidate_logits": candidate_logits,
                            "prediction": ANSWERS[prediction],
                            "correct": prediction == answer_index,
                            "target_absolute_nll": -log_probs[candidate_ids[answer_index]].item(),
                            **cost}
                        record("fact_arm", {"split": split, "case_id": case["id"],
                                            "depth": depth, "metrics": row["arms"][str(depth)]})
                        del logits, log_probs
                    result["facts"][split].append(row)
                write(evidence / "partial.json", result)

            with torch.inference_mode():
                # 1) DEV 全量
                run_split("dev")

                # 2) DEV 健康门（参数化，不写字面量 "4"）
                gate_depth = config["health_gate_depth"]
                known = [r for r in result["facts"]["dev"] if r["supported"]]
                successes = sum(r["arms"][str(gate_depth)]["correct"] for r in known)
                null = max(sum(r["answer"] == label for r in known) for label in ANSWERS) / len(known)
                interval = wilson(successes, len(known))
                health = interval[0] > null
                result["health_gate"] = {"depth": gate_depth, "split": "dev",
                                         "correct": successes, "n": len(known),
                                         "accuracy": successes / len(known),
                                         "wilson95": interval,
                                         "majority_null": null, "passed": health}
                record("health_gate", result["health_gate"])

                # 3) DEV 锚点：depth=4 必须复现旧实验逐例 NLL
                anchors = {"dev": anchor_reproduced(
                    {r["id"]: r["arms"]["4"]["nll_per_token"] for r in result["text"]["dev"]},
                    old_anchor["dev"], config["anchor_tolerance"])}
                result["anchor_reproduction"] = anchors
                record("anchor_reproduction_dev", anchors["dev"])
                write(evidence / "anchors-dev.json", anchors)

                # 4) 停手规则
                if not anchors["dev"]["pass"]:
                    result["stopped_reason"] = ("DEV anchor reproduction failed: depth-4 does not "
                                                "match 20261114; TEST not executed")
                elif not health:
                    result["stopped_reason"] = "DEV health gate failed; TEST not executed"
                write(evidence / "dev-stage.json", result)

                # 5) 仅当两道门都过才读 TEST
                if not result.get("stopped_reason"):
                    ensure_within(deadline, "build_test_samples")
                    text_sets["test"], fact_sets["test"] = build_test_samples(config, encode)
                    run_split("test")
                    anchors["test"] = anchor_reproduced(
                        {r["id"]: r["arms"]["4"]["nll_per_token"] for r in result["text"]["test"]},
                        old_anchor["test"], config["anchor_tolerance"])
                    record("anchor_reproduction_test", anchors["test"])
                    write(evidence / "anchors.json", anchors)
                    if not anchors["test"]["pass"]:
                        result["stopped_reason"] = ("TEST anchor reproduction failed: depth-4 does "
                                                    "not match 20261114")
                    else:
                        result["summary"] = summarize(result["text"], result["facts"], config)
                        result["complete"] = True
            for handle in handles:
                handle.remove()
            del model
            torch.cuda.empty_cache()
    except Exception as error:
        result["error"] = repr(error)
        if isinstance(error, TimeoutError):
            result["stopped_reason"] = f"wall-clock budget exhausted: {error}"
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        result["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        journal.close()
        write(evidence / "partial.json", result)
        write(result_path, result)
    print(json.dumps({"complete": result["complete"],
                      "elapsed_seconds": result["elapsed_seconds"],
                      "anchor": result.get("anchor_reproduction"),
                      "health": result.get("health_gate")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
