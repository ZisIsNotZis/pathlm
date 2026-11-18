"""首轮仅短健康与两次承接；需真实绑定、root信号及同进程GPU锁。"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from rolling import Adapter, digest
from tasks import cohort, Scorer

CONTRACT_FILES = ("README.md", "config.json", "rolling.py", "tasks.py", "run.py",
                  "test_rolling.py", "test_author_interface.py", ".gitattributes")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_arms(config, adapter, encode, scorer, payload, checkpoint):
    """四臂执行计划。抽成独立函数，使超时/健康门语义能用 Fake 模型在 CPU 上真跑。

    单段满上下文先做健康门；不过就停并只声称短健康适用性。其余三臂共享
    同一 score()/ingest()，仅 reset 的 document_id 与 tasks 提供的文本不同。
    """
    def score(prefix, candidates, state):
        prefix_ids = encode(prefix)
        candidate_ids = [encode(" " + value, False) for value in candidates]
        assert len(prefix_ids) + max(map(len, candidate_ids)) <= config["max_input_tokens"]
        result = adapter.score(prefix_ids, candidate_ids, state)
        return {**result, "prefix_token_ids": prefix_ids, "candidate_token_ids": candidate_ids}

    def query(index, mode, state):
        message = scorer.request("input", (index, mode, "query"))
        row = score(message["text"], message["candidates"], state)
        scorer.request("record", (index, mode, row))
        del row, message

    def ingest(index, mode, state, part):
        message = scorer.request("input", (index, mode, part))
        ids = encode(message["text"])
        assert len(ids) <= config["max_input_tokens"]
        result, audit = adapter.ingest(ids, state)
        del ids, message
        return result, audit

    for index in range(config["dev_streams"]):
        message = scorer.request("input", (index, "full_context", None))
        row = score(message["text"], message["candidates"], adapter.reset("full"))
        scorer.request("record", (index, "full_context", row))
        del message, row
        checkpoint()
    payload["full_context_summary"] = scorer.request("summary", "full_context")
    if not payload["full_context_summary"]["health_pass"]:
        payload["stop_reason"] = "short_same_weight_task_unhealthy_no_long_memory_claim"
        payload["complete"] = True
        checkpoint()
        return payload
    for index in range(config["dev_streams"]):
        state = adapter.reset(str(index))
        for part in range(2):
            state, audit = ingest(index, "streamed", state, part)
            payload["state_audits"].append(audit)
        query(index, "streamed", state)
        del state
        reset_state = adapter.reset("reset")
        for part in range(2):
            reset_state, audit = ingest(index, "reset", adapter.reset("reset"), part)
        query(index, "reset", reset_state)
        del reset_state
        donor = adapter.reset("donor")
        for part in range(2):
            donor, audit = ingest(index, "donor", donor, part)
        query(index, "donor", donor)
        del donor, audit
        checkpoint()
    for name in ("streamed", "reset", "donor"):
        payload[name + "_summary"] = scorer.request("summary", name)
    payload["dev_only_threshold"] = scorer.request("threshold", config)
    payload["confirmatory_risk_claim"] = None
    payload["complete"] = True
    return payload


def execute(config, adapter, encode, scorer, payload, checkpoint):
    """包一层异常语义：超时或任何失败都不得留下 complete=True，且必须留原因。"""
    try:
        return run_arms(config, adapter, encode, scorer, payload, checkpoint)
    except BaseException as error:
        payload["error"] = {"type": type(error).__name__, "message": str(error)}
        checkpoint()
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--approval")
    p.add_argument("--out")
    args = p.parse_args()
    config = json.loads((HERE / "config.json").read_text(encoding="utf8"))
    if args.prepare:
        print(json.dumps({"config": config, "dev": cohort("dev", config["dev_streams"]),
                          "contract_files": CONTRACT_FILES}, ensure_ascii=False, indent=2))
        return
    if not args.approval or not args.out:
        p.error("execution requires --approval and --out")
    out = Path(args.out).resolve()
    if not out.is_relative_to(HERE / "evidence"):
        raise ValueError("output must be a new evidence directory")
    approval = json.loads(Path(args.approval).read_text(encoding="utf8"))
    assert approval["experiment"] == HERE.relative_to(ROOT).as_posix()
    assert approval["gpu_wall_budget_seconds"] == config["gpu_budget_seconds"] == 300
    assert all(approval.get(k) is True for k in
               ("implementation_accepted", "runtime_accepted", "assets_verified"))
    from tools import prereg_bind
    assert prereg_bind.require(HERE) == 0
    binding = json.loads((HERE / "prereg_binding.json").read_text(encoding="utf8"))
    for name in CONTRACT_FILES:
        assert sha(HERE / name) == approval["code_sha256"][name] == binding["contract_files"][name], name
    runtime = ROOT / config["runtime_dir"]
    for name in ("opt_adapter.py", "safe_loader.py", "author-source-manifest.json", "weight-manifest.json"):
        assert sha(runtime / name) == approval["runtime_sha256"][name], name
    lock = Path("D:/tmp/pathlm_gpu.lock/holder_pid") if os.name == "nt" else Path("/tmp/pathlm_gpu.lock/holder_pid")
    assert lock.exists() and int(lock.read_text()) == os.getpid(), "same-process root GPU lock required"
    out.mkdir(parents=True, exist_ok=False)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(runtime))
    from safe_loader import load_rmt
    from opt_adapter import ASSET
    from transformers import AutoTokenizer
    payload = {"complete": False, "scientific_scope": "short_health_not_long_memory",
               "resolved_config": config, "approval_sha256": sha(args.approval),
               "state_audits": [], "gpu_seconds": 0,
               "used_code_sha256": {str((HERE/n).relative_to(ROOT).as_posix()): sha(HERE/n) for n in CONTRACT_FILES},
               "runtime_sha256": approval["runtime_sha256"],
               "model_revision": config["revision"], "test_split_accessed": False}
    deadline = None
    started = None
    model = adapter = None
    scorer = Scorer(config["dev_streams"], out, HERE, ROOT)

    def checkpoint():
        if started is not None:
            payload["gpu_seconds"] = time.monotonic() - started
        scorer.request("save", payload)

    def budget():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("root five-minute GPU stage exhausted; no automatic retry")

    def encode(text, special=True):
        return tokenizer.encode(text, add_special_tokens=special)

    try:
        model, loader_evidence = load_rmt(torch.bfloat16)
        model.requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(str(ASSET), local_files_only=True, use_fast=True)
        assert torch.cuda.is_available()
        started = time.monotonic()
        deadline = started + config["gpu_budget_seconds"]
        torch.cuda.reset_peak_memory_stats()
        model.to("cuda")
        budget()
        adapter = Adapter(model, deadline=budget)
        payload["loader"] = loader_evidence
        # 只有CPU scorer持有完整fixture。模型进程每次接一个消息，立即评分/删除。
        execute(config, adapter, encode, scorer, payload, checkpoint)
    except BaseException:
        # execute 已在抛前写入 error 与 checkpoint；此处不重复写，只将异常送出。
        raise
    finally:
        if started is not None:
            torch.cuda.synchronize()
            payload["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            payload["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        adapter = None
        model = None
        gc.collect()
        if started is not None:
            torch.cuda.empty_cache()
        try:
            checkpoint()
        finally:
            scorer.close()


if __name__ == "__main__":
    main()
