"""四臂完形口径（v3）：复用原 Scorer/Adapter，只把 query 从句改成完形句。

与原 experiments/20261114-rolling-memory-control/run.py 的差异**仅一处**：
  - 原 full_context 臂：prefix = "".join(chunks) + private["query"]
    （private["query"] = "Question: What is the current color of {key}?\nAnswer:"）
  - 本驱动：full_record 臂：prefix = "".join(chunks) + cloze(key)
    cloze(key) = "The current color of {key} is"
四臂（shared candidates、单 token logp、逐候选 clone 评分）沿用原设计：
  real_state   = 两段真摄入后保留 50 槽（原来 "streamed"）
  reset        = 每边界 reset 后摄入（原来 "reset"）
  source_switch= 配对换来源（原来 "donor"）
  full_record  = 单段完整记录（原来 "full_context"，唯一改动的是 query 句）

原 8 个契约文件、原 results.json、原 evidence 目录一律不写。

两种模式：
  --selfcheck --device cpu   假模型（不加载权重）验证结构与 JSON schema
  --device cuda              必须凭父路径签发的 approval-fourarm-cloze-v3.json
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = Path(r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/experiments/20261114-rolling-memory-control")
ROOT = Path(r"D:/vibe/pathlm")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))  # 只 import 原 rolling/tasks，不改它们
sys.path.insert(0, str(HERE))  # 协议等价的四臂 scorer（改 query/臂名，不动 tasks.py）

from rolling import Adapter  # noqa: E402
from tasks import EVENTS, cohort, summarize  # noqa: E402
from _fourarm_scorer import Scorer as FourArmScorer  # noqa: E402

# 原 8 契约文件（sha 必须与 prereg_binding.json 一致；本驱动不写它们）
CONTRACT = ("README.md", "config.json", "rolling.py", "tasks.py", "run.py",
            "test_rolling.py", "test_author_interface.py", ".gitattributes")
BINDING = json.loads((EXP / "prereg_binding.json").read_text(encoding="utf8"))
RUNTIME_FILES = ("opt_adapter.py", "safe_loader.py", "author-source-manifest.json",
                 "weight-manifest.json")
CONFIG = json.loads((EXP / "config.json").read_text(encoding="utf8"))
ASSET = ROOT / ".tmp/rmt-2.7b-8k/1b36f19029009cf14ad4f3b60fc4790dc857d486"
OLD = EXP / "evidence/fourarm-2026-11-18T0943Z/results.json"
OLD_SHA = "c8297d3e5065509b93ddebbb862b99ac6ac25c4d46fc4cfebc4e6377a8fcadf8"

DRIVER_REL = "axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/run_fourarm_cloze.py"
PREFLIGHT_REL = "axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/_cpu_preflight_fourarm.py"
SCORER_REL = "axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/_fourarm_scorer.py"
BOUND_FILES = (DRIVER_REL, PREFLIGHT_REL, SCORER_REL)
LOCK = Path("D:/tmp/pathlm_gpu.lock/holder_pid") if os.name == "nt" else Path("/tmp/pathlm_gpu.lock/holder_pid")

BUDGET_SECONDS = 300.0
VALS = ("red", "blue", "green", "unknown")
ARMS = ("full_record", "real_state", "reset", "source_switch")
SCOPE = "dev_instrument_fourarm_cloze_not_confirmatory"


def cloze(key):
    """唯一改动点：完形句，与原 v2 探针 nat_query 逐字一致（"is" 后无空格）。"""
    return f"The current color of {key} is"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(out_path, payload):
    body = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(body + "\n", encoding="utf-8", newline="\n")
    return out_path.read_bytes()


# ---------------------------------------------------------------- 四臂执行

def run_arms(config, adapter, encode, scorer, payload, checkpoint):
    """四臂：full_record / real_state / reset / source_switch。

    与原 run.run_arms 的控制流一一对应，只把 full 臂的 query 换成 cloze。
    raw 可答与未知误答在 scoring 进程内分列统计（summarize 已按 event 分组）。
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

    # 臂 4 full_record：单段完整记录 + 完形 query，state=None（等价 reset("full")）
    for index in range(config["dev_streams"]):
        message = scorer.request("input", (index, "full_record", None))
        row = score(message["text"], message["candidates"], adapter.reset("full"))
        scorer.request("record", (index, "full_record", row))
        del message, row
        checkpoint()
    payload["full_record_summary"] = scorer.request("summary", "full_record")
    # 健康门：与原契约一致，full 记录口径不过就不跑长臂。
    # 仅 selfcheck（假模型）设 skip_health_gate 以验证四臂结构；真实运行永不开。
    if not config.get("skip_health_gate") and not payload["full_record_summary"]["health_pass"]:
        payload["stop_reason"] = "full_record_cloze_unhealthy_no_rolling_claim"
        payload["complete"] = True
        checkpoint()
        return payload

    # 臂 1 real_state / 臂 2 reset / 臂 3 source_switch
    for index in range(config["dev_streams"]):
        state = adapter.reset(str(index))
        for part in range(2):
            state, audit = ingest(index, "real_state", state, part)
            payload["state_audits"].append(audit)
        query(index, "real_state", state)
        del state
        reset_state = adapter.reset("reset")
        for part in range(2):
            reset_state, audit = ingest(index, "reset", adapter.reset("reset"), part)
        query(index, "reset", reset_state)
        del reset_state
        donor = adapter.reset("donor")
        for part in range(2):
            donor, audit = ingest(index, "source_switch", donor, part)
        query(index, "source_switch", donor)
        del donor, audit
        checkpoint()
    for name in ("real_state", "reset", "source_switch"):
        payload[name + "_summary"] = scorer.request("summary", name)
    payload["dev_only_threshold"] = scorer.request("threshold", config)
    payload["confirmatory_risk_claim"] = None
    payload["complete"] = True
    return payload


def execute(config, adapter, encode, scorer, payload, checkpoint):
    try:
        return run_arms(config, adapter, encode, scorer, payload, checkpoint)
    except BaseException as error:
        payload["error"] = {"type": type(error).__name__, "message": str(error)}
        checkpoint()
        raise


# ---------------------------------------------------------------- selfcheck
class FakeOutput:
    def __init__(self, **fields):
        self._fields = fields

    def __getattr__(self, name):
        return self._fields[name]

    def __iter__(self):
        return iter(self._fields)

    def keys(self):
        return self._fields.keys()

    def __getitem__(self, name):
        return self._fields[name]


class FakeModel:
    """CPU 假模型：不加载权重，只保证 shape/dtype/softprompt 契约。"""

    def __init__(self, vocab=64, summary_length=50):
        import torch
        self.torch = torch
        self.vocab = vocab
        self.summary_length = summary_length
        self.calls = 0
        self.p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def parameters(self):
        yield self.p

    def forward(self, ids, softprompt=None, output_softprompt=True, **kwargs):
        import math
        torch = self.torch
        self.calls += 1
        n = int(ids.shape[1])
        base = int(ids[0, -1].item()) % 97
        rows = []
        for pos in range(n):
            s = (base * 131 + pos * 17) % 1009
            rows.append([math.sin((s + i) * 0.37) for i in range(self.vocab)])
        logits = torch.tensor([rows], dtype=torch.float32)
        if softprompt is None:
            hidden = torch.ones(1, 1, 4) * base
        else:
            hidden = torch.ones(1, 1, 4) * (base + float(softprompt.sum()))
        sp = None
        if output_softprompt:
            sp = hidden.expand(1, self.summary_length, 4).clone()
        return FakeOutput(logits=logits, softprompt=sp)

    __call__ = forward

def encode_with(tok):
    def encode(text, special=True):
        return tok.encode(text, add_special_tokens=special)
    return encode


class SimpleTokenizer:
    """selfcheck 用的确定性伪 tokenizer：按空白切词、每词 1 个 id。

    必须词级而非字符级：Adapter.score 硬要求四候选 token 长度相等
    （真 tokenizer 下 " red/ blue/ green/ unknown" 都是 1 token，preflight p3 已验）。
    """

    def __init__(self, vals=VALS):
        self.vals = vals

    def encode(self, text, add_special_tokens=True):
        words = [w for w in text.split(" ") if w]
        ids = [1 + (int.from_bytes(hashlib.sha256(w.encode("utf8")).digest()[:2], "big") % 60)
               for w in words]
        if add_special_tokens:
            ids = [1] + ids
        return ids or [1]

def expected_candidate_ids(tok, vals=VALS):
    return [tok.encode(" " + v, add_special_tokens=False) for v in vals]


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--selfcheck", action="store_true")
    p.add_argument("--approval")
    p.add_argument("--out")
    args = p.parse_args()

    if args.selfcheck:
        return run_selfcheck(args)
    if args.device != "cuda":
        p.error("real run requires --device cuda")
    if not args.approval or not args.out:
        p.error("execution requires --approval and --out")
    return run_cuda(args)


def run_selfcheck(args):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = {"mode": "selfcheck_cpu_fake_model", "device": "cpu",
              "selfcheck": True, "not_human_acceptance": True, "confirmatory": False,
              "test_split_accessed": False, "scientific_scope": "selfcheck_only"}
    tok = SimpleTokenizer()
    encode = encode_with(tok)
    config = dict(CONFIG)
    config["dev_streams"] = 8  # 8 条即可覆盖四种 event 各 2
    config["skip_health_gate"] = True  # 仅 selfcheck：假模型必不过健康门，要验四臂结构
    model = FakeModel(vocab=64, summary_length=CONFIG["summary_length"])
    adapter = Adapter(model, summary_length=CONFIG["summary_length"])
    payload = {"complete": False, "state_audits": [], "gpu_seconds": 0}
    scorer = FourArmScorer(config["dev_streams"])
    try:
        execute(config, adapter, encode, scorer, payload, lambda: None)
        dumped = scorer.request("dump")
    finally:
        scorer.close()
    report["complete"] = payload["complete"]
    report["stop_reason"] = payload.get("stop_reason")
    report["row_counts"] = {k: len(v) for k, v in dumped["rows"].items()}
    report["state_audits"] = len(payload["state_audits"])
    report["summaries"] = {k: payload.get(k + "_summary") for k in ARMS}
    report["analysis"] = dumped["analysis"]
    report["candidate_ids"] = expected_candidate_ids(tok)
    events = [c["private"]["event"] for c in cohort("dev", config["dev_streams"])]
    report["events"] = sorted(set(events))
    report["event_counts"] = {e: events.count(e) for e in EVENTS}
    out = Path(args.out or HERE / "selfcheck-fourarm-cpu.json")
    raw = write_json(out, report)
    print(json.dumps({"out": str(out), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                      "row_counts": report["row_counts"], "complete": report["complete"],
                      "stop_reason": report["stop_reason"]}, ensure_ascii=False, indent=2))
    return 0


def run_cuda(args):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    approval = json.loads(Path(args.approval).read_text(encoding="utf8"))
    assert approval.get("single_run") is True
    assert approval["experiment"] == DRIVER_REL
    assert approval["scope"] == SCOPE, approval.get("scope")
    assert approval["gpu_wall_budget_seconds"] == int(CONFIG["gpu_budget_seconds"])
    for name in ("implementation_accepted", "runtime_accepted", "assets_verified"):
        assert approval[name] is True, name
    # 原 8 契约文件不得被改：与 prereg 绑定一致
    for name in CONTRACT:
        assert sha(EXP / name) == BINDING["contract_files"][name], name
        assert sha(EXP / name) == approval["contract_sha256"][name], name
    # 新驱动 + preflight
    for rel in BOUND_FILES:
        assert sha(ROOT / rel) == approval["code_sha256"][rel], rel
    runtime = ROOT / approval["runtime_dir"]
    for name in RUNTIME_FILES:
        assert sha(runtime / name) == approval["runtime_sha256"][name], name
    # p2：旧读数未被改
    assert sha(OLD) == OLD_SHA == approval["p2_old_results_sha256"]
    # 同进程根 GPU 锁：gpu_lock.py 用 runpy 在本 pid 内执行驱动，holder_pid 必须是本进程
    assert LOCK.exists() and int(LOCK.read_text(encoding="ascii").strip()) == os.getpid(), \
        "same-process root GPU lock required"
    # 解释器必须能跑 OPT 4.28.1（由父单绑定的 runtime 检查保证），这里只核 CUDA
    assert torch.cuda.is_available()
    import transformers
    assert transformers.__version__ == approval["transformers_version"], transformers.__version__

    from importlib import import_module
    sys.path.insert(0, str(runtime))
    safe_loader = import_module("safe_loader")
    tokenizer_mod = import_module("transformers")

    out = Path(args.out).resolve()
    assert not (out / "fourarm-cloze-v3.json").exists(), "refusing to overwrite prior artifact"
    out.mkdir(parents=True, exist_ok=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    payload = {
        "complete": False,
        "error": None,
        "stop_reason": None,
        "scientific_scope": SCOPE,
        "confirmatory": False,
        "not_human_acceptance": True,
        "test_split_accessed": False,
        "device": "cuda",
        "arm_names": list(ARMS),
        "query_template": "The current color of {key} is",
        "resolved_config": CONFIG,
        "approval_sha256": sha(args.approval),
        "state_audits": [],
        "gpu_seconds": 0,
        "used_code_sha256": {rel: sha(ROOT / rel) for rel in BOUND_FILES},
        "contract_sha256": {n: sha(EXP / n) for n in CONTRACT},
        "runtime_sha256": approval["runtime_sha256"],
        "old_results_sha256": sha(OLD),
        "model_revision": CONFIG["revision"],
        "transformers_version": transformers.__version__,
    }

    started = None
    deadline = None
    model = adapter = None
    scorer = FourArmScorer(CONFIG["dev_streams"])

    def checkpoint():
        if started is not None:
            payload["gpu_seconds"] = time.monotonic() - started
        write_json(out / "fourarm-cloze-v3.json", payload)

    def budget():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("five-minute GPU stage exhausted; no automatic retry")

    def encode(text, special=True):
        return tokenizer.encode(text, add_special_tokens=special)

    try:
        model, loader_evidence = safe_loader.load_rmt(torch.bfloat16)
        model.requires_grad_(False)
        tokenizer = tokenizer_mod.AutoTokenizer.from_pretrained(
            str(ASSET), local_files_only=True, use_fast=True)
        started = time.monotonic()
        deadline = started + BUDGET_SECONDS
        torch.cuda.reset_peak_memory_stats()
        model.to("cuda")
        budget()
        adapter = Adapter(model, deadline=budget)
        payload["loader"] = loader_evidence
        payload["scoring_process_pid"] = scorer.process.pid
        execute(CONFIG, adapter, encode, scorer, payload, checkpoint)
    except BaseException:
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
            # 逐例对照（可答/未知误答分列、gold_rank/gold_delta）：只在正常跑完时拉取。
            if payload.get("complete") and payload.get("error") is None:
                dumped = scorer.request("dump")
                payload["row_counts"] = {k: len(v) for k, v in dumped["rows"].items()}
                payload["arm_analysis"] = dumped["analysis"]
            checkpoint()
        finally:
            scorer.close()