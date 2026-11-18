"""算 approval-fourarm-cloze-v3.json 的候选值（只读，不签发）。父路径自己核、自己签。"""
import hashlib
import json
from pathlib import Path

ROOT = Path(r"D:/vibe/pathlm")
HERE = Path(__file__).resolve().parent
EXP = ROOT / "axes/1-time/1.1.4.1-explicit-memory/experiments/20261114-rolling-memory-control"
RUNTIME_REL = ".scratch/2026-11-14-project-completion/memory-runtime"
CONTRACT = ("README.md", "config.json", "rolling.py", "tasks.py", "run.py",
            "test_rolling.py", "test_author_interface.py", ".gitattributes")
RUNTIME_FILES = ("opt_adapter.py", "safe_loader.py", "author-source-manifest.json",
                 "weight-manifest.json")
BOUND = ("axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/run_fourarm_cloze.py",
         "axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/_cpu_preflight_fourarm.py",
         "axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/_fourarm_scorer.py")
OLD = EXP / "evidence/fourarm-2026-11-18T0943Z/results.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


cfg = json.loads((EXP / "config.json").read_text(encoding="utf8"))
proposal = {
    "_status": "DRAFT — NOT SIGNED. 父路径须亲自核 bytes/sha 后另写 approval 文件。",
    "experiment": BOUND[0],
    "scope": "dev_instrument_fourarm_cloze_not_confirmatory",
    "single_run": True,
    "gpu_wall_budget_seconds": int(cfg["gpu_budget_seconds"]),
    "implementation_accepted": None,
    "runtime_accepted": None,
    "assets_verified": None,
    "transformers_version": None,
    "runtime_dir": RUNTIME_REL,
    "contract_sha256": {n: sha(EXP / n) for n in CONTRACT},
    "code_sha256": {rel: sha(ROOT / rel) for rel in BOUND},
    "runtime_sha256": {n: sha(ROOT / RUNTIME_REL / n) for n in RUNTIME_FILES},
    "p2_old_results_sha256": sha(OLD),
}
print(json.dumps(proposal, ensure_ascii=False, indent=2))
print("\n# selfcheck artifact")
sc = HERE / "selfcheck-fourarm-cpu.json"
print(len(sc.read_bytes()), sha(sc))
