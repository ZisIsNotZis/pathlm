"""阶段A事实清单：只读，不导 torch/transformers，不改任何文件。"""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(r"D:/vibe/pathlm")
EXP = ROOT / "axes/1-time/1.1.4.1-explicit-memory/experiments/20261114-rolling-memory-control"
RUNTIME = ROOT / ".scratch/2026-11-14-project-completion/memory-runtime"
LOCK = ROOT / ".scratch/2026-11-13-gpu-resume/environment/gpu_lock.py"
OLD = EXP / "evidence/fourarm-2026-11-18T0943Z/results.json"
CONTRACT = ("README.md", "config.json", "rolling.py", "tasks.py", "run.py",
            "test_rolling.py", "test_author_interface.py", ".gitattributes")
RUNTIME_FILES = ("opt_adapter.py", "safe_loader.py", "author-source-manifest.json",
                 "weight-manifest.json")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


print("# contract files (original 8)")
for n in CONTRACT:
    p = EXP / n
    b = p.read_bytes()
    print(n, len(b), sha(p), "crlf", b.count(b"\r\n"))

print("\n# old results.json")
b = OLD.read_bytes()
print("bytes", len(b), "sha", sha(OLD))
old = json.loads(b)
print("top keys", sorted(old))
print("arm row counts", {k: len(old[k]) for k in ("full_context", "streamed", "reset", "donor") if k in old})
print("one row keys", sorted(old["full_context"][0]))
print("complete", old.get("complete"), "stop_reason", old.get("stop_reason"),
      "scientific_scope", old.get("scientific_scope"))

print("\n# runtime 4 files")
for n in RUNTIME_FILES:
    p = RUNTIME / n
    b = p.read_bytes()
    print(n, len(b), sha(p), "crlf", b.count(b"\r\n"))

print("\n# gpu_lock.py")
print("exists", LOCK.exists(), "bytes", LOCK.stat().st_size if LOCK.exists() else None,
      "sha", sha(LOCK) if LOCK.exists() else None)

print("\n# ASSET dir from opt_adapter")
src = (RUNTIME / "opt_adapter.py").read_text(encoding="utf8")
for line in src.splitlines():
    if "ASSET" in line and "=" in line and "def " not in line:
        print("  ", line.strip())

print("\n# python")
print(sys.version)
print("executable", sys.executable)
