"""一键就绪检查：不做 GPU、不取锁、不加载真权重。

回答两个问题：
  1) 代码与证据链本身是否齐备（全部可离线核）；
  2) 还缺什么才能真的进卡（绑定 / 提交 / 授权 JSON）。

退出码 0 表示“代码就绪，只剩外部放门”；1 表示代码层有硬缺失。
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]  # .scratch -> 2.1.3-repeating -> 2-depth -> axes -> 项目根
CONTRACT = ["README.md", "PROTOCOL.md", "config.json", "run.py", "study.py", "test_study.py", ".gitattributes"]
OPTIONAL = ["probe_wide_depth.py", "verify_sample_parity.py", "extrapolate_cost.py"]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    hard_failures = []
    warnings = []
    info = {}

    print("== 1. 契约文件存在与 hash ==")
    hashes = {}
    for name in CONTRACT:
        path = HERE / name
        if not path.exists():
            hard_failures.append(f"missing contract file {name}")
            print(f"  {name}: MISSING")
            continue
        hashes[name] = sha(path)
        print(f"  {name}: {hashes[name][:16]}…")
    info["contract_sha256"] = hashes

    print("\n== 2. 辅助证据文件 ==")
    for name in OPTIONAL:
        exists = (HERE / name).exists()
        print(f"  {name}: {'present' if exists else 'MISSING'}")
        if not exists:
            warnings.append(f"optional helper missing: {name}")
    for name in ("probe_wide_depth.json", "cost-extrapolation.json"):
        path = HERE / name
        print(f"  {name}: {'present' if path.exists() else 'MISSING'}")
        if not path.exists():
            warnings.append(f"recorded CPU evidence missing: {name}")

    print("\n== 3. 结果路径必须未被占用（拒绝覆盖纪律）==")
    for name in ("results.json", "evidence/measurements.jsonl", "evidence/partial.json"):
        path = HERE / name
        exists = path.exists()
        print(f"  {name}: {'PRESENT (run would refuse)' if exists else 'free'}")
        if exists:
            hard_failures.append(f"result path already occupied: {name}")

    print("\n== 4. 配置自检 ==")
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    checks = {
        "depths == [4, 8]": config.get("depths") == [4, 8],
        "anchor_depth == 4": config.get("anchor_depth") == 4,
        "trained_total_ut_steps == 4": config.get("trained_total_ut_steps") == 4,
        "max_seconds <= 120": config.get("max_seconds", 999) <= 120,
        "use_cache False": config.get("use_cache") is False,
        "health_gate_depth in depths": config.get("health_gate_depth") in config.get("depths", []),
        "num_hidden_layers == 24": config.get("num_hidden_layers") == 24,
    }
    for label, ok in checks.items():
        print(f"  {label}: {'OK' if ok else 'FAIL'}")
        if not ok:
            hard_failures.append(label)

    print("\n== 5. 外部前置（本文件不代做）==")
    binding = HERE / "prereg_binding.json"
    print(f"  prereg_binding.json: {'present' if binding.exists() else 'MISSING — run would refuse'}")
    if not binding.exists():
        warnings.append("need tools/prereg_bind.py before any GPU run")
    print("  committed contract blobs: 需要 parent 提交后由授权 JSON 指定 source_commit")
    print("  authorization JSON: 由上级发；run.py 会核 allow_gpu/experiment/<=120s/hash/commit")

    print("\n== 6. 解释器与权重位置（只探存在，不加载）==")
    interp = ROOT / ".tmp/ouro-venv310-cu128/Scripts/python.exe"
    weight = ROOT / ".tmp/ouro-1.4b/574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
    enwik8 = ROOT / ".tmp/enwik8"
    for label, path in (("interpreter", interp), ("ouro asset dir", weight), ("enwik8", enwik8)):
        print(f"  {label}: {'present' if path.exists() else 'MISSING'} ({path})")
        if not path.exists():
            hard_failures.append(f"missing {label}")
    lock = Path("D:/tmp/pathlm_gpu.lock")
    print(f"  GPU lock dir: {'HELD' if lock.exists() else 'free'}")
    if lock.exists():
        warnings.append("GPU lock currently held by another job")

    print("\n== 7. 单元测试与样本对齐（只跑纯 CPU 部分）==")
    python = sys.executable
    for label, argv, cwd in (
        ("unittest", [python, "-X", "utf8", "-m", "unittest", "test_study"], HERE),
        ("sample parity", [python, "-X", "utf8", "verify_sample_parity.py"], HERE),
    ):
        if not Path(argv[-1]).exists() and argv[-1] not in ("test_study",):
            print(f"  {label}: SKIP (file missing)")
            continue
        done = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True)
        tail = (done.stderr or done.stdout).strip().splitlines()
        print(f"  {label}: exit {done.returncode} | {tail[-1] if tail else ''}")
        if done.returncode != 0:
            hard_failures.append(f"{label} failed")

    print("\n== 结论 ==")
    if hard_failures:
        print("NOT READY (hard)")
        for item in hard_failures:
            print("  -", item)
    else:
        print("CODE READY — 只剩外部放门（binding / commit / authorization）")
    if warnings:
        print("warnings:")
        for item in warnings:
            print("  -", item)
    payload = {"hard_failures": hard_failures, "warnings": warnings, "contract_sha256": hashes,
               "gpu_started": False, "lock_taken": False, "weights_loaded": False}
    (HERE / "ready-check.json").write_bytes(
        (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return 1 if hard_failures else 0


if __name__ == "__main__":
    sys.exit(main())
