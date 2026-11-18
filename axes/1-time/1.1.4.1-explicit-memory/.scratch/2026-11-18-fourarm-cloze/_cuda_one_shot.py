"""阶段C 包装器：同一进程内持有根 GPU 锁并执行 run_fourarm_cloze.main()。

为什么必须同进程：run_fourarm_cloze.run_cuda 断言 D:/tmp/pathlm_gpu.lock/holder_pid
== os.getpid()（锁真实 pid 必须是被审查的那次运行本身）。若用 subprocess 起驱动，
持锁 pid 与驱动 pid 不同，断言必失败。故这里 gpu_lock() 获取后 runpy.run_path。

只启动一次；不重试；不覆盖旧产物（驱动自身也会拒覆盖 fourarm-cloze-v3.json）。
用法（父单签发后由 /pathlm 或本路径执行，argv 透传）：
  python _cuda_one_shot.py --device cuda --approval <abs approval.json> --out <abs dir>
"""
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "run_fourarm_cloze.py"
# gpu_lock.py 取自仓库内既有实现（各实验同一份 3570 B 组件），此处只读引用，不复写。
LOCK_MODULE_DIR = Path(r"D:/vibe/pathlm/axes/2-depth/2.1.2-skipping/experiments/2654-skipping-seqlevel-13m")
LOCK_PATH = Path("D:/tmp/pathlm_gpu.lock/holder_pid")


def _report(argv):
    """驱动 run_cuda 成功后不打印任何东西，这里从落盘产物读摘要。"""
    out = None
    for i, a in enumerate(argv):
        if a == "--out":
            out = Path(argv[i + 1])
    art = out / "fourarm-cloze-v3.json"
    if not art.exists():
        print("[one-shot] WARNING: no artifact at", art, flush=True)
        return
    raw = art.read_bytes()
    j = json.loads(raw.decode("utf-8"))
    keys = ("complete", "error", "stop_reason", "gpu_seconds", "scientific_scope",
            "confirmatory", "not_human_acceptance", "test_split_accessed",
            "approval_sha256", "old_results_sha256", "transformers_version",
            "model_revision", "scoring_process_pid", "row_counts", "peak_allocated_bytes")
    print(json.dumps({"artifact": str(art), "bytes": len(raw),
                      "sha256": hashlib.sha256(raw).hexdigest(),
                      "top_keys": list(j),
                      **{k: j.get(k) for k in keys}}, ensure_ascii=False, indent=2), flush=True)


def main():
    sys.path.insert(0, str(LOCK_MODULE_DIR))
    from gpu_lock import gpu_lock  # noqa: E402

    argv = sys.argv[1:]
    # 驱动在 cwd 内按 Path(args.out) 解析；本包装器不改 cwd。
    with gpu_lock(name="pathlm-1.1.4.1-fourarm"):
        held = int(LOCK_PATH.read_text(encoding="ascii").strip())
        assert held == os.getpid(), f"lock pid {held} != {os.getpid()}"
        print(f"[one-shot] gpu lock held by pid {held}; launching driver in-process", flush=True)
        sys.argv = [str(DRIVER)] + argv
        # 驱动文件末尾没有 `if __name__ == "__main__": main()` 守卫，runpy 只执行顶层定义，
        # 因此必须取出 globals 里的 main() 显式调用（驱动 sha 被 approval 绑定，不能改驱动）。
        g = runpy.run_path(str(DRIVER), run_name="__main__")
        rc = g["main"]()
        _report(argv)
    print("[one-shot] driver returned; lock released", flush=True)
    return 0 if rc in (None, 0) else rc


if __name__ == "__main__":
    raise SystemExit(main())
