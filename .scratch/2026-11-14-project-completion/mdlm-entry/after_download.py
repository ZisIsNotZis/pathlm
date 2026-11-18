"""Run the post-download chain in order, stopping at the first failure.

Chain (each step is an existing, already-tested entry point):
  1. safetensors_loadcheck.py  -> structural check of the real weight file (rc 0 required)
  2. health_mdlm.py --weights  -> five gates + CPU smoke   (rc 0 required)

Why a runner: after an hour of waiting, a hand-typed command line is where
mistakes happen. This refuses to start unless the file exists at the exact
expected byte count, and it never writes over an existing output file.

No GPU is touched by this chain (health_mdlm reports device_used_by_this_gate=cpu),
so it does not need the GPU lock and can run alongside the GPU queue.

usage:  python -X utf8 after_download.py [--dry-run]
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
WEIGHTS = os.path.join(HERE, "weights", "model.safetensors")
EXPECTED_BYTES = 678_522_728

STEPS = [
    ("loadcheck", ["safetensors_loadcheck.py"], None),
    ("health", ["health_mdlm.py",
                "--weights", os.path.join("weights", "model.safetensors"),
                "--out", "health-real.json",
                "--smoke-out", "cpu-smoke-real.json"],
     ["health-real.json", "cpu-smoke-real.json"]),
]


def fail(msg):
    print(json.dumps({"status": "BLOCKED", "blocker": msg}, indent=2))
    return 2


def main(argv):
    dry = "--dry-run" in argv

    if not os.path.exists(WEIGHTS):
        part = WEIGHTS + ".part"
        size = os.path.getsize(part) if os.path.exists(part) else None
        return fail(f"weights/model.safetensors missing"
                    f" (part={size}/{EXPECTED_BYTES})")
    size = os.path.getsize(WEIGHTS)
    if size != EXPECTED_BYTES:
        return fail(f"size mismatch: {size} != {EXPECTED_BYTES}")

    for name, _argv, outputs in STEPS:
        for out in outputs or []:
            if os.path.exists(os.path.join(HERE, out)):
                return fail(f"refusing to overwrite existing output: {out}")

    report = {"status": "running", "steps": []}
    for name, step_argv, outputs in STEPS:
        cmd = [PY, "-X", "utf8", "-u"] + step_argv
        print(f"\n=== step: {name}\n=== cmd: {' '.join(cmd)}", flush=True)
        if dry:
            report["steps"].append({"step": name, "dry_run": True})
            continue
        t0 = time.time()
        p = subprocess.run(cmd, cwd=HERE)
        dt = round(time.time() - t0, 2)
        entry = {"step": name, "returncode": p.returncode, "seconds": dt}
        report["steps"].append(entry)
        print(f"=== step {name} rc={p.returncode} in {dt}s", flush=True)
        if p.returncode != 0:
            report["status"] = "failed"
            report["failed_step"] = name
            print(json.dumps(report, indent=2))
            return p.returncode

    report["status"] = "dry_run_ok" if dry else "chain_ok"
    print("\n" + json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
