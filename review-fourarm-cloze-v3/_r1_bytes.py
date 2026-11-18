import hashlib, json, os, sys

PATHS = {
 "artifact": r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z/fourarm-cloze-v3.json",
 "approval": r"D:/vibe/pathlm/.scratch/2026-11-18-auth/approval-fourarm-cloze-v3.json",
 "old_results": r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/experiments/20261114-rolling-memory-control/evidence/fourarm-2026-11-18T0943Z/results.json",
 "prereg_binding": r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/experiments/20261114-rolling-memory-control/prereg_binding.json",
 "run_fourarm_cloze": r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/run_fourarm_cloze.py",
 "_fourarm_scorer": r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/_fourarm_scorer.py",
 "_cpu_preflight_fourarm": r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/_cpu_preflight_fourarm.py",
 "_cuda_one_shot": r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/_cuda_one_shot.py",
}

out = {}
for k, p in PATHS.items():
    if not os.path.exists(p):
        out[k] = {"exists": False, "path": p}
        continue
    b = open(p, "rb").read()
    st = os.stat(p)
    out[k] = {"exists": True, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
              "mtime": st.st_mtime, "path": p}
print(json.dumps(out, indent=1, ensure_ascii=False))

# also list dir of the run dir and scratch dir
for d in [r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze",
          r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z"]:
    print("\n== DIR", d)
    try:
        for n in sorted(os.listdir(d)):
            fp = os.path.join(d, n)
            print("  %-45s %s %s" % (n, os.path.getsize(fp) if os.path.isfile(fp) else "<dir>",
                  ("%.6f" % os.stat(fp).st_mtime) if os.path.isfile(fp) else ""))
    except Exception as e:
        print("  ERR", e)
