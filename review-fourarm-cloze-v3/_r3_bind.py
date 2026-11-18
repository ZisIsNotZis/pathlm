import json, hashlib, os

ROOT = r"D:/vibe/pathlm"
SLICE = ROOT + r"/axes/1-time/1.1.4.1-explicit-memory"
EXP = SLICE + "/experiments/20261114-rolling-memory-control"
ART = SLICE + "/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z/fourarm-cloze-v3.json"
APP = ROOT + "/.scratch/2026-11-18-auth/approval-fourarm-cloze-v3.json"
PRE = EXP + "/prereg_binding.json"

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

art = json.load(open(ART, encoding="utf-8"))
app = json.load(open(APP, encoding="utf-8"))
pre = json.load(open(PRE, encoding="utf-8"))

print("approval_sha256 == real approval sha:",
      art["approval_sha256"] == sha(APP), sha(APP))

print("\n-- contract (8) --")
for name, want in app["contract_sha256"].items():
    p = EXP + "/" + name
    got = sha(p) if os.path.exists(p) else "MISSING"
    print("  %-26s app=%s art=%s disk=%s  %s" % (
        name, want == art["contract_sha256"].get(name),
        art["contract_sha256"].get(name) == got,
        got == want, "OK" if (got == want and art["contract_sha256"].get(name) == got) else "MISMATCH"))
print("  prereg_binding contract_files == approval:", pre["contract_files"] == app["contract_sha256"])
print("  prereg_binding contract_files == artifact:", pre["contract_files"] == art["contract_sha256"])

print("\n-- runtime (4) --")
rt = ROOT + "/" + app["runtime_dir"]
print("  runtime dir:", rt, os.path.isdir(rt))
for name, want in app["runtime_sha256"].items():
    p = rt + "/" + name
    got = sha(p) if os.path.exists(p) else "MISSING"
    print("  %-30s disk==app:%s  disk==art:%s" % (name, got == want, got == art["runtime_sha256"].get(name)))

print("\n-- code (3, used_code_sha256) --")
for rel, want in app["code_sha256"].items():
    p = ROOT + "/" + rel
    got = sha(p) if os.path.exists(p) else "MISSING"
    print("  %-30s disk==app:%s disk==art:%s" % (rel.split("/")[-1], got == want,
          got == art["used_code_sha256"].get(rel)))
print("  used_code keys:", list(art["used_code_sha256"].keys()))
print("  wrapper _cuda_one_shot.py in code binding?",
      any("_cuda_one_shot" in k for k in app["code_sha256"]))

print("\n-- old results --")
print("  disk sha:", sha(EXP + "/evidence/fourarm-2026-11-18T0943Z/results.json"))
print("  app p2 == art old:", app["p2_old_results_sha256"] == art["old_results_sha256"])

print("\n-- row_counts --", art["row_counts"])
print("-- gpu_seconds --", art["gpu_seconds"])
print("-- scoring_process_pid --", art["scoring_process_pid"], type(art["scoring_process_pid"]))
print("-- state_audits len --", len(art["state_audits"]))
print("-- resolved_config --")
print(json.dumps(art["resolved_config"], indent=1, ensure_ascii=False))
print("-- loader --")
print(json.dumps(art["loader"], indent=1, ensure_ascii=False)[:2000])
