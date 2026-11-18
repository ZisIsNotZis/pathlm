import json, hashlib

APP = r"D:/vibe/pathlm/.scratch/2026-11-18-auth/approval-fourarm-cloze-v3.json"
ART = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z/fourarm-cloze-v3.json"
PRE = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/experiments/20261114-rolling-memory-control/prereg_binding.json"

app = json.load(open(APP, encoding="utf-8"))
art = json.load(open(ART, encoding="utf-8"))
pre = json.load(open(PRE, encoding="utf-8"))

print("=== APPROVAL (full) ===")
print(json.dumps(app, indent=1, ensure_ascii=False))

print("\n=== ARTIFACT top-level keys + scalar values ===")
for k, v in art.items():
    if isinstance(v, (dict, list)):
        print("  %-32s <%s len=%d>" % (k, type(v).__name__, len(v)))
    else:
        print("  %-32s %r" % (k, v))

print("\n=== PREREG BINDING keys ===")
for k, v in pre.items():
    print("  %-32s %s" % (k, json.dumps(v, ensure_ascii=False)[:200]))
