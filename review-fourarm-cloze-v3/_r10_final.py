import os, json, time

DRV = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/run_fourarm_cloze.py"
ls = open(DRV, encoding="utf-8").read().splitlines()
print("=== driver lines 145-165 (threshold / risk claim) ===")
for i in range(144, 165):
    print("%4d| %s" % (i + 1, ls[i]))

print("\n=== grep dev_only_threshold / confirmatory_risk_claim / scientific_scope ===")
for i, l in enumerate(ls, 1):
    if "dev_only_threshold" in l or "confirmatory_risk_claim" in l or "SCOPE" in l:
        print("%4d| %s" % (i, l))

ART = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z/fourarm-cloze-v3.json"
art_t = os.stat(ART).st_mtime
print("\n=== artifact mtime: %s (%.0f)" % (time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(art_t)), art_t))

print("\n=== files under the 1.1.4.1 slice modified AFTER artifact write? (test-split evidence) ===")
SLICE = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory"
later = []
n = 0
for root, dirs, files in os.walk(SLICE):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for f in files:
        p = os.path.join(root, f)
        try:
            m = os.stat(p).st_mtime
        except OSError:
            continue
        n += 1
        if m > art_t + 1:
            later.append((m, p))
print("  files scanned:", n)
for m, p in sorted(later)[:20]:
    print("  LATER %s  %s" % (time.strftime('%H:%M:%SZ', time.gmtime(m)), p.replace(SLICE, '...')))
print("  count later:", len(later))

print("\n=== old results mtime vs artifact (must be older) ===")
OLD = SLICE + r"/experiments/20261114-rolling-memory-control/evidence/fourarm-2026-11-18T0943Z/results.json"
print("  old:", time.strftime('%H:%M:%SZ', time.gmtime(os.stat(OLD).st_mtime)), "artifact:", time.strftime('%H:%M:%SZ', time.gmtime(art_t)))
