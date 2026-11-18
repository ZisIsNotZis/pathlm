import json
from collections import Counter

ART = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z/fourarm-cloze-v3.json"
art = json.load(open(ART, encoding="utf-8"))
aa = art["arm_analysis"]

print("=== Per-arm 'correct' breakdown: is every hit a gold=='red' case? ===")
for arm in art["arm_names"]:
    ex = aa[arm]["examples"]
    ans = [e for e in ex if e["event"] in ("unchanged", "updated")]
    hits = [e for e in ans if e["prediction"] == e["gold"]]
    print("\n-- %s: %d/%d answerable correct" % (arm, len(hits), len(ans)))
    print("   hit seeds/golds:", [(e["seed"], e["gold"]) for e in hits])
    print("   hit golds:", dict(Counter(e["gold"] for e in hits)))
    print("   answerable gold dist:", dict(Counter(e["gold"] for e in ans)))

print("\n=== Constant-'red' baseline on each arm's answerable subset ===")
for arm in art["arm_names"]:
    ans = [e for e in aa[arm]["examples"] if e["event"] in ("unchanged", "updated")]
    const_red = sum(1 for e in ans if e["gold"] == "red")
    print("  %-14s constant-red would score %d/%d ; actual = %d/%d" % (
        arm, const_red, len(ans),
        sum(e["prediction"] == e["gold"] for e in ans), len(ans)))

print("\n=== Unanswerable handling (gold is always 'unknown') ===")
for arm in art["arm_names"]:
    mis = [e for e in aa[arm]["examples"] if e["event"] in ("retracted", "absent")]
    print("  %-14s preds=%s" % (arm, dict(Counter(e["prediction"] for e in mis))))

print("\n=== confidence of red predictions ===")
for arm in art["arm_names"]:
    ex = aa[arm]["examples"]
    reds = [e for e in ex if e["prediction"] == "red"]
    others = [e for e in ex if e["prediction"] != "red"]
    if reds:
        print("  %-14s red-conf min/mean/max=%.3f/%.3f/%.3f (n=%d); other n=%d confmean=%s" % (
            arm, min(e["confidence"] for e in reds),
            sum(e["confidence"] for e in reds) / len(reds),
            max(e["confidence"] for e in reds), len(reds), len(others),
            ("%.3f" % (sum(e["confidence"] for e in others) / len(others))) if others else "-"))

print("\n=== full_record health gate margin ===")
s = aa["full_record"]["summary"]
print("  acc=%.4f need>=0.8 ; wilson_lower=%.4f need>1/3" % (s["answerable_accuracy"], s["answerable_wilson_lower"]))
print("  -> one more miss (6/8=0.75) would FAIL the gate. margin is a single example.")
