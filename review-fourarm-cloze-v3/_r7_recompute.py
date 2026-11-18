import json, math

ART = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z/fourarm-cloze-v3.json"
art = json.load(open(ART, encoding="utf-8"))


def wilson_lower(correct, total, z=1.96):
    p = correct / total
    return (p + z*z/(2*total) - z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))) / (1 + z*z/total)


def summary_from_examples(ex):
    ans = [e for e in ex if e["event"] in ("unchanged", "updated")]
    miss = [e for e in ex if e["event"] in ("retracted", "absent")]
    correct = sum(e["prediction"] == e["gold"] for e in ans)
    n = len(ans)
    acc = correct / n if n else None
    wl = wilson_lower(correct, n) if n else None
    return {"answerable_n": n, "answerable_correct": correct, "answerable_accuracy": acc,
            "answerable_wilson_lower": wl,
            "health_pass": bool(n and acc >= .8 and wl > 1/3),
            "answerable_chance_lower_bound": 1/3,
            "unanswerable_n": len(miss),
            "unanswerable_wrong_nonunknown": sum(e["prediction"] != "unknown" for e in miss),
            "unanswerable_unknown": sum(e["prediction"] == "unknown" for e in miss),
            "open_hallucination_rate": None, "unit": "independent_stream"}


print("=== ITEM 4: recompute summaries from examples ===")
allok = True
for arm in art["arm_names"]:
    ex = art["arm_analysis"][arm]["examples"]
    mine = summary_from_examples(ex)
    theirs = art["arm_analysis"][arm]["summary"]
    ok = mine == theirs
    allok &= ok
    print("\n-- %s: match=%s" % (arm, ok))
    for k in theirs:
        if mine.get(k) != theirs[k]:
            print("   MISMATCH %-30s mine=%r theirs=%r" % (k, mine.get(k), theirs[k]))
    print("   %d/%d answerable, health=%s" % (theirs["answerable_correct"], theirs["answerable_n"], theirs["health_pass"]))
print("\nALL ARM SUMMARIES RECOMPUTE EXACTLY:", allok)

print("\n=== ITEM 5: state_audits ===")
sa = art["state_audits"]
print("n entries:", len(sa))
print("keys of entry 0:", list(sa[0].keys()))
print(json.dumps(sa[0], indent=1, ensure_ascii=False))
zero_like = ("old", "leak", "alive", "surviv")
for i, e in enumerate(sa):
    flags = {k: v for k, v in e.items() if isinstance(v, int) and any(t in k.lower() for t in zero_like)}
    if flags:
        print(" [%02d] arm=%s %s" % (i, e.get("arm"), flags))
