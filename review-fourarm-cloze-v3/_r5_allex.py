import json
from collections import Counter

ART = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z/fourarm-cloze-v3.json"
art = json.load(open(ART, encoding="utf-8"))
aa = art["arm_analysis"]

for arm in art["arm_names"]:
    ex = aa[arm]["examples"]
    print("\n===== ARM %s (n=%d) =====" % (arm, len(ex)))
    print("  %-6s %-10s %-10s %-10s %-6s %-10s %-8s" % ("seed", "event", "gold", "pred", "rank", "gold_delta", "conf"))
    for e in ex:
        print("  %-6s %-10s %-10s %-10s %-6s %-10.4f %-8.4f" % (
            e["seed"], e["event"], e["gold"], e["prediction"], e["gold_rank"], e["gold_delta"], e["confidence"]))
    print("  events:", Counter(e["event"] for e in ex))
    print("  predictions:", Counter(e["prediction"] for e in ex))
    print("  golds:", Counter(e["gold"] for e in ex))
    for ev in sorted(set(e["event"] for e in ex)):
        sub = [e for e in ex if e["event"] == ev]
        print("    event=%-18s n=%d preds=%s golds=%s" % (ev, len(sub),
              dict(Counter(e["prediction"] for e in sub)), dict(Counter(e["gold"] for e in sub))))
