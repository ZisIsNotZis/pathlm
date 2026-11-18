import json

ART = r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z/fourarm-cloze-v3.json"
art = json.load(open(ART, encoding="utf-8"))

aa = art["arm_analysis"]
print("arm_analysis keys:", list(aa.keys()))
for arm, d in aa.items():
    print("\n### arm", arm, "subkeys:", list(d.keys()))
    ex = d["examples"]
    print("  n_examples:", len(ex))
    print("  example[0] full dump:")
    print(json.dumps(ex[0], indent=1, ensure_ascii=False))
    print("  summary:")
    print(json.dumps(d["summary"], indent=1, ensure_ascii=False))
    break

print("\n### top-level summaries (full_record_summary etc.)")
for arm in art["arm_names"]:
    print(" ", arm, json.dumps(art[arm + "_summary"], ensure_ascii=False))
print("\nall summaries == arm_analysis[*].summary ?")
for arm in art["arm_names"]:
    print(" ", arm, art[arm + "_summary"] == aa[arm]["summary"])
