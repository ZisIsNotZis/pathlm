"""Reproduce tasks.case() candidate ordering with stdlib random only.
Mirrors the rng consumption order in tasks.case exactly:
  key=randrange(100000,1000000); other=randrange(1000000,2000000);
  old,new,noise=sample(COLORS,3); order=sample((0,1),2);
  candidates=list(COLORS)+['unknown']; shuffle(candidates)
"""
import random, json
from collections import Counter

COLORS = ("red", "blue", "green")
EVENTS = ("unchanged", "updated", "retracted", "absent")


def case_meta(seed, event):
    rng = random.Random(seed)
    key = "item" + str(rng.randrange(100000, 1000000))
    other = "item" + str(rng.randrange(1000000, 2000000))
    old, new, noise = rng.sample(COLORS, 3)
    order = rng.sample((0, 1), 2)
    candidates = list(COLORS) + ["unknown"]
    rng.shuffle(candidates)
    answer = {"unchanged": old, "updated": new, "retracted": "unknown", "absent": "unknown"}[event]
    donor_answer = {"unchanged": noise, "updated": new, "retracted": "unknown", "absent": "unknown"}[event]
    return dict(seed=seed, event=event, key=key, old=old if event != "absent" else None,
                new=new, noise=noise, gold=answer, donor_gold=donor_answer,
                candidates=candidates, order=order)


cohort = [case_meta(10000 + i, EVENTS[i % 4]) for i in range(16)]

print("seed  event       gold     cand[red_pos]  candidates(ordered)      noise(absent-distractor)")
red_pos = []
for c in cohort:
    rp = c["candidates"].index("red")
    red_pos.append(rp)
    print("%-5d %-11s %-8s %d             %-24s noise=%s old=%s new=%s order=%s" % (
        c["seed"], c["event"], c["gold"], rp, c["candidates"], c["noise"], c["old"], c["new"], c["order"]))

print("\nred position distribution across 16 dev seeds:", dict(Counter(red_pos)))
for val in ("red", "blue", "green", "unknown"):
    pos = [c["candidates"].index(val) for c in cohort]
    print("  %-8s pos dist:" % val, dict(Counter(pos)))

print("\ngold position (index in candidate list) per seed:")
print(" ", dict(Counter(c["candidates"].index(c["gold"]) for c in cohort)))

json.dump(cohort, open(r"D:/vibe/pathlm/review-fourarm-cloze-v3/_candidates_repro.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("\nwrote _candidates_repro.json")
