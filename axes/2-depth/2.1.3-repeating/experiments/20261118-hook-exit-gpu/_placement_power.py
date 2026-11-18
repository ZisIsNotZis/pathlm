"""How much evidence can the gate-placement test yield? Read-only, stdlib only.

Question (raised in CALIBRATED-DEV-RESULT.md sec.5): is the gate's *placement* of the
few depth-3 slots better than a random placement? This script does NOT rerun anything.
It takes the per-case NLL already in gate-calibrated-20261118.json and answers:
  (a) what the exact permutation evidence is at the CURRENT number of measured cases;
  (b) how many cases need a MEASURED depth-3 penalty before the test can reach alpha.

Sign convention: penalty(c) = NLL(c at depth3) - NLL(c at depth4) >= 0 means depth3 is worse.
A penalty is only measurable when the two arms used different depths on that case.
"""
import hashlib
import json
import math
import pathlib
from itertools import combinations

HERE = pathlib.Path(__file__).resolve().parent
REC = HERE.parents[1] / ".scratch" / "2026-11-18-hook-exit" / "gate-calibrated-20261118.json"

raw = REC.read_bytes()
print("record", len(raw), hashlib.sha256(raw).hexdigest())
d = json.loads(raw.decode("utf-8"))

measured = []  # (id, penalty_depth3, strategy_depth, fixed_depth)
for name, panel in d["panels"].items():
    for r in panel["rows"]:
        s, f = r["strategy_depth"], r["fixed_depth"]
        if s == f:
            continue
        if s == 3 and f == 4:
            pen = r["strategy_nll"] - r["fixed_nll"]
        elif s == 4 and f == 3:
            pen = r["fixed_nll"] - r["strategy_nll"]
        else:
            raise SystemExit(f"unexpected depth pair {s}/{f} on {r['id']}")
        measured.append((r["id"], pen, s, f, name))

print(f"\ncases with a MEASURED depth-3 penalty: {len(measured)}")
for cid, pen, s, f, panel in measured:
    print(f"  {cid:10s} panel={panel:16s} strategy_d={s} fixed_d={f} penalty={pen!r}")

# --- cross-check against the delta identity documented in sec.5 ---
sum_strat_d3 = sum(p for _, p, s, _, _ in measured if s == 3)
sum_fixed_d3 = sum(p for _, p, _, f, _ in measured if f == 3)
print(f"\nsum penalty where STRATEGY used d3 = {sum_strat_d3!r}")
print(f"sum penalty where CONTROL  used d3 = {sum_fixed_d3!r}")
print(f"difference = {sum_fixed_d3 - sum_strat_d3!r}   (control - strategy, i.e. what strategy 'won')")
panel_summary = d["panels"]["supported_facts"]["summary"]
print(f"declared panel mean = {panel_summary['mean']!r}")
print(f"implied mean (control-sub-strategy)/n = {(sum_fixed_d3 - sum_strat_d3) / panel_summary['n']!r}")
print(f"  ^ declared panel mean is strategy-minus-control, so sign is reversed: "
      f"{-(sum_fixed_d3 - sum_strat_d3) / panel_summary['n']!r}")

# --- (a) exact evidence at current m ---
# The gate chose a subset of the measured cases to run at depth3. A random placement
# would choose a uniformly random k-subset of the m measured cases. Exact one-sided
# p = (number of k-subsets with penalty-sum <= gate's) / C(m, k).
gate_set = [cid for cid, _, s, _, _ in measured if s == 3]
m = len(measured)
k = len(gate_set)
pen_by_id = {cid: p for cid, p, _, _, _ in measured}
print(f"\n=== (a) current evidence: m={m} measured cases, gate placed k={k} at depth3")
print("gate placed:", gate_set)

sums = []
for combo in combinations([c[0] for c in measured], k):
    sums.append((sum(pen_by_id[c] for c in combo), combo))
sums.sort()
gate_sum = sum(pen_by_id[c] for c in gate_set)
print("all placements (penalty sum, case ids), sorted:")
for s, combo in sums:
    mark = "  <-- gate's" if combo == tuple(sorted(gate_set, key=lambda c: [x[0] for x in measured].index(c))) or set(combo) == set(gate_set) else ""
    print(f"  {s!r:24s} {list(combo)}{mark}")
n_le = sum(1 for s, _ in sums if s <= gate_sum + 0)
total = math.comb(m, k)
print(f"placements with sum <= gate's: {n_le} of {total}")
print(f"exact one-sided p = {n_le}/{total} = {n_le / total!r}")
print(f"NOTE: best achievable p at this m is 1/{total} = {1 / total!r}")
print("=> the current DEV cannot produce evidence about placement at any effect size,")
print("   because the smallest possible p over all placements is above alpha.")

# --- (b) how many measured cases are needed ---
print("\n=== (b) m needed for the exact one-sided test to be able to reach alpha")
print("assumes k stays small relative to m and the gate picks the k cheapest (best case)")
for alpha in (0.10, 0.05, 0.01):
    need = None
    for mm in range(2, 200):
        if math.comb(mm, min(k, mm)) and 1.0 / math.comb(mm, k) <= alpha:
            need = mm
            break
    print(f"  alpha={alpha}: minimum m = {need} (1/C(m,{k}) = {1 / math.comb(need, k):.5f})")

print("\ntable: m measured cases, k=2 depth-3 slots, best-case one-sided p")
print(f"  {'m':>3s} {'C(m,2)':>7s} {'1/C(m,2)':>10s}")
for mm in range(4, 33, 2):
    c = math.comb(mm, 2)
    print(f"  {mm:3d} {c:7d} {1 / c:10.5f}")

# --- what the current design would give if every supported case were measured at both depths ---
n_supported = len(d["panels"]["supported_facts"]["rows"])
print(f"\nif all {n_supported} supported_facts cases had BOTH depths measured: m={n_supported}, k=2")
print(f"  best-case one-sided p = 1/{math.comb(n_supported, 2)} = {1 / math.comb(n_supported, 2)!r}")
print(f"  current: only {m} of {n_supported} cases have a measured penalty "
      f"({m}/{n_supported}); the other {n_supported - m} are structurally tied")
