"""Independent recompute of gate-calibrated-20261118.json. Read-only, no torch."""
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / ".scratch" / "2026-11-18-hook-exit"
sys.path[:0] = [str(HERE)]

import adaptive
import study_gpu

REC = SCRATCH / "gate-calibrated-20261118.json"
raw = REC.read_bytes()
print("record", len(raw), hashlib.sha256(raw).hexdigest())
d = json.loads(raw.decode("utf-8"))
print("top keys", sorted(d.keys()))
print("split", d["split"], "test_accessed", d["held_out_test_accessed"],
      "compute_match", d["compute_match"], "elapsed", round(d["elapsed_seconds"], 3))
print("calibration", d.get("calibration"))
print("used_hashes", json.dumps(d["used_hashes"], indent=2))

config = json.loads((HERE / "config.json").read_bytes())
grid = json.loads((HERE / "thresholds-g1.json").read_bytes())
config["g1_thresholds"] = grid["thresholds"]
num_layers = config["num_hidden_layers"]
print("num_layers", num_layers, "thresholds", grid["thresholds"])

problems = []
for name, panel in d["panels"].items():
    rows = panel["rows"]
    t = panel["selected_threshold"]
    print(f"\n=== panel {name}: n={len(rows)} selected_threshold={t!r}")
    if t not in grid["thresholds"]:
        problems.append(f"{name}: selected_threshold not in frozen grid")
    # 1. routing position and no future-token leak
    for r in rows:
        kind = "text" if name == "text" else "fact"
        want = 0 if kind == "text" else r["prompt_tokens"] - 1
        if r["routing_position"] != want:
            problems.append(f"{name}/{r['id']}: routing_position {r['routing_position']} != {want}")
    # 2. strategy depth == adaptive_depth(route gate probs, t)
    mism = 0
    for r in rows:
        probs = r["route_gate_probabilities"]
        if len(probs) < 4:
            problems.append(f"{name}/{r['id']}: only {len(probs)} gate probs")
        got = adaptive.adaptive_depth(probs, t)
        if got != r["strategy_depth"]:
            mism += 1
            problems.append(f"{name}/{r['id']}: strategy_depth {r['strategy_depth']} but adaptive_depth={got}")
    print("adaptive_depth mismatches", mism)
    # 3. block calls
    for r in rows:
        if r["strategy_block_calls"] != num_layers * r["strategy_depth"]:
            problems.append(f"{name}/{r['id']}: strategy_blocks != {num_layers}*depth")
        if r["fixed_block_calls"] != num_layers * r["fixed_depth"]:
            problems.append(f"{name}/{r['id']}: fixed_blocks != {num_layers}*fixed_depth")
    s_sum = sum(r["strategy_block_calls"] for r in rows)
    f_sum = sum(r["fixed_block_calls"] for r in rows)
    print("block sums strategy/fixed", s_sum, f_sum, "equal", s_sum == f_sum,
          "declared", panel["strategy_block_calls"], panel["fixed_block_calls"])
    if s_sum != f_sum:
        problems.append(f"{name}: block sums differ")
    if s_sum != panel["strategy_block_calls"] or f_sum != panel["fixed_block_calls"]:
        problems.append(f"{name}: declared block sums mismatch")
    # 4. depth counts
    from collections import Counter
    counts = Counter(r["strategy_depth"] for r in rows)
    fixed_counts = Counter(r["fixed_depth"] for r in rows)
    print("depth_counts", dict(counts), "fixed_depth_counts", dict(fixed_counts))
    print("declared depth_counts", dict(panel["depth_counts"]))
    if dict(counts) != {int(k): v for k, v in panel["depth_counts"].items()}:
        problems.append(f"{name}: depth_counts differ from rows")
    # 5. per-case: strategy nll must equal replay of that depth? check ties/equality strategy vs fixed
    tie = sum(1 for r in rows if r["strategy_nll"] == r["fixed_nll"])
    print("strategy_nll == fixed_nll exactly for", tie, "of", len(rows))
    # 6. control arm partition: index order vs shuffled
    depths = [r["strategy_depth"] for r in rows]
    pairs, info = study_gpu.paired_fixed_assignment(depths)
    print("paired_fixed_assignment info", info)
    actual = [r["fixed_depth"] for r in rows]
    print("control arm == index-order paired_fixed_assignment:", actual == pairs)
    if pairs is not None and actual != pairs:
        print("  actual", actual)
        print("  indexorder", pairs)
    # 7. bootstrap summary reproduce
    summary = study_gpu.same_budget_summary([r["strategy_nll"] for r in rows],
                                            [r["fixed_nll"] for r in rows], config)
    print("recomputed summary", json.dumps(summary))
    print("declared   summary", json.dumps(panel["summary"]))
    for key in ("n", "mean", "degenerate_all_equal", "verdict", "improved_fraction", "harmed_fraction", "tie_fraction"):
        if summary.get(key) != panel["summary"].get(key):
            problems.append(f"{name}: summary[{key}] {summary.get(key)!r} != {panel['summary'].get(key)!r}")
    if summary.get("ci95") != panel["summary"].get("ci95"):
        problems.append(f"{name}: summary ci95 mismatch {summary.get('ci95')} vs {panel['summary'].get('ci95')}")

# 8. expected depth counts assertion for supported_facts at selected t
facts = d["panels"]["supported_facts"]
t = facts["selected_threshold"]
exp = grid["expected_depth_counts"][str(t)]
print("\ngrid expected for t", t, exp)
for dep in (2, 3, 4):
    got = Counter(r["strategy_depth"] for r in facts["rows"]).get(dep, 0)
    if got != exp[f"depth{dep}"]:
        problems.append(f"expected_depth_counts depth{dep}: {got} != {exp[f'depth{dep}']}")

# 9. case ids must be dev-only
allids = [r["id"] for p in d["panels"].values() for r in p["rows"]]
bad = [i for i in allids if not i.startswith("dev-")]
print("\ncase ids not dev-:", bad)
print("n rows total", len(allids))

print("\nPROBLEMS", len(problems))
for p in problems:
    print("  !", p)
