# CPU-only separability analysis of the hook-exit DEV pilot gate values.
# Reads ONLY the already-existing pilot JSON (no GPU, no lock, no weights).
# Question (parent ruling 2026-11-18T09:46Z, item 3.1): does a threshold interval
# exist such that, on DEV, some samples stop before the last step and the rest run
# to the last step?  i.e. can the exit depth be spread at all?
import json, hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = r"D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit/gate-policy-dev-20261118.json"
OUT = os.path.join(HERE, "separability-cpu-20261118.json")

MIN_DEPTH = 2  # matches gate_policy_dev.estimate_depth start


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def estimate_depth(probs, threshold):
    """Same rule as gate_policy_dev.estimate_depth: scan depth=2..len, else len."""
    for depth in range(MIN_DEPTH, len(probs) + 1):
        if probs[depth - 1] >= threshold:
            return depth
    return len(probs)


def dist(probs_list, t):
    d = {}
    for p in probs_list:
        k = estimate_depth(p, t)
        d[k] = d.get(k, 0) + 1
    return {str(k): d[k] for k in sorted(d)}


def spread(probs_list, t):
    return len(set(estimate_depth(p, t) for p in probs_list)) > 1


def analyze(name, rows, grid):
    probs_list = [r["route_gate_probabilities"] for r in rows]
    n = len(probs_list)
    # per-depth gate columns (1-based depth d -> probs[d-1])
    cols = {}
    for d in range(1, len(probs_list[0]) + 1):
        vals = sorted(p[d - 1] for p in probs_list)
        cols[d] = {"min": vals[0], "max": vals[-1], "all": vals}
    # candidate thresholds: every observed gate value in the 'stopping' range,
    # plus grid points; we test all real breakpoints so intervals are exact.
    cands = sorted(set(grid) | set(v for d in cols for v in cols[d]["all"]))
    table = []
    for t in cands:
        dd = dist(probs_list, t)
        table.append({"threshold": t, "depth_counts": dd, "n_depths": len(dd),
                      "spread": len(dd) > 1})
    spreading = [row for row in table if row["spread"]]
    # deepest interesting case: can depth 3 vs 4 be separated at all?
    d3 = sorted(p[2] for p in probs_list)          # depth-3 gate values
    d4 = sorted(p[3] for p in probs_list)          # depth-4 gate values
    d2 = sorted(p[1] for p in probs_list)          # depth-2 gate values
    # for "some stop at 3, rest at 4" we need t with d2<t and d3 straddling t
    best = None
    if spreading:
        # pick the interval with the most balanced split (max min-side size)
        def balance(row):
            return min(row["depth_counts"].values())
        best = max(spreading, key=balance)
    return {
        "panel": name,
        "n_rows": n,
        "probs_sha256": hashlib.sha256(
            json.dumps(probs_list, sort_keys=True).encode()).hexdigest(),
        "gate_range_by_depth": {str(d): {"min": cols[d]["min"], "max": cols[d]["max"]}
                                for d in cols},
        "depth2_gate_values": d2,
        "depth3_gate_values": d3,
        "depth4_gate_values": d4,
        "n_thresholds_tested": len(cands),
        "n_thresholds_spreading": len(spreading),
        "spreading_thresholds": spreading,
        "best_balanced_threshold": best,
        "degenerate_at_all_tested": len(spreading) == 0,
    }


def main():
    raw = open(PILOT, "rb").read()
    pilot = json.loads(raw.decode("utf-8"))
    grid = [0.0001, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.09,
            0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.75, 0.9, 0.95, 0.99]
    panels = {}
    for pname, pnl in pilot["panels"].items():
        panels[pname] = analyze(pname, pnl["rows"], grid)

    out = {
        "kind": "cpu_separability_analysis",
        "is_gpu_record": False,
        "quality_claim": False,
        "not_human_acceptance": True,
        "model_self_test_note": "模型自测，不是真人验收",
        "source_pilot": os.path.relpath(PILOT, r"D:/vibe/pathlm").replace("\\", "/"),
        "source_pilot_sha256": sha(PILOT),
        "source_pilot_authorization": "NONE - pilot ran without an authorization card; "
                                      "read-only reuse for a CPU sanity check, not evidence",
        "decision_rule": "estimate_depth: first depth in [2..max_depth] with gate>=t else max_depth",
        "minimum_depth": MIN_DEPTH,
        "panels": panels,
    }
    if os.path.exists(OUT):
        sys.exit("refusing to overwrite %s" % OUT)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

    # human-readable summary
    for pname, a in panels.items():
        print("==", pname, "n=%d" % a["n_rows"])
        for d, rng in a["gate_range_by_depth"].items():
            print("   depth%s gate: min=%.3e max=%.3e" % (d, rng["min"], rng["max"]))
        print("   thresholds tested=%d spreading=%d degenerate=%s"
              % (a["n_thresholds_tested"], a["n_thresholds_spreading"],
                 a["degenerate_at_all_tested"]))
        for row in a["spreading_thresholds"][:12]:
            print("     t=%.6f -> %s" % (row["threshold"], row["depth_counts"]))
        if a["best_balanced_threshold"]:
            b = a["best_balanced_threshold"]
            print("   best balanced: t=%.6f -> %s" % (b["threshold"], b["depth_counts"]))
    print("WROTE", OUT, len(open(OUT, 'rb').read()), "bytes", sha(OUT)[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
