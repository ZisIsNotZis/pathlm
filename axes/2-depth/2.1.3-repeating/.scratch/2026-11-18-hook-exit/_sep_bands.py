# Focused: for each panel, list every threshold INTERVAL (between consecutive
# distinct gate values) with the resulting depth split, and flag which intervals
# are numerically meaningful (i.e. the controlling gate value is not in the
# near-zero sigmoid noise floor).
import json, os

PILOT = r"D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit/gate-policy-dev-20261118.json"
MIN_DEPTH = 2
MEANINGFUL_FLOOR = 1e-3   # gate values below this are numerically ~0 for routing


def estimate_depth(probs, t):
    for d in range(MIN_DEPTH, len(probs) + 1):
        if probs[d - 1] >= t:
            return d
    return len(probs)


def split(probs_list, t):
    d = {}
    for p in probs_list:
        k = estimate_depth(p, t)
        d[k] = d.get(k, 0) + 1
    return dict(sorted(d.items()))


def main():
    d = json.load(open(PILOT, encoding="utf-8"))
    for pname, pnl in d["panels"].items():
        probs = [r["route_gate_probabilities"] for r in pnl["rows"]]
        n = len(probs)
        print("=====", pname, "n=%d" % n)
        # distinct controlling values per depth
        for dep in range(MIN_DEPTH, len(probs[0]) + 1):
            vals = sorted(p[dep - 1] for p in probs)
            nm = sum(1 for v in vals if v >= MEANINGFUL_FLOOR)
            print("  depth%d gates: %d/%d >= %.0e ; sorted=%s"
                  % (dep, nm, n, MEANINGFUL_FLOOR,
                     " ".join("%.3e" % v for v in vals)))
        # walk every breakpoint interval midpoint, report split
        allvals = sorted(set(v for p in probs for v in p))
        prev = 0.0
        for v in allvals:
            t = (prev + v) / 2.0 if prev > 0 else v / 2.0
            sp = split(probs, t)
            meaningful = prev >= MEANINGFUL_FLOOR
            mark = "MEANINGFUL" if (len(sp) > 1 and meaningful) else ("split-but-noise" if len(sp) > 1 else "degenerate")
            print("  t in (%.6e, %.6e) -> %s  [%s]" % (prev, v, sp, mark))
            prev = v
        t = prev * 2 + 1e-12
        sp = split(probs, t)
        print("  t > %.6e -> %s  [%s]" % (prev, sp, "degenerate" if len(sp) <= 1 else "split"))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
