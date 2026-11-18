"""Validate thresholds-g1.json against the CPU separability measurement.

This is the single source of truth for the four overlay assertions listed in
PROTOCOL-gpu.md 4.1.  run_gpu.py imports validate() so the CPU gate and the CUDA
path can never disagree about what the overlay means.

No model, no torch, no GPU: pure stdlib.  Safe to run anywhere.

    python -X utf8 check_thresholds.py [--json] [--out PATH]

Exit code 0 = all assertions pass; 1 = at least one failed (details on stdout).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]  # D:/vibe/pathlm (same depth as study_gpu.py)
OVERLAY = HERE / "thresholds-g1.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stop_depth(gates_by_depth: dict[int, list[float]], row: int, t: float,
               min_depth: int, max_depth: int) -> int:
    """Protocol rule: first depth in [min..max] whose route gate >= t, else max."""
    for depth in range(min_depth, max_depth + 1):
        if gates_by_depth[depth][row] >= t:
            return depth
    return max_depth


def validate() -> tuple[list[str], dict]:
    """Return (failures, report).  Empty failures list == PASS."""
    failures: list[str] = []
    overlay = json.loads(OVERLAY.read_text(encoding="utf-8"))

    source_path = ROOT / overlay["source"]
    if not source_path.is_file():
        return [f"source measurement missing: {source_path}"], {}
    source_sha = sha256_file(source_path)
    sep = json.loads(source_path.read_text(encoding="utf-8"))

    panel = sep["panels"][overlay["panel"]]
    min_depth = overlay["min_depth"]
    max_depth = overlay["max_depth"]
    gates = {d: panel[f"depth{d}_gate_values"] for d in range(min_depth, max_depth + 1)}
    n = len(gates[min_depth])
    for d, vals in gates.items():
        if len(vals) != n:
            failures.append(f"depth{d} has {len(vals)} rows, expected {n}")
    if n != overlay["n_cases"]:
        failures.append(f"n_cases mismatch: overlay {overlay['n_cases']} vs measured {n}")

    thresholds = overlay["thresholds"]
    guard_min = overlay["guard_min_threshold"]
    band = overlay["guard_band"]

    # --- assertion 1: length and minimum magnitude -------------------------
    if len(thresholds) != 5:
        failures.append(f"thresholds length {len(thresholds)} != 5")
    for t in thresholds:
        if not (t >= guard_min):
            failures.append(f"t={t!r} < guard_min_threshold={guard_min!r}")

    # --- assertion 2: guard band, with the depth2/depth4 reachability form --
    d2_max = max(gates[min_depth])
    d4_min = min(gates[max_depth])
    for t in thresholds:
        if not (band["low_exclusive"] < t <= band["high_inclusive"]):
            failures.append(
                f"t={t!r} outside guard_band "
                f"({band['low_exclusive']!r}, {band['high_inclusive']!r}]"
            )
        if not (t > d2_max):
            failures.append(f"t={t!r} <= max depth2 gate {d2_max!r}: depth2 would fire")
        if not (t <= d4_min):
            failures.append(f"t={t!r} > min depth4 gate {d4_min!r}: depth4 fallback unreachable")

    # --- assertion 3: overlay pinned to this exact measurement --------------
    if overlay["source_sha256"] != source_sha:
        failures.append(
            "source_sha256 mismatch: overlay "
            f"{overlay['source_sha256']} vs actual {source_sha}"
        )

    # --- assertion 4: expected counts recomputed from raw measurements ------
    reported: dict[str, dict] = {}
    for t in thresholds:
        counts = {d: 0 for d in range(min_depth, max_depth + 1)}
        for row in range(n):
            counts[stop_depth(gates, row, t, min_depth, max_depth)] += 1
        mean_steps = sum(d * c for d, c in counts.items()) / n
        key = repr(t)
        expected = overlay["expected_depth_counts"].get(key)
        if expected is None:
            failures.append(f"expected_depth_counts missing key {key}")
            continue
        for d in range(min_depth, max_depth + 1):
            if expected.get(f"depth{d}") != counts[d]:
                failures.append(
                    f"t={key}: depth{d} expected {expected.get(f'depth{d}')} != recomputed {counts[d]}"
                )
        if abs(expected["mean_steps"] - mean_steps) > 1e-12:
            failures.append(
                f"t={key}: mean_steps expected {expected['mean_steps']} != recomputed {mean_steps}"
            )
        reported[key] = {
            "depth_counts": {f"depth{d}": counts[d] for d in counts if counts[d]},
            "mean_steps": mean_steps,
        }

    # extra: every threshold must actually spread (both depth3 and depth4 used)
    for key, info in reported.items():
        if len(info["depth_counts"]) < 2:
            failures.append(f"t={key} does not spread: {info['depth_counts']}")

    report = {
        "kind": "threshold_overlay_check",
        "is_gpu_record": False,
        "quality_claim": False,
        "not_human_acceptance": True,
        "model_self_test_note": "模型自测，不是真人验收",
        "overlay_path": str(OVERLAY.relative_to(ROOT)).replace("\\", "/"),
        "overlay_sha256": sha256_file(OVERLAY),
        "source_path": overlay["source"],
        "source_sha256": source_sha,
        "panel": overlay["panel"],
        "n_cases": n,
        "guard_min_threshold": guard_min,
        "guard_band": band,
        "facts_depth2_gate_max": d2_max,
        "facts_depth4_gate_min": d4_min,
        "thresholds": thresholds,
        "recomputed": reported,
        "assertions": {
            "length_5_and_min_magnitude": not any("length" in f or "guard_min_threshold" in f for f in failures),
            "guard_band_including_reachability": not any("guard_band" in f or "would fire" in f or "unreachable" in f for f in failures),
            "source_sha256_pinned": not any("source_sha256" in f for f in failures),
            "expected_counts_recomputed": not any(
                "expected_depth_counts" in f or "mean_steps" in f or "does not spread" in f
                for f in failures
            ),
        },
        "failures": failures,
        "verdict": "PASS" if not failures else "FAIL",
    }
    return failures, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="write the full report JSON here")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)

    failures, report = validate()
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"overlay : {report.get('overlay_path')} sha256 {report.get('overlay_sha256')}")
        print(f"source  : {report.get('source_path')} sha256 {report.get('source_sha256')}")
        print(f"panel   : {report.get('panel')} n={report.get('n_cases')}")
        print(f"depth2 gate max {report.get('facts_depth2_gate_max')!r} (t must exceed)")
        print(f"depth4 gate min {report.get('facts_depth4_gate_min')!r} (t must not exceed)")
        for key, info in report.get("recomputed", {}).items():
            print(f"  t={key} -> {info['depth_counts']} mean_steps={info['mean_steps']:.4f}")
        for name, ok in report.get("assertions", {}).items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        for f in failures:
            print(f"  ! {f}")
        print(f"VERDICT {report.get('verdict')}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
