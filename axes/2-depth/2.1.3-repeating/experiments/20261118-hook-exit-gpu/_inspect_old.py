import json
import pathlib

root = pathlib.Path(r"D:\vibe\pathlm")
old = root / "axes/2-depth/2.1.3-repeating/experiments/20261114-ouro-fixed-depth/results.json"
print("old exists:", old.exists())
d = json.loads(old.read_bytes())
print("top keys:", list(d.keys()))
for split in ("dev", "test"):
    rows = d["text"][split]
    print(split, "n_text", len(rows), "ids", [r["id"] for r in rows][:3], "arms", list(rows[0]["arms"].keys()))
    print("  nll4 sample", [r["arms"]["4"]["nll_per_token"] for r in rows[:3]])

lock = root / ".scratch/2026-11-13-gpu-resume/environment/gpu_lock.py"
print("gpu_lock:", lock.exists())
meas = root / "axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8/evidence/measurements.jsonl"
print("measurements:", meas.exists(), meas.stat().st_size if meas.exists() else None)
cfg_asset = root / ".tmp/ouro-1.4b/574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
man = root / ".scratch/2026-11-14-project-completion/ouro-runtime/asset-manifest.json"
print("manifest:", man.exists())
