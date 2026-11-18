import json
import pathlib
import re

root = pathlib.Path(r"D:\vibe\pathlm")
cfg = json.loads((root / "axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu/config.json").read_bytes())
asset = root / cfg["asset_dir"]
print("asset exists:", asset.exists(), asset)
print("files:", sorted(p.name for p in asset.iterdir()) if asset.exists() else None)
model_file = asset / "modeling_ouro.py"
if model_file.exists():
    src = model_file.read_text(encoding="utf-8")
    print("len chars", len(src))
    for pattern in ("early_exit_gate", "exit_at_step", "total_ut_steps", "class Ouro", "def forward"):
        for m in re.finditer(pattern, src):
            line = src.count("\n", 0, m.start()) + 1
            print(f"{pattern} -> line {line}")
