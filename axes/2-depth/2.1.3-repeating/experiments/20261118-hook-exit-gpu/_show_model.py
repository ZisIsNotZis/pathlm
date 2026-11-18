import json
import pathlib
import sys

root = pathlib.Path(r"D:\vibe\pathlm")
cfg = json.loads((root / "axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu/config.json").read_bytes())
src = (root / cfg["asset_dir"] / "modeling_ouro.py").read_text(encoding="utf-8").splitlines()
start = int(sys.argv[1])
end = int(sys.argv[2])
for i in range(start - 1, min(end, len(src))):
    print(f"{i + 1:5d}  {src[i]}")
