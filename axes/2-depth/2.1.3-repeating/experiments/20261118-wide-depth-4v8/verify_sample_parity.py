"""CPU 核验：本协议构造的样本是否与 20261114 逐字相同。

为什么必须做：本协议把 depth=4 当作同次运行的锚点，要求它复现旧实验的逐例 NLL。
如果样本本身不同，锚点复现失败就分不清是“模型/代码变了”还是“样本变了”。

只核不依赖 tokenizer 的部分（enwik8 原始字节 sha256、事实题 prompt 文本），
因为 tokenizer 需 transformers 而本文件要能在纯标准库下跑。
"""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study import make_cases  # noqa: E402  纯标准库

ROOT = Path(r"D:/vibe/pathlm")
OLD = ROOT / "axes/2-depth/2.1.3-repeating/experiments/20261114-ouro-fixed-depth"
config = json.loads((Path(__file__).resolve().parent / "config.json").read_text(encoding="utf-8"))
old_inputs = json.loads((OLD / "evidence/resolved-inputs.json").read_text(encoding="utf-8"))

failures = []

print("== 1. enwik8 原始字节 sha256（旧实验自存值 vs 本协议重新读）==")
with (ROOT / ".tmp/enwik8").open("rb") as stream:
    for split in ("dev", "test"):
        plan = config[split + "_text"]
        old_rows = old_inputs["text"][split]
        if len(old_rows) != plan["count"]:
            failures.append(f"{split} text count {len(old_rows)} != {plan['count']}")
            continue
        for index in range(plan["count"]):
            offset = plan["offset"] + plan["stride_bytes"] * index
            stream.seek(offset)
            raw = stream.read(config["text_read_bytes"])
            digest = hashlib.sha256(raw).hexdigest()
            old = old_rows[index]
            same_hash = digest == old["read_sha256"]
            same_offset = offset == old["offset"]
            print(f"  {split}-text-{index:03d} offset={offset} hash_match={same_hash} offset_match={same_offset}")
            if not (same_hash and same_offset):
                failures.append(f"{split} text {index} mismatch")

print("\n== 2. 事实题 prompt 逐字相同（同一 seed/同模板重建）==")
for split in ("dev", "test"):
    params = config[split + "_facts"]
    mine = make_cases(params["seed"], params["supported"], params["missing"], split)
    old_rows = old_inputs["facts"][split]
    if len(mine) != len(old_rows):
        failures.append(f"{split} facts count {len(mine)} != {len(old_rows)}")
        continue
    mismatched = 0
    for a, b in zip(mine, old_rows):
        if a["id"] != b["id"] or a["prompt"] != b["prompt"] or a["answer"] != b["answer"]:
            mismatched += 1
    print(f"  {split}: {len(mine)} cases, prompt/id/answer mismatches = {mismatched}")
    if mismatched:
        failures.append(f"{split} facts {mismatched} mismatched")

print("\n== 3. DEV/TEST 事实提示不重合（旧纪律）==")
dev_prompts = {c["prompt"] for c in old_inputs["facts"]["dev"]}
test_prompts = {c["prompt"] for c in old_inputs["facts"]["test"]}
overlap = len(dev_prompts & test_prompts)
print("  overlap =", overlap)
if overlap:
    failures.append(f"dev/test prompt overlap {overlap}")

print("\n== 4. 旧实验 anchor 可用性（dev/test 文本逐例 depth-4 NLL）==")
old_result = json.loads((OLD / "results.json").read_text(encoding="utf-8"))
for split in ("dev", "test"):
    ids = [r["id"] for r in old_result["text"][split]]
    has4 = all("4" in r["arms"] for r in old_result["text"][split])
    print(f"  {split}: {len(ids)} cases, all have depth-4 arm = {has4}")
    if not has4:
        failures.append(f"{split} missing depth-4 arm")

print("\n== 结果 ==")
if failures:
    print("FAIL")
    for item in failures:
        print("  -", item)
    sys.exit(1)
print("PASS: 样本与旧实验逐字相同，depth-4 锚点比较有意义")
