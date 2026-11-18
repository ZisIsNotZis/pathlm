"""mdlm-owt 权重结构加载抽查（CPU，纯 torch，不用 flash_attn，不用 safetensors 包）。

环境事实：venv310-cu128 只有 torch 2.9.1+cu128 + numpy，没有 safetensors 包，
所以这里手工解析 safetensors 头 + mmap 逐张量取数。

运行：
  .scratch/2026-11-13-gpu-resume/venv310-cu128/Scripts/python.exe -X utf8 \
      .scratch/2026-11-14-project-completion/mdlm-entry/safetensors_loadcheck.py
"""
import hashlib
import json
import mmap
import struct
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights" / "model.safetensors"
EXPECT_SHA256 = "47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4"
EXPECT_BYTES = 678522728
EXPECT_ELEMENTS = 169627250

DTYPE_MAP = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
}

# 官方权重名前缀 'backbone.'，embedding 官方叫 .embedding，重建用 nn.Embedding.weight
# 官方权重键 -> 重建模型 state_dict 键。
# rotary_emb.inv_freq 是官方 Rotary 的 register_buffer（32 元素），
# 重建模型里叫 rotary_inv_freq；不映射会报 unexpected_in_weights 假 FAIL。
RENAME = {
    "backbone.vocab_embed.embedding": "vocab_embed.weight",
    "backbone.rotary_emb.inv_freq": "rotary_inv_freq",
}

record = {
    "script": "safetensors_loadcheck.py",
    "gpu_used": False,
    "quality_claim": False,
    "flash_attn_imported": False,
    "safetensors_package_used": False,
}


def parse_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(n)
    header = json.loads(raw.decode("utf-8"))
    meta = header.pop("__metadata__", {})
    return n + 8, header, meta


def map_name(k):
    if k in RENAME:
        return RENAME[k]
    if k.startswith("backbone."):
        return k[len("backbone."):]
    return k


def main():
    if not WEIGHTS.exists():
        record["verdict"] = "BLOCKED"
        record["blocker"] = f"weight file missing: {WEIGHTS}"
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return 2

    size = WEIGHTS.stat().st_size
    record["bytes_on_disk"] = size
    record["expected_bytes"] = EXPECT_BYTES
    if size != EXPECT_BYTES:
        record["verdict"] = "BLOCKED"
        record["blocker"] = f"size mismatch: {size} != {EXPECT_BYTES} (download incomplete)"
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return 2

    h = hashlib.sha256()
    with open(WEIGHTS, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    digest = h.hexdigest()
    record["sha256_local"] = digest
    record["sha256_expected"] = EXPECT_SHA256
    record["sha256_matches"] = digest == EXPECT_SHA256

    hdr_bytes, header, meta = parse_header(WEIGHTS)
    record["header_bytes"] = hdr_bytes
    record["header_metadata_keys"] = sorted(meta.keys())
    record["n_weight_tensors"] = len(header)

    sys.path.insert(0, str(HERE))
    import parameter_reconciliation as pr

    cfg = pr.load_config()
    torch.manual_seed(0)
    model = pr.Backbone(cfg)
    ref = model.state_dict()

    mapped = {map_name(k) for k in header}
    missing = sorted(ref.keys() - mapped)
    unexpected = sorted(k for k in header if map_name(k) not in ref)

    shape_mismatch = []
    dtypes = {}
    elems = 0
    for k, info in header.items():
        dtypes[info["dtype"]] = dtypes.get(info["dtype"], 0) + 1
        n = 1
        for d in info["shape"]:
            n *= d
        elems += n
        m = map_name(k)
        if m in ref and tuple(info["shape"]) != tuple(ref[m].shape):
            shape_mismatch.append({"weights": k, "shape_weights": info["shape"],
                                   "shape_reconstructed": list(ref[m].shape)})

    record["weight_dtypes"] = dtypes
    record["elements_total"] = elems
    record["hub_declared_elements"] = EXPECT_ELEMENTS
    record["elements_match_declared"] = elems == EXPECT_ELEMENTS
    record["name_and_shape_check"] = {
        "missing_in_weights": missing,
        "unexpected_in_weights": unexpected,
        "shape_mismatches": shape_mismatch,
    }

    # 逐张量真读，检查有限性与退化（全零）
    nonfinite, zeroed = [], []
    with open(WEIGHTS, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for k, info in header.items():
                beg, end = info["data_offsets"]
                dt = DTYPE_MAP[info["dtype"]]
                buf = mm[hdr_bytes + beg:hdr_bytes + end]
                if len(buf) != end - beg:
                    raise RuntimeError(f"short read for {k}")
                t = torch.frombuffer(bytearray(buf), dtype=dt).reshape(info["shape"])
                tf = t.float()
                if not torch.isfinite(tf).all():
                    nonfinite.append(k)
                if float(tf.abs().sum()) == 0.0:
                    zeroed.append(k)
        finally:
            mm.close()
    record["tensors_read"] = len(header)
    record["nonfinite_tensors"] = nonfinite
    record["all_zero_tensors"] = zeroed

    ok = (record["sha256_matches"] and not missing and not unexpected
          and not shape_mismatch and not nonfinite and not zeroed
          and record["elements_match_declared"])
    record["verdict"] = "PASS" if ok else "FAIL"
    record["proves"] = [
        "weight bytes complete; sha256 equals HF declared LFS hash",
        "every tensor name/shape maps onto config-derived Backbone topology",
        "every tensor reads back finite and non-degenerate (no all-zero tensor)",
        f"element total equals hub declared {EXPECT_ELEMENTS}",
    ]
    record["does_not_prove"] = [
        "SDPA attention replacement is numerically identical to flash-attn path",
        "any sampling or quality result",
    ]

    print(json.dumps(record, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
