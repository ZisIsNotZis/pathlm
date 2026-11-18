"""四臂完形（v3）CPU preflight：不碰 GPU、不拿锁，只核静态事实。

p1  cohort 16 与旧读数逐例一致（seed/event/key/old/gold/candidates）。
p2  旧读数 sha 未被改（也由驱动断言，这里先报）。
p3  真 tokenizer 下四候选 " red/ blue/ green/ unknown" 必须分别只 1 个 token 且互异（
    单 token logp 口径的前提）。
p4  full_record 臂最长前缀（含完形 query）不超过 max_input_tokens=512。
p5  runtime 四件 sha + ASSET 存在 + transformers 版本（若可导入）。

只读真实权重目录取 tokenizer；不加载模型权重，不用 CUDA。
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = Path(r"D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/experiments/20261114-rolling-memory-control")
ROOT = Path(r"D:/vibe/pathlm")
for _p in (str(ROOT), str(EXP), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tasks import cohort  # noqa: E402
from _fourarm_scorer import cloze  # noqa: E402

CONFIG = json.loads((EXP / "config.json").read_text(encoding="utf8"))
BINDING = json.loads((EXP / "prereg_binding.json").read_text(encoding="utf8"))
OLD = EXP / "evidence/fourarm-2026-11-18T0943Z/results.json"
OLD_SHA = "c8297d3e5065509b93ddebbb862b99ac6ac25c4d46fc4cfebc4e6377a8fcadf8"
RUNTIME = ROOT / CONFIG["runtime_dir"]
RUNTIME_FILES = ("opt_adapter.py", "safe_loader.py", "author-source-manifest.json",
                 "weight-manifest.json")
ASSET = ROOT / ".tmp/rmt-2.7b-8k/1b36f19029009cf14ad4f3b60fc4790dc857d486"
VALS = ("red", "blue", "green", "unknown")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_cohort():
    n = CONFIG["dev_streams"]
    fresh = cohort("dev", n)
    old = json.loads(OLD.read_text(encoding="utf8"))["full_context"]
    assert len(fresh) == n and len(old) == n, (len(fresh), len(old))
    problems = []
    for i, (new_case, old_row) in enumerate(zip(fresh, old)):
        pr = new_case["private"]
        for field in ("seed", "event", "key", "old", "gold", "candidates"):
            if pr[field] != old_row[field]:
                problems.append((i, field, pr[field], old_row[field]))
    return {"n": n, "problems": problems, "ok": not problems}


def check_p3(tok):
    ids = [tok.encode(" " + v, add_special_tokens=False) for v in VALS]
    lens = [len(x) for x in ids]
    ok = all(l == 1 for l in lens) and len({tuple(x) for x in ids}) == len(ids)
    return {"ids": ids, "lens": lens, "ok": ok}


def check_p4(tok):
    n = CONFIG["dev_streams"]
    max_tokens = CONFIG["max_input_tokens"]
    cases = cohort("dev", n)
    worst = 0
    worst_index = None
    for i, case in enumerate(cases):
        text = "".join(case["chunks"]) + cloze(case["private"]["key"])
        length = len(tok.encode(text, add_special_tokens=True))
        if length > worst:
            worst, worst_index = length, i
    cand_max = max(len(tok.encode(" " + v, add_special_tokens=False)) for v in VALS)
    return {"max_full_prefix_tokens": worst, "worst_index": worst_index,
            "max_candidate_tokens": cand_max, "max_input_tokens": max_tokens,
            "ok": worst + cand_max <= max_tokens}


def check_p5():
    problems = []
    for name in RUNTIME_FILES:
        p = RUNTIME / name
        if not p.is_file():
            problems.append((name, "missing"))
            continue
        got = sha(p)
        expect = BINDING.get("runtime_files", {}).get(name)
        if expect is not None and got != expect:
            problems.append((name, "sha", got, expect))
    version = None
    try:
        import transformers
        version = transformers.__version__
    except Exception as e:  # noqa: BLE001
        version = f"import-error:{type(e).__name__}"
    return {"runtime_problems": problems, "transformers_version": version,
            "asset_exists": ASSET.is_dir(), "old_sha": sha(OLD),
            "old_sha_matches": sha(OLD) == OLD_SHA}


def main():
    report = {"mode": "cpu_preflight_fourarm_cloze", "no_gpu": True, "no_lock": True}
    report["p1_cohort"] = check_cohort()
    report["p2_old_sha"] = sha(OLD) == OLD_SHA
    report["p5_runtime"] = check_p5()

    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ASSET), local_files_only=True, use_fast=True)
    except Exception as e:  # noqa: BLE001
        report["tokenizer_error"] = f"{type(e).__name__}: {e}"
    if tok is None:
        report["p3_spaced_ids"] = {"ok": False, "error": "no tokenizer"}
        report["p4_prefix_len"] = {"ok": False, "error": "no tokenizer"}
    else:
        report["p3_spaced_ids"] = check_p3(tok)
        report["p4_prefix_len"] = check_p4(tok)

    report["all_ok"] = bool(
        report["p1_cohort"]["ok"] and report["p2_old_sha"]
        and not report["p5_runtime"]["runtime_problems"]
        and report["p3_spaced_ids"].get("ok") and report["p4_prefix_len"].get("ok"))
    out = HERE / "preflight-fourarm-cpu.json"
    body = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    out.write_text(body + "\n", encoding="utf-8", newline="\n")
    raw = out.read_bytes()
    print(json.dumps({"out": str(out), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                      "all_ok": report["all_ok"],
                      "p1_ok": report["p1_cohort"]["ok"],
                      "p3": report["p3_spaced_ids"].get("lens"),
                      "p4": report["p4_prefix_len"].get("max_full_prefix_tokens"),
                      "transformers": report["p5_runtime"]["transformers_version"]},
                     ensure_ascii=False, indent=2))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
