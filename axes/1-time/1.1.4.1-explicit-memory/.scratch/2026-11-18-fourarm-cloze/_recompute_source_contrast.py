"""独立复算 Codex 的 source_contrast 产物（CPU-only，不跑 GPU、不读模型）。

这是我这一侧（1.1.4.1 explicit-memory owner）的核对脚本，与 Codex 的
`source_contrast.py` 完全独立：它只读那份产物 JSON，从逐例逐臂的
original/donor 四元组重算对比量，并独立给出符号/均值/符号检验/
常数先验抵消性检查。若产物不存在，用 --selftest 跑合成 payload 验证脚本本身。

对比量定义（与 Codex 一致，这里复核）：
  contrast(arm, case) = (logp(a)_orig - logp(b)_orig) - (logp(a)_donor - logp(b)_donor)
  a = 原来源 gold 色, b = 换来源 gold 色, 两个候选在两来源里都由同一 tokenizer 编码成
  单 token 的 " "+color。
在“每标签有固定 log-bias ε_l”的模型下，两来源各含 ε_a-ε_b，差分后被减掉 -> 抵消。

判读（本脚本打印，不下结论）：
  - full 臂：正控制，应全为正；若否，说明探针/环境有问题而非“无记忆”。
  - reset 臂：按构造恒 0（尾段跨源逐字相同），只能当确定性检查，不是经验零分布。
  - streamed 臂：Codex 未在 docstring 定义角色，这里只如实报读数。
"""
import argparse
import json
import math
import sys


def contrast_of(scores_original, scores_donor):
    """scores_* = [logp(a), logp(b)]，a=原来源色，b=换来源色。"""
    (a_o, b_o), (a_d, b_d) = scores_original, scores_donor
    return (a_o - b_o) - (a_d - b_d)


def sign_test_p(values):
    """双侧符号检验（精确，二项）：p = 2*P(X<=k) under p=0.5, k=min(pos,neg)。"""
    nz = [v for v in values if v != 0]
    n = len(nz)
    if n == 0:
        return None
    pos = sum(1 for v in nz if v > 0)
    k = min(pos, n - pos)
    # P(X<=k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def analyze(payload):
    cases = payload["cases"]
    arms = sorted({arm for c in cases for arm in c["sources"]["original"]})
    out = {"n_cases": len(cases), "arms": {}}
    for arm in arms:
        vals = []
        per_case = []
        for c in cases:
            s_o = c["sources"]["original"][arm]
            s_d = c["sources"]["donor"][arm]
            if len(s_o) != 2 or len(s_d) != 2:
                raise ValueError("expected 2 candidate scores per source")
            v = contrast_of(s_o, s_d)
            stored = c.get("contrast", {}).get(arm)
            if stored is not None and abs(stored - v) > 1e-9:
                raise ValueError(
                    "stored contrast != recomputed for seed %r arm %s: %r vs %r"
                    % (c.get("seed"), arm, stored, v))
            vals.append(v)
            per_case.append({"seed": c.get("seed"), "labels": c.get("labels"),
                             "contrast": v})
        pos = sum(1 for v in vals if v > 0)
        neg = sum(1 for v in vals if v < 0)
        zero = sum(1 for v in vals if v == 0)
        out["arms"][arm] = {
            "values": vals,
            "per_case": per_case,
            "mean": sum(vals) / len(vals),
            "min": min(vals),
            "max": max(vals),
            "pos": pos, "neg": neg, "zero": zero,
            "all_positive": all(v > 0 for v in vals),
            "all_zero": all(abs(v) < 1e-9 for v in vals),
            "sign_test_p_two_sided": sign_test_p(vals),
        }
    return out


def selftest():
    payload = {"cases": [
        {"seed": 1, "labels": ["blue", "green"],
         "sources": {"original": {"full": [1.0, -1.0], "streamed": [0.5, 0.1],
                                   "reset": [0.2, 0.2]},
                     "donor": {"full": [-0.5, 0.5], "streamed": [0.1, 0.1],
                               "reset": [0.2, 0.2]}},
         "contrast": {"full": 3.0, "streamed": 0.4, "reset": 0.0}},
        {"seed": 2, "labels": ["red", "blue"],
         "sources": {"original": {"full": [0.4, -2.0], "streamed": [0.0, 0.0],
                                   "reset": [0.0, 0.0]},
                     "donor": {"full": [0.3, -0.1], "streamed": [0.0, 0.0],
                               "reset": [0.0, 0.0]}},
         "contrast": {"full": 2.0, "streamed": 0.0, "reset": 0.0}},
    ], "split": "dev", "test_split_accessed": False, "confirmatory": False}
    res = analyze(payload)
    assert abs(res["arms"]["full"]["mean"] - 2.5) < 1e-12, res["arms"]["full"]
    assert res["arms"]["reset"]["all_zero"]
    assert res["arms"]["full"]["all_positive"]
    bad = json.loads(json.dumps(payload))
    bad["cases"][0]["contrast"]["full"] = 3.5  # 故意不一致
    try:
        analyze(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("mismatch guard failed")
    print("SELFTEST OK")
    print(json.dumps({a: {k: res["arms"][a][k] for k in
                          ("mean", "pos", "neg", "zero", "all_positive",
                           "all_zero", "sign_test_p_two_sided")}
                      for a in res["arms"]}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="Codex source_contrast 产物 JSON")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.input:
        ap.error("need --input or --selftest")
    with open(args.input, encoding="utf-8") as f:
        payload = json.load(f)
    res = analyze(payload)
    print(json.dumps({"split": payload.get("split"),
                      "test_split_accessed": payload.get("test_split_accessed"),
                      "confirmatory": payload.get("confirmatory"),
                      "n_cases": res["n_cases"],
                      "arms": {a: {k: v for k, v in d.items() if k != "per_case"}
                               for a, d in res["arms"].items()}}, indent=2))
    print("-- per-case --")
    for a, d in res["arms"].items():
        print(a, [(pc["seed"], round(pc["contrast"], 6)) for pc in d["per_case"]])


if __name__ == "__main__":
    sys.exit(main())
