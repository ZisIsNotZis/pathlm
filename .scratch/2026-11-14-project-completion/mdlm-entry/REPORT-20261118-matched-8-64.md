# 4 seed × 匹配 8/64 步小对照（2026-11-18，mdlm-entry 切片）

**不是真人验收，未 prereg 泛化。** 预登记：`PREREG-MATCHED-8-64-20261118.md`（5860 B，跑前落盘）。
本报告只描述 L128 / B1 / 线程1 / 4 个新 seed 的这一小切片，不外推。

## 1. 做了什么

冻结构建不变（权重 `47149e73f7552f39…` 678,522,728 B、`sample_text.py` `1043226f36309078…` 15157 B、
`sample_mdlm.py` `b2f059055a2a8a75…` 12261 B、`parameter_reconciliation.py` `cd9b65d58bec8fcf…` 8672 B），
对 4 个**事先固定**的新 seed（101/102/103/104）各跑一次 `--num-steps 8,64`。
每 seed 是独立子进程的同一 CLI 调用（与基线 seed=0 同形态），所以同 seed 下 8 与 64 是**配对**的。
纯 CPU 单线程（`torch_num_threads=1`），未用 GPU、未申请授权单、未联网、未装包。

## 2. 执行完整性（4 seed 逐项实测）

| 检查 | 结果 |
|---|---|
| 4/4 seed 退出码 | 均 0 |
| `weights_sha256` 与冻结值一致 | 4/4 true |
| `forward_calls_measured == num_steps + 1` | 8 行全相符（8 步→9，64 步→65） |
| `mask_counts_monotone_nonincreasing` | 8/8 true |
| `post_unmask_violations` | 8/8 = 0 条 |
| `outputs_in_tokenizer_vocab` | 8/8 true |

计数可信的理由：计数层包裹 `sm.backbone_forward`，而 `sample_text.main()` 会在每次调用时套一层，
同进程内多次调用 `main()` 会叠加虚高。编排器因此让每个 seed 起**独立子进程**，与基线 seed=0 同形态，
计数只包一层。

## 3. 逐 seed 数值（重复代理单列，**不与可读性混写**）

`distinct_k_ratio` 越小越重复；`longest_repeat_tokens` / `longest_identical_run` 越大越重复。

| 组 | 臂 | seed | 步数 | fwd | 墙钟s | cpu s | 字符 | byte_exact | distinct_1 | distinct_2 | distinct_3 | longest_repeat | longest_run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | B | 101 | 8 | 9 | 4.863 | 4.719 | 585 | True | 0.7031 | 0.9685 | 0.9841 | 4 | 2 |
| P1 | A | 101 | 64 | 65 | 33.605 | 33.344 | 352 | True | 0.4531 | 0.685 | 0.7778 | 10 | 2 |
| P2 | A | 102 | 8 | 9 | 4.535 | 4.469 | 339 | **False** | 0.5625 | 0.8661 | 0.9444 | 6 | 2 |
| P2 | B | 102 | 64 | 65 | 33.759 | 33.156 | 492 | True | 0.5859 | 0.8661 | 0.9127 | 10 | 1 |
| P3 | B | 103 | 8 | 9 | 4.517 | 4.469 | 447 | **False** | 0.7344 | 0.9921 | 1.0 | 2 | 1 |
| P3 | A | 103 | 64 | 65 | 32.883 | 32.406 | 443 | True | 0.2109 | 0.378 | 0.5476 | 7 | 2 |
| P4 | B | 104 | 8 | 9 | 4.743 | 4.688 | 562 | True | 0.7656 | 0.9843 | 1.0 | 2 | 2 |
| P4 | A | 104 | 64 | 65 | 33.676 | 33.156 | 380 | True | 0.3047 | 0.5039 | 0.6508 | 8 | 8 |

`字符` 是解码后文本字符数（含 U+FFFD）。

## 4. 配对方向

| seed | distinct_3 8 → 64 | longest_repeat 8 → 64 | 方向 |
|---|---|---|---|
| 101 | 0.9841 → 0.7778 | 4 → 10 | 64 更重复 |
| 102 | 0.9444 → 0.9127 | 6 → 10 | 64 更重复 |
| 103 | 1.0 → 0.5476 | 2 → 7 | 64 更重复 |
| 104 | 1.0 → 0.6508 | 2 → 8 | 64 更重复 |

**k/4 = 4/4**：本切片里 64 步档相对同 seed 的 8 步档，在 `distinct_3`（更小）与
`longest_repeat_tokens`（更大）两个代理上都更重复。这只是 4 个 seed 的**描述性计数**，
不做显著性陈述，不代表其它 length/seed/权重。

## 5. 一个需要如实记下的观察（与旧 L256 证据同向）

`byte_exact=False` 出现在 **2 个 8 步档**：seed 102（U+FFFD 6 个）与 seed 103（1 个）。
两条文本拼接后残留不合法 utf-8 字节，解码器用 `errors="replace"` 处理，文本里留下 U+FFFD。
4 个 64 步档则全部 `byte_exact=True`。

方向与本项目早先的 L256 观察一致：`sample-text-8-64.json`（L256，390,243 B `3356ec993ecfe3a8…`，
内含 1 个 U+FFFD）的 8 步档严格 decode **FAIL**，64 步档通过。所以「步数少的档更容易吐出
字节层不合法的 token 序列」在本切片**没有被推翻**。但本切片只有 2/4，且 L128≠L256，
**不能**当规律；只能说再现了同方向的个例。

这不影响 token 级指标（`repetition` 在 token id 上算），只影响文本可读性。

**盲化件没有掩盖这一现象**：`BLIND-matched-8-64-20261118.md` 含 7 个 U+FFFD = 6 + 1，
与两处来源之和精确相等 ⇒ 正文是原样搬运，未在转写中损坏。

## 6. 墙钟（仅供预算估算，不宣称加速结论）

8 步档 4.517–4.863 s；64 步档 32.883–33.759 s。同 seed 内 64/8 时间比约 6.9–7.4 倍，
与步数比 8 同量级（每步一次前向的线性叠加）。这是时间读数的一致性旁证，不是性能结论。

## 7. 盲化产物（可交人判可读性）

- `BLIND-matched-8-64-20261118.md` 4360 B `1ff9702756bbc0f2…`：四组 P1–P4，每组 A/B 同 seed、
  仅步数不同；**不出现步数、seed、任何重复指标数值**（脚本内置泄露自检，命中即报错退出）。
  正文逐字节保留，未清洗/未截断。
- `_blind-key.json` 1229 B `d6ff835bdafdfdb1…`：组号 → {A/B 的 num_steps, seed} + 随机种子 20261118。

## 8. 产物与字节（全部实测）

| 文件 | 字节 | sha256[:16] |
|---|---|---|
| `PREREG-MATCHED-8-64-20261118.md` | 5860 | `642b3d6dd06078d5` |
| `run_matched_8_64.py` | 3465 | `11c533b084f5bda1` |
| `make_blind_8_64.py` | 5457 | `1eb917f7ff2cd7ee` |
| `matched-8-64-s101.json` | 202339 | `a164853f9df28f5d` |
| `matched-8-64-s102.json` | 201390 | `0bceb5608675469f` |
| `matched-8-64-s103.json` | 205664 | `64bda9b59f12c7d8` |
| `matched-8-64-s104.json` | 203704 | `e1307eb52984c90f` |
| `BLIND-matched-8-64-20261118.md` | 4360 | `1ff9702756bbc0f2` |
| `_blind-key.json` | 1229 | `d6ff835bdafdfdb1` |

全部新建，**未覆盖任何旧文件**：`sample-text-L128-s0-t1.json`（203991 B `06a7407a1ce2d62e…`）
与 `sample-text-8-64.json`（390243 B `3356ec993ecfe3a8…`）均原样保留；编排器对已存在输出名直接拒绝运行
（本次 4 个名字都不存在，非覆盖路径）。

## 9. 标志与范围

- `not_human_acceptance = true`；`quality_claim = false`；`self_score_used_as_quality = false`
- `scientific_scope = readability_descriptive_dev_only_not_generalization`
- `confirmatory = false`；`test_split_accessed = false`
- 范围：仅本切片 L128/B1/t1/seed∈{101..104}/步数∈{8,64}。未跑 128×1024，未做其它 length。

## 10. 待办

1. 需有人（或独立 agent）只看 `BLIND-matched-8-64-20261118.md` 判 P1–P4 各组 A/B 谁更可读；
   判断落定后再开 `_blind-key.json` 对照。这是本切片唯一需要外部输入的环节。
2. 若要自动公开指标，用 §3 与 §4 的描述量，不新增事后指标。
