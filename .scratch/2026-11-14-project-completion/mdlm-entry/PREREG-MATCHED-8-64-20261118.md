# 预登记：4 seed × 匹配 8/64 步小对照（2026-11-18，跑之前落盘）

本文件在任何采样运行**之前**写入并锁定。若本文件与后续任何描述冲突，以本文件为准；
若要改动，必须新建 `PREREG-MATCHED-8-64-20261118-v2.md` 并说明为何作废本件。

## 0. 一句话

冻结既有 L128 单线程 8/64 采样配置，换**四个新 seed**，按**同 seed 配对**跑 8 与 64 步，
实测前向次数与墙钟，统一解码，产出**隐藏步数的盲化文本**与单列的重复代理指标。
结果只描述这一个小切片的可读性/退化，不做泛化结论。

## 1. 冻结项（跑前实测字节 + sha256 前 16 位，全 CRLF 0 / U+FFFD 0）

| 角色 | 文件 | 字节 | sha256[:16] |
|---|---|---|---|
| 采样/解码脚本（本次唯一执行体） | `sample_text.py` | 15157 | `1043226f36309078` |
| 冻结数值算子（只 import，不改字节） | `sample_mdlm.py` | 12261 | `b2f059055a2a8a75` |
| 配置/权重加载 | `parameter_reconciliation.py` | 8672 | `cd9b65d58bec8fcf` |
| 权重 | `weights/model.safetensors` | 678522728 | `47149e73f7552f39` |
| 既有单 seed 基线读数（**不覆盖**） | `sample-text-L128-s0-t1.json` | 203991 | `06a7407a1ce2d62e` |
| 编排脚本（只循环 seed，无任何数值逻辑） | `run_matched_8_64.py` | 见其自身 sha 记录 | — |

权重 sha 由本次运行逐块重算并写入各产物 `weights_sha256`；与上表不一致即视为配置漂移，结果作废。

## 2. 设计

- **配对**：同一 seed 下 `num_steps=8` 与 `num_steps=64` 各一次，两次调用除步数外参数全同。
- **seed 集合（预先固定）**：`101, 102, 103, 104`。选新 seed 的理由：与既有 `seed=0` 不重叠，
  且不挑选、不看结果后不加删。**四个都要报，缺一不可**；中途失败照实记录失败原因，不替换 seed。
- **固定参数**：`--length 128 --batch 1 --threads 1 --eps 1e-5`，device=cpu，
  `--repeats 1`（可复现性不是本工单目标；基线已有 bitwise 证据）。
- **档位**：`--num-steps 8,64` 一次调用跑两档（与基线 `seed=0` 同一调用形态，配对口径一致）。
- **不联网、不下载、不装包、不用 GPU、不申请 GPU 授权单**：纯 CPU 单线程，属既有 CPU 限载预算内。

## 3. 记录字段（每 seed × 每档一行，集中在 `matched-8-64-s<seed>.json`）

来源为 `sample_text.py` 原生字段，不新增计算：

- 前向：`forward_calls_measured`、`forward_calls_expected`（应 = num_steps+1）
- 时间：`seconds`（墙钟，单档）、`cpu_seconds`（`time.process_time()`，单档）、
  以及文件级 `wall_seconds_total` / `process_cpu_seconds_total`
- 掩码轨迹：`mask_counts_monotone_nonincreasing`、`final_mask_count`、
  `post_unmask_violations`（条数）
- 解码：`decoded[].text`、`decoded[].byte_exact`、`decoded[].unknown_ids`、
  `outputs_in_tokenizer_vocab`
- 重复代理（单列，不与可读性混写）：`repetition[0].distinct_1_ratio`、
  `distinct_2_ratio`、`distinct_3_ratio`、`longest_repeat_tokens`、
  `longest_identical_run`、`top_trigrams`
- 线程控制：`thread_control.requested_threads` / `torch_num_threads`（应为 1）

## 4. 盲化

- 8 条样本（4 seed × {8 步, 64 步}）按 seed 分成 4 组，每组内随机决定哪一档叫 `A`、哪一档叫 `B`。
  随机种子写进密钥文件。
- `BLIND-matched-8-64-20261118.md`：只有组号（P1–P4）+ A/B 标签 + 原始文本正文。
  **不出现 num_steps、不出现 seed、不出现任何重复指标数值。**
- `_blind-key.json`：`{组号: {A: {seed, num_steps}, B: {seed, num_steps}}}` + 随机种子。
  审阅者先只看盲化件给判断，需要时再取密钥。
- 正文文本**逐字节不做任何清洗/截断**（含 `byte_exact=false` 的替换字符原样保留），
  只用 code fence 包裹以免 markdown 误渲染。

## 5. 可判读性口径（预先声明，防事后挑选）

本切片**只做描述**，不设显著性检验、不设通过/不通过阈值。允许陈述的只有：

1. 每个 seed 下两档的 `distinct_1/2/3_ratio`、`longest_repeat_tokens`、`longest_identical_run` 的**逐 seed 数值**；
2. 配对的**方向**（64 步相对 8 步是更重复还是更不重复）在 4 个 seed 中计数，写成 `k/4`；
3. `forward_calls_measured` 与 `num_steps+1` 是否全部相符；
4. 墙钟/CPU 秒的逐档数值（供后续预算估算），**不宣称**任何加速比结论。

禁止：把 `k/4` 说成「大多数/显著/证明」；把本切片外推到其它 length/batch/seed/权重；
把任何模型自测文本当作质量或能力结论。

## 6. 标志

- `not_human_acceptance = true`
- `scientific_scope = readability_descriptive_dev_only_not_generalization`
- `confirmatory = false`
- `test_split_accessed = false`
- `quality_claim = false`、`self_score_used_as_quality = false`
- 范围：仅 `mdlm-entry` 切片内的 L128/B1/t1/8-64。

## 7. 产物清单（全部新建，不覆盖任何旧文件）

- `PREREG-MATCHED-8-64-20261118.md`（本文件）
- `run_matched_8_64.py`（编排：对每个 seed 调 `sample_text.main()`，无数值代码）
- `matched-8-64-s101.json` / `s102` / `s103` / `s104`
- `BLIND-matched-8-64-20261118.md`
- `_blind-key.json`
- `REPORT-20261118-matched-8-64.md`（小结 + 逐 seed 数值表 + 明确的范围声明）

## 8. 失败处理

任一 seed 失败：保留已有产物，如实写失败档位与异常，**不换 seed 重跑充数**；
若权重 sha 或冻结文件 sha 漂移，则整批作废并在报告首行注明。

## 9. 谁是审阅者

本模型自测**不是真人验收**。盲化件交父路径派 fresh 审阅（人或独立 agent）判可读性；
若要自动公开指标，用本文件 §5 的四类描述量，不允许新增事后指标。
