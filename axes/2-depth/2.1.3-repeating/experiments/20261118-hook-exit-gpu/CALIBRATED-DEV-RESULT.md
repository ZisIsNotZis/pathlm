# DEV 门控读数：代表结论（2026-11-18）

**文件位置**：`axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu/CALIBRATED-DEV-RESULT.md`（与产生该读数的代码同目录；原始数据在切片 `.scratch/2026-11-18-hook-exit/`）
**切片**：`axes/2-depth/2.1.3-repeating`
**读数**：`.scratch/2026-11-18-hook-exit/gate-calibrated-20261118.json`（用户本人亲手跑，非本 Agent 运行推理）
**本文性质**：对已有读数的独立复核 + 原位代表结论。**没有重跑、没有重写 G1**。

## 0 标志位（先声明，避免误读）

```
not_human_acceptance      = true      # 这是模型自测读数，不是真人验收
quality_claim             = false
scientific_scope          = optimistic_upper_bound_not_generalization
dev_selects_and_reports   = true      # 阈值在同一 DEV 集上选出并同一 DEV 集上报告
held_out_test_accessed    = false
split                     = dev
calibration               = "same_dev_set; exploratory result only"
```

因为 `dev_selects_and_reports=true`，且阈值网格是在同一批 DEV 题的可分性上冻结的，本文所有数字**都是乐观上界**，**不能**当作泛化声明。

## 1 一句话结论

1. **「真实在线停止可工作」——已被证实。** 32/32 逐例：由行级 `route_gate_probabilities` 与冻结阈值重算出的 `adaptive_depth` 与记录里的 `strategy_depth` **全部相等**（0 mismatch），每例块调用精确等于 `24 × depth`，两臂块总量逐面板精确相等。真权重上按真实概率路由、按真实深度停，中间没有任何近似。
2. **「DEV 与当前预算对照不可分」——成立，但必须读作「力不足」，不是「等价」。** 主面板 ΔNLL = **−0.039475**，95% CI = **[−0.280879, +0.189325]**，跨 0，verdict `indistinguishable`。
3. **更要紧的一条（本次复核新得出，比「不可分」信息量更大）**：在这 4 个真正有差异的例子里，**depth 3 一律劣于 depth 4（代价 +0.755 ~ +1.132 nats）**，而 −0.0395 这个 Δ **逐位等于两臂各自「把两个 depth-3 名额放在哪两题上」的代价之差**。也就是说，这份 DEV 上**没有任何证据表明提前停深能保质量**；两臂的差只是名额分配位置的差。详见 §5。

## 2 记录完整性（我自己算的）

| 项 | 值 |
|---|---|
| 文件 | `gate-calibrated-20261118.json` |
| 原始字节 | 22565 B |
| sha256（原始字节口径） | `bdc479cd2ecd3b6a629417536982362547e9e37f4225fb4e0a79cc4669c4bf9c` |
| 换行 | CRLF=702，LF 总=702，**裸 LF=0** |
| sha256（LF 归一后口径） | `3600c4e001f97ef1cd5e1bb5c52fff13b292603bca09a1fc2ef7e2432bc92b10`（21863 B） |

**换行说明**：`gate_calibrated.py` 用 `open("x", encoding="utf-8")`，Windows 下 `newline=None` 把 `\n` 转成 `\r\n`。这是写盘换行转换，**不是文件损坏**；JSON 解析正常。今后引用 sha 必须说清是哪个口径，本目录其它 JSON 是 LF ⇒ 跨文件比对时用归一后口径。

绑定：`gate-calibrated-20261118-binding.json` 1403 B `df615c5b769b…`；`scope="calibrated DEV-only native gate, matched actual block calls, no TEST"`；`budget_s=120`；`inputs` 八项 sha 与盘上现算**全部一致**（`gate_calibrated.py` c28de6e8 / `gate_policy_dev.py` 51984406 / `gate_frozen.py` f7d0d0da / `probe_hook_exit.py` 35946224 / `config.json` 6cc33b1a / `study_gpu.py` a26ae697 / `thresholds-g1.json` 25d51ab5 / `separability-cpu-20261118.json` acc7d090）。
日志 `gate-calibrated-20261118.log` 960 B：`gpu_lock_acquired` pid 31536 → `gpu_lock_released` 同 pid ⇒ 锁正常获取并释放；三行面板 summary 与 JSON 逐字段一致。

**`used_hashes`（记录里自带）三项，与我在盘上现算的值一致**：
- `config.json` `6cc33b1ae8ca…`（实验配置 1407 B）
- `thresholds-g1.json` `25d51ab52b0c…` ⇒ **证明用的就是我冻结的那张网格，不是事后换的**
- `separability-cpu-20261118.json` `acc7d0908cf8…`

**模型身份**由原始结果的 `verified_assets` 和运行日志交叉定位。配置文件的本地字节和哈希已复核，其余五项的名称、长度和 SHA256 保留在原始 JSON。结果顶层未记录设备名称，单卡互斥日志保留了 GPU 锁的获取和释放。

**预算口径差异（必须点明）**：binding `budget_s=120`，`gate_calibrated.py` 里 `started+120` 硬编码，两者一致；但实验 `config.json` 的 `max_seconds=180`。本次运行**没有走 `authorize()`**，所以不构成违约，但上限是 **120 s，不是 180 s**。实际 `elapsed_seconds=15.156`，离上限很远。

## 3 三面板读数（我从行级数据独立重算，与落盘 summary 逐字段相等）

| 面板 | n | 策略深度分布 | 对照深度分布 | 块 策略/对照 | mean ΔNLL | 95% CI | tie/imp/harm | verdict |
|---|---|---|---|---|---|---|---|---|
| `text` | 8 | 8×d4 | 8×d4 | 768 / 768 | 0.0 | [0, 0] | 1.00/0/0 | `degenerate_undecidable` |
| `supported_facts` | 16 | 14×d4 + 2×d3 | 14×d4 + 2×d3 | 1488 / 1488 | **−0.03947504237294197** | **[−0.2808789797127247, +0.18932519480586052]** | 0.75/0.125/0.125 | **`indistinguishable`** |
| `missing_facts` | 8 | 8×d3 | 8×d3 | 576 / 576 | 0.0 | [0, 0] | 1.00/0/0 | `degenerate_undecidable` |

三面板全部 `selected_threshold = 0.07316648587584496`（= 冻结网格的最大点）。

**与用户自述读数一致**：supported 16 条 = 2×depth3 + 14×depth4；真实块配平；Δ −0.0395；CI [−0.281, +0.189]；纯文本面板全 depth4；缺失题全 depth3；text 与 supported 均与其对照「同深度」。

### 逐项断言（全部通过，0 处不一致）

复核脚本 `experiments/20261118-hook-exit-gpu/_verify_calibrated.py`（5737 B `31dd69aa1c29`，纯 stdlib，只读，不 import torch），输出 `PROBLEMS 0`：

1. **路由位置**：`text` 面板所有 `routing_position == 0`；fact 面板 == `prompt_tokens - 1`。0 违规 ⇒ 路由不偷看后续 token。
2. **策略深度可复现**：`adaptive.adaptive_depth(route_gate_probabilities, selected_threshold) == strategy_depth`，32/32 相等，0 mismatch ⇒ **策略臂是真跑出来的，不是补写的**。
3. **块调用精确性**：每例 `strategy_block_calls == 24*depth`、`fixed_block_calls == 24*depth`（24 = `num_hidden_layers`），逐面板两臂总量相等且等于声明值。配平是**精确相等**，不是近似。
4. **深度计数**：由行重算的计数与面板声明、与日志三行全部一致。
5. **bootstrap 可复现**：用 `study_gpu.same_budget_summary`（seed 20261114、2000 次）从行级 NLL 重算，`n/mean/ci95/tie/improved/harmed/degenerate/verdict` 与落盘 summary **逐字段相等**，含 CI 端点逐位相同。
6. **样例身份**：32 个 `id` 全部以 `dev-` 开头，0 例外 ⇒ 未混入 TEST。
7. **预登记被真实模型复现**：`thresholds-g1.json` 对选中阈值 `0.07316648587584496` 预登记 `{depth2:0, depth3:2, depth4:14, mean_steps:3.875}`，实观测 `{'4':14,'3':2}`，`mean_steps` 3.875 ⇒ **MATCH**。网格是在 CPU 可分性数据上独立算出来的，真实 GPU 推理把它精确复现 —— 这是本次唯一的**预测性确认**，价值高于 Δ 本身。

## 4 省算力（相对「全 depth4」）

| 面板 | n | 策略块 | 对照块 | 全 d4 块 | 省 | 占比 |
|---|---|---|---|---|---|---|
| `text` | 8 | 768 | 768 | 768 | 0 | 0.0% |
| `supported_facts` | 16 | 1488 | 1488 | 1536 | 48 | 3.1% |
| `missing_facts` | 8 | 576 | 576 | 768 | 192 | 25.0% |
| **合计** | 32 | **2832** | **2832** | 3072 | **240** | **7.8%** |

注意：「相对全 depth4 省 7.8%」是**这个 DEV 抽样上的**数，`missing_facts` 的全 depth3 是构造使然（门在这些题上恰好都不支持），不是策略普遍行为。

## 5 ★ 实质偏差：Δ 是「两个 depth-3 名额放哪」的差，不是「门更聪明」的证据

4 个非并列例的逐例 ΔNLL（策略 − 对照）：

| id | 策略 d | 对照 d | ΔNLL | 含义 |
|---|---|---|---|---|
| dev-001 | 3 | 4 | **+0.7552623152732849** | 策略早停，变差 |
| dev-008 | 3 | 4 | **+0.8428813815116882** | 策略早停，变差 |
| dev-002 | 4 | 3 | **−1.0975847244262695** | 对照早停，对照变差 |
| dev-003 | 4 | 3 | **−1.1321596503257751** | 对照早停，对照变差 |

**这 4 例里 depth 3 一律比 depth 4 差**（代价 +0.7553 / +0.8429 / +1.0976 / +1.1322 nats，全精度见下表）。于是：

```
Σ ΔNLL = (对照臂两个 d3 名额的代价) − (策略臂两个 d3 名额的代价)
       = (1.0975847244262695 + 1.1321596503257751)
         − (0.7552623152732849 + 0.8428813815116882)
       = 2.2297443747520446 − 1.5981436967849731
       = 0.6316006779670715   ⇒   /16 = −0.03947504237294197
浮点全精度，与记录 summary.mean 的 repr 逐位相同（不是四舍五入巧合）。
```

**结论**：这个 Δ 完全由「哪两道题被降成 depth3」决定。策略臂把早停名额落在代价较小的两题上（1.598），对照臂落在代价较大的两题上（2.230），于是策略「赢」了 0.632 总和。这与门是否理解题目无关，只与名额落点有关。

必读推论：
- 在这批 DEV 题上，**没有任何一例显示提前停深保住了质量**；四个可看例全体显示「更浅更差」。所以「不可分」既不是等价性证明，也**不是**「早停在质量上安全」的正面证据。
- 剩下 12/16 例两臂同深度 ⇒ `strategy_nll == fixed_nll` **结构性并列**，tie_fraction 0.75 与划分位置无关，但对 Δ 零信息。**CI 实际只由这 4 个例估计**。任何 2 题划分都会给出 12 个并列 ⇒ 「不可分」是样本结构决定的，不是效应小。
- 若要让 holdout 有价值，该问的问题不是「Δ 是否显著」，而是「门的落点是否优于随机落点」。这需要**更多由门决定的例**（门自己选 depth3 的例数），而不是更多题。这条我作为「可能改变结论的新判据」提交给 `/pathlm` 定夺。

**追加（同日，只读再分析）**：该判据已用本读数算出确切数字，见同目录 `PLACEMENT-POWER-20261118.md`（脚本 `_placement_power.py`）。要点：本批只有 **4 例**两臂深度不同 ⇒ 可测落点测试的精确单侧 p 下界 `1/C(4,2) = 0.167`；门挑的恰好是 6 种落点里代价最小的那个（1.598 vs 次优 1.853），**即便每次挑最优，这批 DEV 在 α ≤ 0.05 下也不可能给出落点证据**。卡住的是可测例数不是效应：k=2 时 α=0.05 需 m≥7、α=0.01 需 m≥15；若 16 个 supported 例每例两个深度都测（m=16、k=2），最优 p = 1/120 = 0.0083。哪些方法值得付，属 `PROTOCOL-gpu.md` 层面的决定，不在本切片权限内。

## 6 其它必须如实记的偏差/缺项

1. **对照臂划分不符预登记规则**：`PROTOCOL-gpu.md` §4.3（L104）要求对照臂按 **DEV 索引确定性划分**（`study_gpu.paired_fixed_assignment`，「不随机、不按策略深度排序」）。实记录 `fixed_depth` = `[4,4,3,3,4,…,4]`（d3 在 idx2,3），而索引序应为 `[…,3,3]`（末两位 idx14,15）。`control arm == index-order paired_fixed_assignment` 检查结果为 **False**，用的是 shuffle 式划分（`gate_policy_dev.py` 的 `random.shuffle(bootstrap_seed)` 风格）。**总步数仍精确配平（62 = 62），但报告出的 Δ 不是预登记规则下那个 Δ。** 两个 d3 名额落在哪两题，如上节所示恰好决定 Δ 的符号与大小 ⇒ 这一偏差不是形式问题。
2. **`missing_facts` 是运行期新增的第三 cohort**，不在网格 `expected_depth_counts` 的覆盖面内；其两臂恒同深度 ⇒ 该面板比较**按构造空洞**，只能用于「不崩、配平」，不能用于质量比较。
3. **`text` 面板全 depth4**（阈值 0.0732 在这 8 题上全部越过）⇒ 同样是构造空洞。
4. **运行来源与记录字段**：执行者是 Codex。绑定文件记录切片范围、预算和输入哈希，原始结果的顶层字段以实际产物为准。实验属于 DEV 探索；真人未参与该 GPU 执行或验收。独立复核读取的旧报告原字节保存在同目录的 `CALIBRATED-DEV-RESULT.md.reviewed-preimage`。
5. **旧 pilot 不得当证据**：`gate-frozen-20261118.json`（8182 B）、`gate-policy-dev-20261118.json`（16919 B）无授权单，仅作可分性/调试输入，本文未引用其读数。

## 7 我能核到什么 / 核不到什么

| 能核到（已核） | 核不到 |
|---|---|
| 记录字节完整性与两个口径的 sha | 该次运行的实际 GPU 型号（记录无 `gpu_name`） |
| 策略深度逐例可由冻结概率+阈值复现（32/32） | 记录里 `verified_assets` 五项大文件的实际内容（未重哈希 2.87 GB 权重） |
| 块调用精确 `24×depth`、两臂总量配平 | 那次运行的进程级真实耗时/显存（记录无峰值显存） |
| Δ 与 CI 可从行级 NLL 逐位重算 | 运行是否被任何外部因素打断（只看到锁正常释放） |
| 网格预登记被真实推理精确复现 | DEV 集是否真的与 TEST 完全无关（只知 `split=dev`、全部 id 以 `dev-` 开头） |
| 未读 TEST（`held_out_test_accessed=False`） | 「早停保质量」——本文数据反而给出相反方向 |

## 8 这份读数能代表什么

- **可以代表**：真实在线停深机制（钩子级退出 + 门概率路由 + 按深度精确调用块）在真权重、真概率上**端到端可工作**，且资源配平可精确核对。这是工程可行性结论，硬。
- **可以代表**：在冻结阈值下，DEV 上策略与同预算固定深度对照**不可分**（Δ −0.0395，CI 跨 0）。
- **不能代表**：等价性（力不足，且 4 个信息例全部指向「更浅更差」）；泛化性（`dev_selects_and_reports=true`，乐观上界）；人类可接受的质量（`not_human_acceptance=true`）。

## 9 复现方式

```
python experiments/20261118-hook-exit-gpu/_verify_calibrated.py
# 期望末尾输出: PROBLEMS 0
```

脚本只读，不写盘、不 import torch、不触碰 GPU 锁。
