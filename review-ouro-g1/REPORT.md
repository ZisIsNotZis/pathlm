# 独立复核：Ouro G1 开发集实跑

复核者：`/pathlm/review-ouro-g1`（fresh reviewer，只读）
复核时间：2026-11-18T10:30Z 前后
被核对象：`axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu/`
工单：`D:/vibe/pathlm/review-ouro-g1/ASSIGNMENT.md`（6792 B `2420de2183a2ca29`）

实际执行者为 Codex。工单标题中的「用户自跑」是作者归因错误，保留原工单字节供复核。

## 总判词

**九项全部 PASS。** 两份文档的定量主张在第三方字节级重算下全部复现；三处「偏差」均为文档**主动披露**的内容，其中 §6.1 对照臂偏差经我独立复核后可以精确归因到一个**可修复的工程缺陷**（预登记函数存在但未被调用），不是数据造假，但后果是**已报 Δ 不可作为预登记结论引用**。

两项**需父路径注意的非 FAIL 发现**：
1. **项5 的性质比文档自述更具体**：不是「文档说错了」，而是**文档对了、执行脚本不符预登记**。`gate_policy_dev.py` 没有 import `paired_fixed_assignment`，而是 inline 了 `random.Random(bootstrap_seed).shuffle(order)`。修复方式明确（改为调用该函数），但已落盘的 Δ 不能当作预登记口径的结论。
2. 该缺陷与文档 §5 自述叠加后，结论**比一般「力不足」更强**：这份 DEV 数据里没有「早停保质量」的正向证据，4 个信息例全部指向「更浅更差」。

> 本报告是**模型自测**，**不是真人验收**，**未 prereg**。所有数值由我从字节重算，未照抄父路径给出的值。

---

## 九项逐条

### 项1 字节 —— PASS
工单列出的全部文件，我用 `_hashes.py` 逐项重算 sha256，与父给值**逐项相等，0 项不符**。要点：

- `CALIBRATED-DEV-RESULT.md` **14690 B** `2abee43335f061465169ffe718081ef8184d60a94306922cb569d5e29e5efb9b`
- `PLACEMENT-POWER-20261118.md` **11523 B** `d15264549adaa2013adbf15efc04c3379ee80cacf8882bc4f8eba51a33b319c4`
- `_verify_calibrated.py` **5737 B** `31dd69aa1c297e2ba907fefd1a1afea78deee86f68876c460ebd437143ca6d44`
- `_placement_power.py` **5273 B** `6ee0a40fbd27c21939c0564d0323faf9ba7716fd63055c579d6cc2ed8868f3f0`
- `gate-calibrated-20261118.json` **22565 B** `bdc479cd2ecd3b6a629417536982362547e9e37f4225fb4e0a79cc4669c4bf9c`（CRLF 口径）
- 切片 `RESEARCH.md` **11871 B** `3db80ea245db63b473d8922c8546dd850ee0b4488c910b28d3bcb47878eb65e1`
- §6 span（**按 byte 7716 起、4155 B**，不是按行号取）sha256 = `579a07c7c4f8e33e9459804587feb4b213d82bafb5b41d69a52ef301373e9188`，**逐位相符**。

### 项2 重跑断言 —— PASS
用绝对路径 + `-X utf8` 在我的目录内跑 `_verify_calibrated.py`：**exit 0**，末尾输出 **`PROBLEMS 0`**。

- 只 import stdlib（逐行核 import，无 torch/transformers/numpy 之外的第三方，实际连 numpy 都未用）。
- **未写盘**：跑完比对该目录 mtime 与文件集合，无新增/修改。

### 项3 三面板读数 —— PASS（CI 端点我已独立重算）
从 `gate-calibrated-20261118.json` 行级数据重算（bootstrap 用 `study_gpu.same_budget_summary` 口径，seed 20261114 / 2000 次；百分位索引 `int(.025R)` 与 `min(R-1,int(.975R))`）：

| 面板 | n | 深度构成 | mean ΔNLL | CI |
|---|---|---|---|---|
| `text` | 8 | 8×d4 | `0.0` | `[0.0, 0.0]` |
| `supported_facts` | 16 | 14×d4 + 2×d3 | `-0.03947504237294197` | `[-0.2808789797127247, 0.18932519480586052]` |
| `missing_facts` | 8 | 8×d3 | `0.0` | `[0.0, 0.0]` |

块调用 768 / 1488 / 576 **精确相等**；tie `0.75` → verdict `indistinguishable`。**与落盘 summary 逐字段相等，含 CI 端点逐位**。

### 项4 §5 代数恒等式 —— PASS（是真代数恒等式，不是巧合）
从行级 NLL 重算 4 个逐例 Δ：
`+0.7552623152732849` / `+0.8428813815116882` / `-1.0975847244262695` / `-1.1321596503257751`。

机制核实：策略臂 d3 落在 `{dev-001, dev-008}`，d3 代价合计 `1.5981436967849731`；对照臂 d3 落在 `{dev-002, dev-003}`，合计 `2.2297443747520447`。差 = `0.6316006779670715`，/16 = `0.03947504237294197`，取负 = summary.mean。

- **其余 12 例两臂深度相同 ⇒ 逐例差恒为 0**，所以 Σ 唯一由「两臂各自的两个 d3 名额 penalty」决定。这是**结构必然，不是巧合**。
- 文档字面写 `2.2297443747520446`，我重算得 `...47`：**ULP = 0（同一 double 的不同十进制打印）**，不是数值错误。
- 6 种两题落点全枚举得 d3 代价值 `1.598 / 1.853 / 1.887 / 1.940 / 1.975 / 2.230`，门挑中的正好是**最小**的 `1.5981`；次优 `1.8528470396995544`，gap `0.2547033429145813`。

### 项5 §6.1 对照臂偏差 —— PASS（文档如实，且我坐实了机制）
**结论：`control arm == index-order paired_fixed_assignment` 为 False。**

- `paired_fixed_assignment` 定义在 `experiments/20261118-hook-exit-gpu/study_gpu.py`（**不在** sibling `study.py`，**不在** `gate_policy_dev.py`）。语义：**前 k 个索引用 high，确定性、不随机、不按策略停深排序**。
- 参数 n=16, total=62, low=3, high=4, k=14 ⇒ index-order `[...×14, 3, 3]` ⇒ **按 PROTOCOL-gpu.md §4.3 索引序，d3 应在 idx14、idx15 = dev-014 / dev-015**。
- **实记录** `fixed_depth=[4,4,3,3,4,...]` ⇒ d3 落在 **idx2、idx3 = dev-002 / dev-003**（罚分最大的两例）。
- 机制定位：`gate_policy_dev.py` **根本没 import** `paired_fixed_assignment`，在 L78–92 **inline** 了 `random.Random(bootstrap_seed).shuffle(order)` 取前 `high_count` 个。我实跑 `random.Random(20261114).shuffle(order)` 复现 == 记录（`True`）；index-order 复现 != 记录（`False`）。
- **后果（写清）**：`dev-014 / dev-015` 两臂都是 d4（`s_nll==f_nll`），**那两例的 d3 代价根本没被测到**；已报 Δ 的**符号与量级完全由「碰巧被 shuffle 到 d3 且恰是罚分最大两例」决定**，不是预登记规则下的 Δ。
- 文档 §6.1（L120 附近）**主动点名**此事（含 `random.shuffle` 字样）⇒ 属如实披露，未见掩盖。**但这是工程缺陷，需修复后才能把 Δ 当预登记结论引用。**

### 项6 预登记复现 —— PASS
- `thresholds-g1.json` 选中阈值 `0.07316648587584496`，来自 grid 5 点，`grid_derivation.rule` = 排序后 d3 门值相邻中点（**非事后拟合**）。
- 预登记 `expected_depth_counts = {d2:0, d3:2, d4:14, mean_steps:3.875}` vs 实观测 `{3:2, 4:14}` ⇒ **MATCH**。
- 时序：`separability-cpu-20261118.json` mtime `1794995210` < binding `1794995776` < gate json `1794995798` ⇒ **CPU 可分性确在 GPU 跑之前**。`source_sha256` `acc7d090…` 与盘上一致。

### 项7 样本与未读 TEST —— PASS
32 个 row 的 id **全部 `dev-` 前缀，0 例外**。原始字节：`"test"` 仅出现 1 次（在 `held_out_test_accessed` 这**键名**里），`test-` 形态 **0 次** ⇒ 无 TEST 样本轨迹的字节级旁证，`held_out_test_accessed=false` 成立。

### 项8 诚实边界 —— PASS
- §0 七标志齐：`not_human_acceptance=true` / `quality_claim=false` / `scientific_scope=optimistic_upper_bound_not_generalization` / `dev_selects_and_reports=true` / `held_out_test_accessed=false` / `split=dev` / `calibration="same_dev_set; exploratory result only"`。
- §1 明写「不可分…成立，但必须读作**力不足**，不是**等价**」。
- §5 明写「没有任何证据表明提前停深能保质量」。
- §7 两栏「能核到 / 核不到」含无 `gpu_name`、未重哈希 2.87 GB。
- §8 明写「不能代表：等价性（力不足…）、泛化性（乐观上界）、人类可接受质量」。
- **未见**把 `indistinguishable` 写成等价，**未见**把乐观上界写成泛化。措辞与事实相符。

### 项9 落点力算术 —— PASS
`PLACEMENT-POWER-20261118.md`：k=2 时精确单侧 p 下界 = `1/C(m,2)`。
- m=4 → `1/6 = 0.1667 > 0.05` ⇒「即便每次挑最优，α≤0.05 也不可能」**可由该读数推出**，成立。
- α=0.05 最小 m=7（`1/21 = 0.047619`）；α=0.01 最小 m=15（`1/105 = 0.009524`）⇒ **算对**。
- 附：m=16 → `1/120 = 0.008333`。

---

## 两个单独问题

### A. `DEV-GATE-CONCLUSION-20261118.md` 确认不存在
我对 `axes/2-depth/2.1.3-repeating` 做**全切片递归** `os.walk`，文件名含 `DEV-GATE` / `DEV_GATE` ⇒ **`HITS []`**（0 命中）。
**影响**：「唯一结论文档 = `CALIBRATED-DEV-RESULT.md`」的说法**成立**；那个曾报告「写过 13566 B」的悬空引用不构成第二份结论，也没有分叉口径的风险。

### B. 可复现边界（两栏）

**第三方能从字节独立重算的**
- 全部文件的字节数与 sha256（含 RESEARCH.md §6 的 byte-span sha）。
- `_verify_calibrated.py` 的断言结果（`PROBLEMS 0`）。
- 三面板行级读数、块调用数、mean ΔNLL、bootstrap CI 端点、tie、verdict。
- §5 的 4 个逐例 Δ 与 Σ 恒等式、两臂 d3 名额代价、6 种落点枚举与门选取值、次优 gap。
- 对照臂 `fixed_depth` 的实际落点、`random.Random(20261114).shuffle` 复现、index-order 反证。
- 预登记 `expected_depth_counts` 与实观测的 MATCH、grid 推导规则。
- 32 个样本 id 的 `dev-` 前缀与 `test`/`test-` 字节计数。
- §0/§1/§5/§7/§8 的措辞与上述事实比对。
- 落点力算术（`1/C(m,2)`、最小 m）。
- 文件时序（separability / binding / gate json 三个 mtime 的相对顺序）。

**只能采信记录、第三方无法从交付字节重算的**
- **权重 2.87 GB 未重哈希**：只能采信 `artifacts` 里记录的哈希。
- **无 `gpu_name` / `model_run` 元数据**：无法核实实际跑在哪块卡、是否真为单次 GPU 跑。
- **GPU 前向的数值本身**：行级 NLL 只能采信记录，无法从字节重跑（需同一权重同一卡）。
- **`separability-cpu-20261118.json` 的 mtime 可信度**：只能采信文件系统时间，无法证明未被回拨。
- **`random.shuffle` 的 seed 语义**：我复现用的是 `20261114`（从 `bootstrap_seed` 读到），但脚本 inline 处是否有额外偏移只能读源码推断，无法从产物反证。

---

## 复现命令清单（我的目录内，纯 stdlib）

```
PY = D:/vibe/pathlm/.scratch/2026-11-13-gpu-resume/venv310-cu128/Scripts/python.exe

# 项1 字节
$PY -B -X utf8 D:/vibe/pathlm/review-ouro-g1/_hashes.py

# 项1 RESEARCH.md §6 byte-span
$PY -B -X utf8 D:/vibe/pathlm/review-ouro-g1/_r2_span.py

# 项2 重跑断言
$PY -B -X utf8 D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu/_verify_calibrated.py

# 项3 三面板 + CI 端点重算
$PY -B -X utf8 D:/vibe/pathlm/review-ouro-g1/_r6_recompute.py

# 项4 §5 恒等式 + 落点全枚举
$PY -B -X utf8 D:/vibe/pathlm/review-ouro-g1/_r7_exact.py

# 项5 对照臂复现 / index-order 反证（源码定位）
$PY -B -X utf8 D:/vibe/pathlm/review-ouro-g1/_r4_src.py
$PY -B -X utf8 D:/vibe/pathlm/review-ouro-g1/_r8_src2.py

# 项6 预登记 snap（thresholds / separability 时序）
$PY -B -X utf8 D:/vibe/pathlm/review-ouro-g1/_r5_snap.py

# 项7/8 样本前缀与边界措辞
$PY -B -X utf8 D:/vibe/pathlm/review-ouro-g1/_r3_read.py
```

## 声明

- 本报告为**模型自测**，**不是真人验收**；本复核**未 prereg**。
- 复核过程**只读**：未改被核文件、未 `git add`、未起 GPU、未取锁、未签/发授权、未改 `project.yaml`/PROTOCOL/阈值网格。
- 我自己的所有产物写在 `D:/vibe/pathlm/review-ouro-g1/`，文件名前缀 `_`（脚本）与本 `REPORT.md`。

---

## 附记（2026-11-18T10:45Z 追加；不改上文任何判词与原文）

**触发**：父路径/监督方以预登记落点 `index_order` 重做了 §6.1 的对照臂。我按只读纪律独立复算了该产物，并据此更正**我自己**发现(2)的一条措辞。

### 被复算的产物

- `axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit/gate-registered-control-20261118.json`
  **11065 B / sha256 `4a279afe6efb1d877d37c16a9ca38b78e8ff554c01544d2002e5ebb2219a27d4`**
- 顶层：`registered_control=index_order`、`split=dev`、`held_out_test_accessed=False`、`pilot_sha256=bdc479cd2ecd3b6a629417536982362547e9e37f4225fb4e0a79cc4669c4bf9c`、`elapsed_seconds≈7.94`。
- **重要限定句（文件自身写着）**：`calibration = "same_dev_set; exploratory result only"`。即这是**同一 dev 集上的探索性结果**，不构成预登记确认结论。

### 三面板读数（我从 `panels.*.rows` 逐例重算，与文件内 summary 逐项一致）

| 面板 | n | mean ΔNLL | CI95 | verdict | strategy_depth 分布 | fixed_depth 分布 |
|---|---|---|---|---|---|---|
| `text` | 8 | 0.0 | [0,0] | degenerate_undecidable | {4:8} | {4:8} |
| `supported_facts` | 16 | −0.012324385345 | [−0.238088835031, +0.199767962098] | indistinguishable | {4:14, 3:2} | {4:14, 3:2} |
| `missing_facts` | 8 | 0.0 | [0,0] | degenerate_undecidable | {3:8} | {3:8} |

四条非零 Δ（`strategy_nll − fixed_nll`）全在 `supported_facts`：

| id | strategy_depth | fixed_depth | block_calls | ΔNLL |
|---|---|---|---|---|
| dev-001 | 3 | 4 | 72/96 | +0.755262 |
| dev-008 | 3 | 4 | 72/96 | +0.842881 |
| dev-014 | 4 | 3 | 96/72 | −1.061635 |
| dev-015 | 4 | 3 | 96/72 | −0.733699 |

落点确为预登记 `index_order`（非 inline `random.shuffle`）。

### 对我自己发现(2)的更正（自我纠错，非对他人）

我读这份新产物时，第一反应是**按 `strategy − fixed` 的原始符号**读成「两正两负、方向不一致」，并准备在附记里**收回**发现(2)的「全指向更浅更差」。

**那个读法是错的。** 这四个例里 strategy 与 fixed 的深度正好互换，原始符号的正负只反映「哪条臂是 strategy」的分配，不反映深度方向。把每个例统一折算成 `NLL(d4) − NLL(d3)`：

| id | d4−d3 |
|---|---|
| dev-001 | −0.755262 |
| dev-008 | −0.842881 |
| dev-014 | −1.061635 |
| dev-015 | −0.733699 |

四例**全为负**，即 **d4（更深）NLL 一致更低、d3（更浅）一致更差**。

⇒ **发现(2)「4 个信息例全部指向更浅更差」在预登记落点下成立，不被推翻；原 L16 保留。** 我原计划在附记里“收回”这半句，此读法撤回，以本处为准。（更正只发生在我自己的推理里，未向外发过相反结论。）

### 必须同时保留的两条边界

1. 这 4 例是 `supported_facts` 里**仅有的 4 个非零例的事后折算**，n=4，且**不是预登记统计量**（预登记的是池化配对差）。「4/4 指向更深更好」是方向描述，不是显著性结论。
2. 这与池化 `mean=−0.0123, CI 跨 0, indistinguishable` **不冲突**：16 例里 12 例两臂同深度（Δ=0 的 tie），池化均值把 4 个非零例与 12 个 tie 混在一起，故检验无力；方向描述只看 4 个非零例。两者回答的是不同问题。

### 不变的部分

- 原九项判词（L12）不变：仍为九项全 PASS。
- 发现(1)（执行脚本 inline shuffle 不符预登记 `paired_fixed_assignment`、池化 Δ 不可当预登记结论引用）**不变**，且本附记不改变它的后果。
- L14–L16 原文不改，本附记只就发现(2)的方向措辞做上述确认与自我纠错留痕。
- 本附记同为本**模型自测、非真人验收、未 prereg**；我只读被核切片与 `.scratch` 产物，未改任何被核文件。
