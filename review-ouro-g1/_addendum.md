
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
