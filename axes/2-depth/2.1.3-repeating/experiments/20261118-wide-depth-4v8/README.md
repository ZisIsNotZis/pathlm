# 超过训练循环数（4 → 8）：质量继续、饱和还是反转

人话摘要：拿同一个已训练好的 Ouro-1.4B 冻结权重，把测试时的循环深度从它的训练值 4 提到 8，
看文本 NLL 与闭集答题是继续变好、已经饱和、还是变差，同时记录真实块调用与耗时。
这里没有新训练、不改权重、不下载、不做暖计时排名。

> **状态：未执行。** 本目录不含任何模型自测结果，未启动 CUDA、未取 `D:/tmp/pathlm_gpu.lock`、
> 未加载真权重。本文件与同目录产物都是模型自测的工作材料，**不是真人验收**。

## 判据要点（完整协议见 [PROTOCOL.md](PROTOCOL.md)，本条不替代它）

- **问题只有这一个**：depth 8 相对 depth 4 的质量方向与代价。depth 4 是同次运行内的锚点，
  不是重复实验；16 有意留作后续，不进本轮。
- **主判据** `Δ = NLL(8) − NLL(4)`（nats/token，负 = 更深更好），配对 bootstrap 2000 次、
  seed `20261114`，报均值与 95% 区间；`marginal_nats_per_token = 0.05` 事先固定。
- **五分类，互不替代**：`continues_to_pay` / `improves_but_marginal` / `indistinguishable` /
  `reversed` / `degenerate_undecidable`。跨 0 **不得**读成「等效为 0」；边际 **不得**读成「继续赚」。
- **两道硬门，顺序不可换**（`run.py` 实现，`test_study.py` 守）：
  1. DEV 健康门——用 `config.health_gate_depth`（=4，非字面量），有答案题准确率 Wilson 下界
     必须高于多数类 null 1/4；
  2. DEV 锚点门——depth 4 必须复现 `20261114-ouro-fixed-depth/results.json` 的逐例 NLL
     （`max_abs ≤ 0.001`、`mean_abs ≤ 0.0001`）。
  任一不过即写 `stopped_reason` 并停止，**不读 TEST**。
- **已堵的真隐患**：所有 Δ 完全相等时 bootstrap 区间宽度为 0 会被误判成显著 ⇒ 已加
  `degenerate_all_equal` + `degenerate_undecidable` 分类与单测。
- **数据逐字复用**旧实验：enwik8 DEV 起 95,000,000 / TEST 起 97,000,000，8/16 段 × 2048 B；
  事实题 DEV seed 771001（16 支持 + 8 缺失）、TEST seed 992003（32 支持 + 16 缺失）。
  `verify_sample_parity.py` 已核 24 段字节 sha 与 72 条 prompt 零差异。
- **预算**：`max_seconds = 120`（写死）。计时起点在 `main()` 入口，授权/加载/建样本/每个前向共用一个 deadline，超时落 `stopped_reason`；外推两臂 ≈ 31.7 s。
  block_calls 4→96、8→192，运行时硬断言。

## 目录里有什么

| 文件 | 作用 |
|---|---|
| `PROTOCOL.md` | 完整协议（本文件的展开，冲突时以它为准） |
| `config.json` | 全部冻结参数（深度、样本、容差、预算） |
| `run.py` | GPU 探针本体，需授权 JSON 才跑，拒绝覆盖已有结果 |
| `study.py` / `test_study.py` | 统计与判读实现 / 45 项纯 CPU 单测 |
| `check_ready.py` → `ready-check.json` | 一键就绪检查（不跑 GPU） |
| `probe_wide_depth.py` / `verify_sample_parity.py` / `extrapolate_cost.py` | CPU 侧三项证据 |
| `REPORT.md` | 已经做过的核对、发现与放门命令 |

## 进卡前置（均未做，属 parent 侧）

绑定（`tools/prereg_bind.py`，含本 README.md） → 提交并记 commit sha → 发授权 JSON
（`allow_gpu=true`、实验相对路径、`max_seconds ≤ 120`、`source_commit`、`contract_sha256`）
→ `run.py --authorization <json>`。

## 边界（能说与不能说）

- **能说**：在同权重、同输入、同 seed 下，测试时循环 8 相对 4 的配对 NLL 差与答题翻转，
  以及真实 block_calls 与显存/墙钟代价。
- **不能说**：同算力稠密对照（无同权重稠密孪生）；增量 decode tokens/s（本协议是完整前缀重算）；
  任何 bpc 或跨模型横比；「模型没见过 8 步位置」这条既是要测的对象，也不得事后当免责理由。
- CPU 门只证工程可运行，**不产生质量读数**，不得替代科学判据。
