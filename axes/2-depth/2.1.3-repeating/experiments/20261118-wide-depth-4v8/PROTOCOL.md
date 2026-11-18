# 进卡前一页协议：超过训练循环数（4 → 8）的循环深度

> 状态：**未执行**。本文件与同目录代码不含任何模型自测结果。
> **未启动 CUDA、未取 `D:/tmp/pathlm_gpu.lock`、未加载真权重。**
> 本文是模型自测的工作产物，不是真人验收。

## 0 一句话

已证的 `20261114-ouro-fixed-depth` 只覆盖 1/2/4 三档，而 **4 恰好是这份权重的训练循环数
（`config.total_ut_steps = 4`），且曲线在 4 处仍未平**。所以现有一切读数都停在「训练分布内」。

本协议的唯一新问题：

> **把循环从 4 提到 8（超过训练循环数一倍），质量是继续变好、已经饱和、还是反转？代价涨多少？**

这是新的 depths 集合 ⇒ 新干预臂 ⇒ 必须新协议、新绑定、新授权。不是重跑 4/1 冒烟。

## 1 资源、预算、锁（写死）

| 项 | 值 |
|---|---|
| 硬件 | 单卡 RTX 5080 Laptop 16GB（与 `20261114` 同机同口径） |
| 解释器 | `D:/vibe/pathlm/.tmp/ouro-venv310-cu128/Scripts/python.exe`（**全机唯一同时有 torch + transformers 的**，已实测；其它三个 venv 缺 transformers 或缺 torch） |
| 权重 | 仅本地 `.tmp/ouro-1.4b/574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，revision 固定，sha256 逐个核 manifest，**不下载** |
| 锁 | `.scratch/2026-11-13-gpu-resume/environment/gpu_lock.py`，`D:/tmp/pathlm_gpu.lock`，`timeout=20` |
| 墙钟上限 | **120 s**（`config.json::max_seconds`）。计时起点在 `main()` 入口（含授权核验），`ensure_within()` 在授权后、加载、tokenizer、建 DEV 样本、建 TEST 样本、模型加载、**每个前向**各查一次，共用一个 `deadline`；超时落 `stopped_reason` 并照常写 `partial.json`/`results.json` |
| 显存预估 | ≤ 2.93 GB allocated（`20261114` 实测 2,922,212,864 B；8 步不增参数量） |
| 网络 | 全程 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` |
| dtype / 注意力 / cache | bf16、`eager`、`use_cache=false`（与 `20261114` 同） |

## 2 臂与代价

**只跑两臂：depth 4 与 depth 8。** depth 4 是**同次运行内的锚点**（不是重复实验，见 §3.3）；
16 留作后续（先拿到 4→8 的方向再决定是否值得再加一档，见 §7 已知限制中的解释）。

| 臂 | block_calls / 前向 | 来源 |
|---|---|---|
| 4 | 96 | `24 × 4`，CPU 门实测同构（微型配置 4 层 × 4 步 = 16） |
| 8 | **192** | `24 × 8`，`run.py` 运行时硬断言，不等就抛 |

`block_calls` 不是完整 FLOPs，只是干预活性证明。

**墙钟预估（**预估值 + 外推公式**，非实测）**：

- 外推源：`20261114` 的**质量调用**实测耗时（batch1、完整前缀、`use_cache=false`），
  按 `秒 / input_tokens` 归一到每 token 成本，对 depth ∈ {1,2,4} 做线性最小二乘。
- 拟合结果（`cost-extrapolation.json`）：
  - 文本：`per_token = 3.68e-5 + 1.8726e-4 × depth`（秒），三点残差 ≤ 0.03%
  - 事实：`per_token = 3.78e-5 + 2.2298e-4 × depth`（秒），三点残差 ≤ 1.45%
- 本协议样本（沿用 `20261114` 口径，逐字同）：DEV 文本 8 段 × 129 tok、TEST 文本 16 段 × 129 tok、
  DEV 事实 24 条 × 100 tok、TEST 事实 48 条 × 100 tok。
- 前向合计：**depth 4 ≈ 9.1 s，depth 8 ≈ 17.9 s**；两臂合计 ≈ 27.0 s。
- 加载/准备/落盘开销按 `20261114` 实测的整段减前向差 ≈ **4.7 s**。
- **预计整段 ≈ 31.7 s（4+8 两臂）**，对 120 s 上限有 ≈ 3.8 倍余量。

## 3 样本与统计

### 3.1 数据（不改造题，逐字复用）

- 文本：公开 enwik8 原始字节，DEV 从 `95,000,000` 起 8 段、TEST 从 `97,000,000` 起 16 段，
  间隔 4096 B、每段读 2048 B，UTF-8 替换式解码后取 129 tok，计前 128 位置对后 128 真实 token 的 NLL。
- 事实题：DEV `seed=771001` 16 支持 + 8 缺失；TEST `seed=992003` 32 支持 + 16 缺失。
  五选一闭集（red/blue/green/gold/unknown），有答案题按颜色严格轮转均衡。

**已实测（`verify_sample_parity.py`，exit 0）**：24 段 enwik8 原始字节 sha256 **全部**等于旧实验自存值；
72 条事实题 prompt/id/answer **零差异**；DEV/TEST 提示交集 = 0。⇒ depth 4 的锚点比较有意义。

### 3.2 配对与区间

- 文本按独立段、事实按 case 配对；主指标 `Δ = NLL(8) − NLL(4)`，**负 = 更深更好**。
- 每对 bootstrap 2000 次、seed `20261114`，报均值与 95% 区间。
- `improved_fraction` = `Δ < −1e−6` 的比例；同时报 `harmed_fraction`、`tie_fraction`。
- **退化护栏**（本轮修的真隐患）：若所有 Δ 完全相等，bootstrap 宽度恒为 0，会伪造「显著」。
  `paired_summary` 显式返回 `degenerate_all_equal`，此类样本的判读一律落 `degenerate_undecidable`，
  不得当证据。`n < 12` 另标 `tiny_sample`（DEV 文本只有 8 段，必带此标）。
- 事实题答对率另报 Wilson 95 区间；翻转用**精确 McNemar**（双尾二项，`α=0.05`）判。

### 3.3 depth 4 锚点门（本协议新增的硬门）

同次运行必须复现旧实验 `results.json::text.<split>.<case>.arms.4.nll_per_token`：

- 容差：`max_abs ≤ 0.001 nats` 且 `mean_abs ≤ 0.0001 nats`（`config.json::anchor_tolerance`）。
- id 集合不一致 → 直接判不复现（不进入差值比较）。
- **DEV 锚点不过 ⇒ 不读 TEST，判无效**；TEST 锚点不过 ⇒ `complete=false` 并停。

理由：本协议换了解释器目录与新的 harness 代码，若 depth 4 都复现不了旧读数，
8 的差异就不能归因到「循环次数」，而可能归因到环境漂移。这是把不可比变成可失败的必要条件。

## 4 预登记判据（跑前 binding，写死在代码里）

主判据 `Δ = NLL(8) − NLL(4)`，`marginal_nats_per_token = 0.05`（`config.json`）。

| 类别 | 条件（`study.classify_saturation`） | 判读 |
|---|---|---|
| 继续赚 | CI95 上界 < 0 **且** \|mean\| ≥ 0.05 | `continues_to_pay`：超过训练循环数仍赚 |
| 仅边际 | CI95 上界 < 0 但 \|mean\| < 0.05 | `improves_but_marginal`：**不得**读成「继续赚」 |
| 饱和 | CI95 跨 0 | `indistinguishable`：在 4 之后不可分辨，**不得**读成「等效为 0」 |
| 反转 | CI95 下界 > 0 | `reversed`：超过训练循环数**变差** |
| 不可判 | 所有 Δ 完全相等 | `degenerate_undecidable`：区间无信息 |

- 事实题（有答案题的 `target_absolute_nll`）同形各判一次；`correctness` 另用精确 McNemar 判翻转。
- **NLL 与答对率不一致时并列报告，不合并成单一分数**，也不许二选一叙述。
- 0.05 这个阈值的来源：旧实验已测的 `4−2` 边际收益是 −0.571（DEV）/ −0.828（TEST），
  即 4 步时每翻倍仍有 >0.5 nats 的收益量级。0.05 nats 约为该量级的 1/10，
  按「比已观测边际收益小一个数量级就算不再有实质价值」预先固定。
- **不套 0.014 bpc 带**（那是 13M 训练格的口径，本格是单模型推理期干预）。

## 5 成本口径

- 墙钟**不进判据**（沿用 `project.yaml::validation`）。代码记录每次前向的秒数、
  `peak_allocated_bytes`、`peak_reserved_bytes`、`actual_block_calls`，全部作代价列落盘。
- 逐臂报 block_calls（4→96、8→192），并报实测显存峰值。
- **不做暖计时轮转**（本协议只要代价列，不要精确延迟；热态与冷态混用易误读，`20261114`
  已把「冷启动 8.10 s 不得比暖计时」写成缺陷披露）。

## 6 停手规则与顺序纪律（防止偷读与自我放水）

1. DEV 全部跑完（文本 + 事实，两臂都跑）。
2. DEV 健康门：**用 `config.health_gate_depth`（=4）而非字面量**，有答案 DEV 准确率 Wilson 下界 > 多数类 null（1/4）。
3. DEV 锚点门（§3.3）。
4. 以上两道任一不过 ⇒ 写 `stopped_reason`，**不读 TEST**，`complete=false`。
5. 都过 ⇒ 才跑 TEST，做 TEST 锚点门，再过才 `summarize` + `complete=true`。

代码位置：`run.py` 里 `run_split("dev")` → 健康门 → 锚点 → `if not stopped_reason:` 内先 `build_test_samples()` 再 `run_split("test")`。

**TEST 侧样本（enwik8 test 段字节 + test 事实题 token 化）只在两道门都通过后构建**：`build_dev_samples()` 只读 DEV；唯一一处 `build_test_samples(config, encode)` 调用点在门后（`test_test_build_is_guarded_by_the_gate` 钉住）。

## 7 已知缺陷（继承，不修旧结果）与本次限制

- **旧 `20261114/run.py` 的健康门把深度写成字面量 `"4"`** —— 本协议已参数化为
  `config.health_gate_depth`，并由单测 `test_health_gate_is_declared_depth_not_literal` 守住。**不改旧文件**。
- 旧 `evidence/progress.json` 停在 `phase="forward"` 不是失败标志（本协议不沿用该文件）。
- 旧等价门 `four_then_first` 的 8.10 s 是冷启动，不与暖计时比。
- **本协议只测 4 vs 8，不测 16。** 若 8 仍显著改善，才值得再加一档；若 8 饱和/反转，
  16 的边际问题已被覆盖方向。这是有意的预算取舍，不是遗漏。
- **本协议不能回答**：同算力稠密对照（没有同权重稠密孪生，要另起训练格）；
  增量 decode tokens/s（本协议是完整前缀重算，不是部署加速）；
  「为何 depth 1 退化成随机」的定因。
- **`current_ut` 只用于 cache 索引**（`modeling_ouro.py:320`），该权重**没有步嵌入参数量**，
  所以 8 步是「同一组层再多跑一遍」，模型没见过这个位置；这既是要测的对象，也是
  可能失败的原因，不得事后当免责理由。
- CPU 门（微型随机权重）只证**工程可运行**（块调用、列表长度、退出索引不越界、cache 容量），
  **不产生任何质量读数**，不得替代科学判据。

## 8 独立复核方式

复核者：

1. 跑 `python -m unittest test_study -v`（纯标准库，36 项，应全 PASS）。
2. 跑 `python verify_sample_parity.py`（只读旧结果 + enwik8，应 exit 0）。
3. 跑 `python probe_wide_depth.py --out /tmp/probe.json`（CPU、微型权重、不取锁）。
4. 有授权后跑 `run.py --authorization <json>`，**不可覆盖**：`run.py` 对已存在的
   `results.json` / `evidence/measurements.jsonl` 直接 assert 拒绝。
5. 核对 `results.json`：`anchor_reproduction.dev.pass == true`、`health_gate.passed == true`、
   `complete == true`、`elapsed_seconds < 120`；`evidence/measurements.jsonl` 每条 `text_arm` /
   `fact_arm` 的 `actual_block_calls` 等于 `24 × depth`。
6. 防偷读：`git diff` 确认无「先跑 TEST 再看 DEV」的路径；`evidence/dev-stage.json` 落盘时间
   早于任何 `split: test` 的 journal 记录。
7. 不覆盖旧结果：`git status` 中 `20261114-ouro-fixed-depth/` 下**无修改**。

## 9 进卡前置请求（一句话）

**需要上级放门的理由**：`4 → 8` 是「推理期算力弹性」这条卖点的上界问题，也是唯一能直接
推翻「多算一直赚」的最小实验；它只需 ≈32 s GPU、不训练、不改权重、不下载、可重复。

本协议**未执行任何 GPU 作业**，**无模型自测结果**。
