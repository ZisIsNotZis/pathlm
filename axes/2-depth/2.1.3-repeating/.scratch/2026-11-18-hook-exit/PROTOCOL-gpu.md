# 预登记：1.4B 真权重上的「钩子固定停深等价」与最小同样本真实少执行

> 状态：**未执行**。本文件不含任何模型读数；GPU 未启动、未取锁。
> 需 `/pathlm` 放门后才能跑。前置已完成（纯 CPU）：`../2026-11-18-hook-exit/REPORT.md`
> 与 `probe_hook_exit.json` —— 微模型上钩子停 s 与原生浅层 s+1 **逐位相等（7/8 停深 max_abs=0.0）**，
> 块调用实测 `4(s+1)`。本协议把这两条在真权重上复验，然后才谈「策略能否在同预算下不亏」。

## 0 两个阶段，分开判

| 阶段 | 问题 | 失败后果 |
|---|---|---|
| **G0 等价门** | 真权重 + bf16 + `use_cache=false` 单样本 prefill 下，钩子停 s 与原土浅层 s+1 的 logits 是否一致？ | 不一致 ⇒ 钩子路径**作废**，不做 G1（不调容忍度蒙过去） |
| **G1 同预算少执行** | 在**平均实际块调用配平**下，dev 预登记的自适应停策略能否不劣于最强固定深度？ | 配不平 ⇒ 报「不可配平」并停，不硬凑 |

## 1 资源、预算、锁（写死）

| 项 | 值 |
|---|---|
| 权重 | 仅本地 `.tmp/ouro-1.4b/574fa66cb8bf5abdc979642d01cf2b79b16bfab1`（sha 核验），不下载 |
| 硬件 | 单卡 RTX 5080 16GB，`torch_dtype=bfloat16`，`attn_implementation=eager`，`use_cache=false` |
| 锁 | `D:/tmp/pathlm_gpu.lock`（`gpu_lock.py`，`timeout=20`）；**CPU 步骤不取锁** |
| 墙钟上限 | **180 s**（`max_seconds`）；超时保 `complete=false`，已落盘读数保留 |
| 显存预估 | ≤ 3.2 GB allocated（历史实测 2.79 GB @depth8） |
| 断言 | 拒绝覆盖已存在的 `results.json` / `evidence/measurements.jsonl` |

## 2 数据（最小同样本：确定性重建，不造新数据）

**不造新数据。** 复用 `20261118-wide-depth-4v8/config.json` 的同一 enwik8 偏移/步长、同一事实题种子与模板
（`study.make_cases` / `study.read_text_segment` 都是纯确定性函数），**重建**出逐例相同的输入：
- G0：DEV 文本前 **3** 条 + DEV 事实题前 **3** 条，共 6 个样本；
- G1：DEV 文本全 8 条 + DEV 事实题 24 条（16 supported / 8 missing），共 32 个样本。

**为何是重建而非直接读（已核实，勿再写错）**：已提交的 `measurements.jsonl`（195 条）**不含 input_ids**；
每条 `text_arm`/`fact_arm` 的 `payload.metrics` 只有 `input_tokens` 计数（外加 nll / 块调用 / 显存 / 耗时）。
因此重建后**必须逐例核对**：每例重建出的 `len(input_ids)` 等于该 case 在 measurements.jsonl 里的
`metrics.input_tokens`（同一 split/case 的各 depth 应同值）。任何一条不符即判「重建错误」，停止，不做 G0。

用途对半分：G0 只验数值等价；G1 用 **DEV 选策略 + DEV 报读数（不再分 holdout）**，并明写这一限制：
DEV 既选策略又报读数 ⇒ 结果是**乐观上限**，不可当作泛化证据。这是有意的最小切片。

## 3 两个阶段的具体做法

### G0 等价（逐例，硬断言）

对每个样本、每个停深 s ∈ {0,1,2,3}：
1. `hooked(s)`：`total_ut_steps=8` 不动，在 `early_exit_gate` pre-hook 里第 s 次调用处招 `EarlyExitSignal`，
   带出 hidden，`finally: handle.remove()`，`logits = model.lm_head(signal.hidden)`（与 `:806` 同构）；
2. `native(s+1)`：`total_ut_steps=s+1`，原生跑，`exit_at_step=s`；
3. 比对：`max_abs(logits)`、`argmax_equal`、`last_position_logits_max_abs`。

**预登记阀值**：bf16 允许逐位不等。要求 `max_abs ≤ 2 ** -6` (≈0.015625) **且** 最后位置 `argmax` 全等；
`mean_abs ≤ 2 ** -8`。阀值依据：bf16 尾数 8 位，同一次计算不同 batch/KV 路径的舍入差异典型在 1 ulp 量级（`2**-8`），
取 4 ulp 作 max 上限。**不事后放宽**；超过即 G0 失败，停止，不做 G1。

同时必须报**核验的实际块调用**：`hooked(s)` 的层 hook 计数 == `24 × (s+1)`，且 **< `24 × 8 = 192`**。
只报 logits 一致而不降块调用，不算通过。

### G1 同预算少执行（只跑 DEV，最小切片）

先定策略（只用 DEV 已算出的状态，预登记一个，事后不得改）：

- **S-gate**：在第 s 步结束后用 `early_exit_gate` 的 `sigmoid` 概率；若 `max_tokens(sigmoid) ≥ t` 则停。
  `t` 从 `{0.5, 0.75, 0.9, 0.95, 0.99}` 里选，选中 **DEV 上 NLL 最优**者；平局取更大 `t`（更迟停）。
- 保底：第 1 步后不早于 s=1 停（最多停 4 步内）；最多跑到 4 步（**恰等于训练循环数**，不超 8）并说明理由：
  8 步已在 wide-depth-4v8 证实纯文本 NLL 变差；本阶段问的是「策略能不能用更少算换同等质量」，不在 8 步上重复。

**两臂按平均实际块调用配平（不用墙钟）**：
1. 先对 32 个 DEV 样本跑 S-gate，得每例实际停深 `s_i`，平均 `mean_steps`；
2. 对照臂 = **固定深度 C**，其中 `C = mean_steps`；若 `C` 非整数，则用**混合固定臂**：
   `floor(C)` 与 `ceil(C)` 按比例分配到样本（用 DEV 索引确定性划分，不用随机），使 `sum(块调用)` 与 S-gate **相等（容差 0）**；
3. 若无法做到 `sum` 相等（例如 `C` 落在两整数之间且样本数不够分配），报 `not_pairable` 并停。

主指标：配对 Δ NLL(策略 − 同预算对照) 逐例，bootstrap 2000 次、seed 20261114、CI95。

**预登记判据**：
- 策略胜：CI 上界 < 0；
- 不可分：CI 跨 0 ⇒ 不得声称早退有实用价值；
- 策略更差：CI 下界 > 0。
- 事实题答对率同形各判一次，不一致时**并列报**，不合并。
- 若 G0 未过 ⇒ 不跑 G1。若 G1 无法配平 ⇒ 报告并停。

## 4 必须披露的局限（写进结果，不得略）

1. **DEV 同时用于选策略与报读数** ⇒ 结果乐观，不是泛化证据；本切片只用最小样本回答「链路能不能跑通且方向不悖」。
2. **`use_cache=false` 单样本 prefill**：不做增量缓存。「真正可变深度增量缓存（Ragged KV）另做可辨别验证」，本协议不覆盖。
3. **不扫 8/16 步**：G1 上限为 4（= 训练循环数）；深度档位不只看 16 层，也不只看 8 步 —— 但本切片主动限制在 ≤ 4，因为这不是「再测更深受益」，而是「同预算下策略是否等价」。
4. bf16 下的等价阀值是**约定**，不是证明；它只允许 4 ulp 舍入差，且 argmax 必须全等。

## 5 交付物

- 草案设想的一体化入口 `run_gpu.py` 尚未产出；本目录的分段实跑由 `gate_frozen.py`、`gate_calibrated.py` 和 `gate_registered_control.py` 执行。
- `evidence/measurements.jsonl`（每前向一条：样本 id、臂、停深、块调用、是否 early-exit、max_abs 对比）；
- `results.json`（`complete` / `stopped_reason` / `equivalence_gate` / `same_budget` / `block_calls_summary` / 峰值显存）；
- `REPORT.md`（含上节局限、一句判词、标「模型自测，不是真人验收」）。

## 6 前置

需要放门的理由：GPU 时长 ≤ 180 s，单卡单次，可复做；不改权重、不造数据、不改旧读数。
**本文件不执行任何 GPU 作业。**
