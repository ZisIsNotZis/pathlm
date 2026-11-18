# 预登记：钩子自适应停深的「等价」与「同预算不亏」（真权重，DEV-only 最小切片）

> 本文保留一体化驱动的原试验设计。已完成的分段 GPU 执行见 §7。
> 需 `/pathlm` 放门（授权单）后才能跑 cuda；CPU 门不需要授权。
>
> 与[旧草案](../../.scratch/2026-11-18-hook-exit/PROTOCOL-gpu.md)的关系：**本文件取代其 §3 的 G1 阈值网格**，
> 其余（G0 等价判据、数据重建口径、预算、锁、局限披露）沿用并在此重述。旧文件的 pilot 读数
> `gate-policy-dev-20261118.json` **无授权单**，只作切片自查，不当对照证据。

## 0 两个阶段，分开判

| 阶段 | 问题 | 失败后果 |
|---|---|---|
| **G0 等价门** | 真权重 + bf16 + `use_cache=false` 单样本 prefill 下，钩子停 s 与原生浅层 s+1 的 logits 是否一致？块调用是否真的下降？ | 不一致 ⇒ 钩子路径**作废**，不做 G1；不调容忍度蒙过去 |
| **G1 同预算少执行** | 在**平均实际块调用配平**下，DEV 预登记的自适应停策略能否不劣于同预算混合固定深度？ | 配不平 ⇒ 报 `not_pairable` 并停，不硬凑 |

## 1 资源、预算、锁（写死）

| 项 | 值 |
|---|---|
| 权重 | 仅本地 `.tmp/ouro-1.4b/574fa66cb8bf5abdc979642d01cf2b79b16bfab1`（逐文件 sha 核验），不下载 |
| 硬件 | 单卡 RTX 5080 16GB，`torch_dtype=bfloat16`，`attn_implementation=eager`，`use_cache=false` |
| 锁 | `D:/tmp/pathlm_gpu.lock`（`gpu_lock.py`，`timeout=20`）；**CPU 门不取锁** |
| 墙钟上限 | **180 s**（`config.json:max_seconds`）；超时保 `complete=false`，已落盘读数保留 |
| 断言 | 拒绝覆盖已有结果；该计划版的独立 CPU 门记录尚未产出 |

## 2 数据（确定性重建，不造新数据）

**不造新数据。** 复用 `20261118-wide-depth-4v8/config.json` 的同一 enwik8 偏移/步长、同一事实题种子与模板
（`study.make_cases` / `study.read_text_segment` 是纯确定性函数），**重建**出逐例相同的输入：

- G0：DEV 文本前 **3** 条 + DEV 事实题前 **3** 条，共 6 个样本（`g0_text_count`/`g0_fact_count`）；
- G1：DEV 文本全 **8** 条 + DEV 事实题 **24** 条（16 supported / 8 missing），共 32 个样本。

**为何是重建而非直接读**：已提交的 `measurements.jsonl` **不含 input_ids**，每条 `text_arm`/`fact_arm`
的 `payload.metrics` 只有 `input_tokens` 计数。因此重建后**必须逐例核对**：每例重建出的
`len(input_ids)` 等于该 case 在 measurements.jsonl 里的 `metrics.input_tokens`。任一不符即判「重建错误」，
停止，不做 G0（`study_gpu.check_reconstruction`）。

测试集：**不读**。`test_split_accessed=false` 逐层落盘。

## 3 G0 等价（逐例，硬断言；沿用旧协议 §3）

对每个样本、每个停深 s ∈ {0,1,2,3}：
1. `hooked(s)`：`total_ut_steps=8` 不动，在 `early_exit_gate` pre-hook 里第 s 次调用处抛 `EarlyExitSignal`，
   带出 hidden，`finally: handle.remove()`，`logits = model.lm_head(signal.hidden)`（与[作者源代码](../../../../../.scratch/2026-11-14-project-completion/program/ouro-modeling-upstream.py)的读出同构）；
2. `native(s+1)`：`total_ut_steps=s+1`，原生跑，`exit_at_step=s`；
3. 比对 `max_abs`、`mean_abs`、`argmax_equal`，并报实测块调用。

**预登记阀值**（`config.json:equivalence_limits`，不事后放宽）：`max_abs ≤ 2**-6`、`mean_abs ≤ 2**-8`、`argmax` 全等。
同时必须报**核验的实际块调用**：`hooked(s)` 的层 hook 计数 == `24 × (s+1)`，且 **< `24 × 8 = 192`**。
只报 logits 一致而不降块调用，不算通过。

## 4 G1 同预算少执行（只跑 DEV）

### 4.1 阈值网格：为什么换掉旧网格（这是本文件的核心修正）

旧 `config.json:g1_thresholds = [0.5, 0.75, 0.9, 0.95, 0.99]` **必须废弃**。已核实（CPU 可分性，见
`../../.scratch/2026-11-18-hook-exit/separability-cpu-20261118.json`，sha256 `acc7d0908cf8…`）：

- DEV `supported_facts`（n=16）的 gate 值**三档不重叠**：
depth2 `6.894e-7–5.144e-5`、depth3 `0.032590–0.080357`、depth4 `0.418222–0.466603`；
- 旧网格下界 **0.5 高于两面板的全部 gate 值**（facts max 0.4666、text max 0.2393）
  ⇒ 门从未触发，pilot 里策略退化成「永远跑满 4 步」，与固定深度无差。**根因是网格下界选错，不是信号不存在。**
- 有意义的分裂阈值（`spreading_thresholds` 且 t ≥ 1e-3）共 **18 个**，跨 `0.0367695–0.0803575`，平均轮数 3.0625→3.9375；**没有一个落在 depth2**（facts depth2 门值 max 仅 5.144e-5，远低于 1e-3）⇒ 新网格下 depth2 恒不可达，策略只在 depth3/depth4 之间选。

**预登记新网格**：每个 t 取 facts 排序后 depth3 门值**相邻两项的中点**，使 16 例被恰好划成 k 例停 depth3 / 16−k 例落 depth4，且对该 k 的余量最大（不因浮点舍入翻档）：

| t | 取中点区间的实测端点 | depth3 例数 | depth4 例数 | 平均轮数 |
|---|---|---|---|---|
| **0.04243218153715134** | (0.04084571450948715, 0.04401864856481552] | 12 | 4 | 3.25 |
| **0.050706684589385986** | (0.05033063143491745, 0.05108273774385452] | 10 | 6 | 3.375 |
| **0.05708449147641659** | (0.05582314357161522, 0.05834583938121796] | 8 | 8 | **3.5** |
| **0.06467919796705246** | (0.06278920918703079, 0.06656918674707413] | 5 | 11 | 3.6875 |
| **0.07316648587584496** | (0.07263670116662979, 0.07369627058506012] | 2 | 14 | 3.875 |

**初稿的错误（已修正，留档）**：第一版把阈值写成「实测门值四舍五入到 6 位」（`0.044019`、`0.058346`…）。但 `0.044019 > 0.04401864856481552`、`0.058346 > 0.05834583938121796`，在 `gate >= t` 规则下方向翻转，实际得到 11/5 与 7/9，**不是**声称的 12/4 与 8/8。舍入把余量压成负值，是本轮唯一实质缺陷，已全部改为中点。

写入覆盖层 `thresholds-g1.json`（**不改 `config.json`**：其 sha `6cc33b1a…` 已绑进
`gate-frozen-20261118-binding.json` 与 `gate-policy-dev-20261118-binding.json` 两条既有证据，改它会破既有绑定）。
计划版一体化驱动尚未产出。该驱动读取覆盖层并断言（任一不过即失败）：

1. 长度 5、全部 **t ≥ `guard_min_threshold` = 1e-3**；
2. 全部落在 `guard_band`：`low_exclusive < t <= high_inclusive`，且 `t > max(facts depth2 门值)`、`t <= min(facts depth4 门值)`；
3. 覆盖层 `source_sha256` == 运行时现算的 `separability-cpu-20261118.json` sha256；
4. 按 `gate >= t` 规则重算 `expected_depth_counts` 逐条相等。

事后不得增删阈值、不得调 `guard_min_threshold` / `guard_band`。

### 4.2 策略与路由（1-based depth 语义，走 `adaptive.py`）

`study_gpu.stop_step_from_gate` 是 **0-based step** 且回退值 `MAX_STOP_STEP=4`（实践为已执行 5 步），
与协议「最多 4 步」不一致；该文件 sha `a26ae697…` 已冻结，**不改**。本切片路由一律走 `adaptive.py`
（1-based depth ∈ `[MIN_DEPTH=2, MAX_DEPTH=4]`，`block_calls == 24 × depth`），差异由 `test_adaptive.py` 回归。

- 路由位置：`text` 用**位置 0**（只见第一个 token，对整段 NLL 打分 ⇒ 无泄漏）；
  `fact` 用**末位**（只见完整 prompt，不含目标 token，对末位 target NLL 打分）。`routing_uses_future_tokens=false` 逐例落盘。
- 判停：从 depth 2 起，一旦该深度的 route gate sigmoid ≥ t 就停在该深度；无则跑满 depth 4。
- `t` 从新网格里选 **DEV 上 NLL 最优**者；平局取更大 t（更迟停）。

### 4.3 同预算对照（父路径要求的对照定义，预先固定）

1. 对 32 个 DEV 样本跑 S-gate，得每例实际 depth `d_i`，总步数 `S=Σd_i`，平均 `C=S/n`；
2. 对照臂 = **预固定平均轮数**的混合固定深度：`floor(C)` 与 `ceil(C)` 两档，按 DEV 索引**确定性**划分
   （`study_gpu.paired_fixed_assignment`，不随机、不按策略深度排序），使两档之和**恰等于 S（容差 0）**；
3. 无法精确配平 ⇒ 报 `not_pairable` 并停，不硬凑。

主指标：配对 **ΔNLL = NLL(策略) − NLL(同预算对照)**，逐例；bootstrap 2000 次、seed 20261114、CI95。
判词（`study.classify_saturation`，`marginal_nats_per_token=0.05`）：CI 上界 < 0 ⇒ 策略胜；CI 跨 0 ⇒ **不可分**
（不得声称早退有实用价值）；CI 下界 > 0 ⇒ 策略更差。事实题答对率同形各判一次，不一致时**并列报**，不合并。

### 4.4 预登记的预期退化（不得事后当失败）

DEV `text` 面板（n=8）**无可分性**：depth2 `5.83e-5–6.21e-5` 与 depth3 `5.14e-5–5.48e-5` 穿插，
唯一伪切分 t=6.21e-5 两侧都在噪声底。**新网格下 text 全部落 depth 4**（因 depth2/3 都远低于任何 t ≥ 1e-3）。
**这是预期退化，预登记在先**：text 面板不提供策略优于固定的证据，`text` 与 `supported_facts` **分面板各报**，
不得合并、不得用 text 的退化否证 facts 的可分性。

## 5 必须披露的局限（写进结果，不得略）

1. **DEV 同时用于选阈值与报读数** ⇒ 结果乐观，不是泛化证据。
2. **阈值网格本身由同一 DEV 面板的门值分位导出** ⇒ **双重乐观**。本切片只回答「路由信号存在、链路能跑通、方向不悖」，
   科学定位 `scientific_scope = optimistic_upper_bound_not_generalization`；`dev_selects_and_reports = true`。
3. **`use_cache=false` 单样本 prefill**：不做增量缓存；真正可变深度增量缓存（Ragged KV）另做可辨别验证，本协议不覆盖。
4. **不扫 8/16 步**：G1 上限为 4（= 训练循环数）。8 步已在 wide-depth-4v8 证实纯文本 NLL 变差；本阶段问的是
   「能否用更少算换同等质量」，不在 8 步上重复。
5. bf16 下的等价阀值是**约定**不是证明：只允许 4 ulp 舍入差，且 argmax 必须全等。
6. **不是真人验收**：全部读数为模型自测。

## 6 CPU 门

纯 CPU 检查使用 `python -m unittest test_study_gpu test_adaptive` 和 `check_thresholds.py`，
分别验证统计、路由与阈值文件。独立 CPU 门 JSON 是计划版一体化驱动的预期输出，尚未产出。

## 7 实际执行入口

- [冻结权重 G0](../../.scratch/2026-11-18-hook-exit/gate_frozen.py) 保留真实块调用和 logits 等价证据。
- [校准 DEV](../../.scratch/2026-11-18-hook-exit/gate_calibrated.py) 实跑自适应路径并使用同预算对照。
- [固定位序复测](../../.scratch/2026-11-18-hook-exit/gate_registered_control.py) 补测按原计划分配的固定基线。
- [实际报告](CALIBRATED-DEV-RESULT.md) 节选开发集结果并解释可外推范围。

## 8 需要放门的理由

GPU 时长 ≤ 180 s，单卡单次，可复做；不改权重、不造数据、不改旧读数、不覆盖任何既有 JSON。
计划版一体化执行需另做独立绑定。上述已经完成的分段实跑各有原始输入哈希和实际预算，见驱动所在目录。
