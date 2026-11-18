# 2.1.3 循环深度（同权重重复前向）· 研究级契约（目标 / 唯一里程碑 / 工作包 / 证据指针）

> 历史派发说明：本文保留当时契约与判读口径，不作为当前研究判词。当前事实与工作包见 `project.yaml`；本轮静态深审接受范围见 `.scratch/2026-11-13-deep-audit/depth-routing/REVIEW-6.md`。


> **本文件是一份 projected 视图，不是事实的家。** 目的、判据、结论、里程碑与工作包字段的
> 唯一之家是 `project.yaml`（本目录）；读数之家是实验目录的 `analysis.md` / `results.json`。
> 本文件只做 `project.yaml` 做不到的三件事：把**派发口径**（工作包的 owner / 预算 / 复核人）
> 写清、把**证据指针**排成一条可走的路、把纪律条款映射到具体命令。**数值一律不在此复制**。

## 1 目标与目的

- **它是干什么的**：让**同一组层参数**在同一个 token 上被重复前向若干遍，用**算力**换**参数**
  —— 参数受限时拿到更大的有效深度，推理期还能按重复次数调算力。见 `project.yaml::innovation`。
- **为什么要做（判什么）**：它要把「深度」与「参数」两个旋钮**解耦**：
  **若同每 token 算力下循环层不输于同算力稠密**，说明参数是瓶颈（多给参数不划算、重复更划算）；
  **若循环更差**，说明层间异质性（每层一套独立权重）在质量上是必需的，这条省参数的路不改变
  「算力该花在哪」的判断。见 `project.yaml::purpose` / `::falsification`。
- **它不是什么**（非目标）：不是「省算力」的机制（它花更多算力），也不是组合实验库
  （组合默认留白，`harness/SCHEMA.md` §4）。与 `2.2.5` 权重共享同题但不同判据方向，两格
  `gaps` 互指、不合并。

## 2 唯一里程碑（验收）

一字不改地取自 `project.yaml::milestone`：一份「循环深度值不值」的判决——在**同每 token 激活
算力**与**同参数量**两个口径下，`repeat2x`（6 组参数跑 12 次）相对同算力稠密（12 层）与同参数
稠密（6 层）的序列级 bpc 与代价列（参数 / 每 token MACs / 峰值显存），含 `n≥2` 的重复次数与
一次「只重复后半段」的归因臂；两问各自有明确答案。

**当前状态**：唯一之家是 `project.yaml::status`（`被否证`）与 `::conclusion` 的并列读法
（milestone 字面成立、价值主张被否证）。本文件不复制判词。

**里程碑已闭环（两 seed，n=2）**：WP1 的四臂（`dense6` / `dense12` / `repeat2x` / `repeat2x-tail`）
在 seed 0 与 seed 1 上各训练 + 评测一遍（`2691` / `2692`，两套判据线各自先绑定后训练），
P0（引擎等值门）/ P1（活性门）/ P2（三对比较）/ P3（两 seed 的复本读法）都有读数，
`2691` 的 `analysis.md` 六问齐全、`2692` 的 `analysis.md` 给复本判读。
残余不是里程碑的一部分，登记在 `project.yaml::gaps`（步嵌入臂 / 第二个重复次数点 /
推理侧口径 / 优化器扫描）。

**工作包闭环方式**：唯一里程碑由一个工作包落地（WP1，见 §3），实验目录
`experiments/2691-repeating-vs-dense-13m/`；判据线 P0–P5 在 `README.md` 里预登记，
训练前用 `python3 tools/prereg_bind.py <实验目录> --contract README.md run.py config.json`
冻结（哈希进 `prereg_binding.json`），读数落盘之后不得改判据。

## 3 工作包（owner / 验收 / 预算 / 状态）

每条工作包的**内容、验收与状态**的唯一之家是 `project.yaml::work_packages`；本表只放
**派发口径**（owner / 预算 / 复核人），不复制任何事实。

| id | owner | 预算（墙钟 / GPU） | 复核人 | 状态（只放指针） |
|---|---|---|---|---|
| WP1 | 轴 2 深度轴 lead（本格单一写入者） | 实耗 70.2 min GPU（`2691` 35.7 min + `2692` seed 1 复本 34.5 min，两套各含 P0 重评 / 四臂评测 / 汇总）+ 冒烟 ≈1.5 min；臂级重试 0 次（预算 8 次、单臂 timeout 20 min） | fresh 复核者（独立上下文，**未派**；本轮判词为 writer 自评，见 `project.yaml::conclusion_review`） | → `project.yaml::work_packages`（`已完成`） |

## 4 证据指针（按顺序走就能复核本项的全部结论）

| 结论 | 指针 |
|---|---|
| **契约与判据线（预登记、绑定后冻结）** | `experiments/2691-repeating-vs-dense-13m/README.md` §4；绑定记录 `experiments/2691-repeating-vs-dense-13m/prereg_binding.json` |
| **臂设计与单因素声明（含设计条件 4 条）** | 同上 §2；`experiments/2691-repeating-vs-dense-13m/config.json::arms` |
| **问一：同算力（`repeat2x` vs `dense12`）** | `experiments/2691-repeating-vs-dense-13m/analysis.md` §3 判据 P2-1；键路径 `results.json::comparisons.q1_same_compute` |
| **问二：同参数（`repeat2x` vs `dense6`）** | 同上 §3 判据 P2-2；键路径 `results.json::comparisons.q2_same_params` |
| **两 seed 复本判读（n=2）** | `experiments/2692-repeating-vs-dense-seed1-13m/analysis.md` §2 判据 P3；键路径 `results.json::comparisons`（seed 1）与 `2691` 的同名键并排 |
| **诊断：深度不足 vs 异质缺失（`repeat2x-tail`）** | 同上 §3 判据 P2-3；键路径 `results.json::comparisons.d1_tail_vs_repeat2x` / `::d2_tail_vs_dense12`；逐深度曲线 `results.json::arm_summary.<臂>.depth_bpc` |
| **代价列：参数 / 每 token MACs / 峰值显存 / 墙钟** | 同上 §5；键路径 `results.json::arm_summary`、`::arms.<臂>.macs_per_token` |
| **仪器可比（P0 重评历史锚）** | 同上 §2 判据 P0；键路径 `results.json::gates.p0_engine` |
| **干预活性（层调用次数 / 重复是否活着 / 恒等等价）** | 同上 §2 判据 P1；键路径 `results.json::gates.p1_liveness`、`::gates.structure`；单测 `experiments/2691-repeating-vs-dense-13m/test_repeat_schedule.py` |
| **附加探针：exit-hook DEV 门校准（exploratory，见 §6；非上述里程碑的一部分）** | `experiments/20261118-hook-exit-gpu/CALIBRATED-DEV-RESULT.md`（结论与七条断言）；读数 `.scratch/2026-11-18-hook-exit/gate-calibrated-20261118.json` + `-binding.json`；预登记阈值网格 `experiments/20261118-hook-exit-gpu/thresholds-g1.json`；对照定义 `experiments/20261118-hook-exit-gpu/PROTOCOL-gpu.md` §4.3（L104）；独立复算脚本 `experiments/20261118-hook-exit-gpu/_verify_calibrated.py`（输出 `PROBLEMS 0`）；落点判据的力分析 `experiments/20261118-hook-exit-gpu/PLACEMENT-POWER-20261118.md`（脚本 `_placement_power.py`，只读再分析，无新运行） |

## 5 纪律映射（本格点名的条款）

- **判据先绑后用**：`python3 tools/prereg_bind.py <实验> --contract README.md run.py config.json`
  在训练之前；`tools/check_tree.py` 的预登记机检覆盖「臂级读数也晚于绑定、代码哈希等于绑定值」。
- **方差带只用于配对读数**：0.014 bpc 带限**配对逐窗口 Δ、20 窗口**；率类/曲线类（逐深度 bpc、
  参数量、MACs、显存）只报数与口径（`harness/methodology.md` §2）。
- **墙钟不进判据**：只作过程量落 `results.json::arm_summary.<臂>.wall_minutes`。
- **资源纪律**：一次一个 GPU 作业；`/tmp/pathlm_gpu.lock` 按臂取/放（`harness/SCHEMA.md` §20.1）；
  单臂 timeout 20 min；卡上更高优先级的常驻项目（`local_lm_research` / `nomos` / `llama-server`）优先。
- **单 seed 的边界**：`n=1`（每臂一个训练 seed）⇒ 只做机制与方向判决，不做量级判决
  （`atlas/playbook.md` 定律 8 的方法论推论）。

## 6 附加探针：exit-hook 自适应深度的 DEV 门校准（交付链改写说明）

本节登记一个**不在 §3 工作包表里**的附加探针（`experiments/20261118-hook-exit-gpu/`）：
它问的不是本节唯一里程碑的「循环 vs 稠密」，而是本格点法的另一个用法——**当早退层不确定时，
门能不能按样本选深度**。它是 exploratory，不产生 `project.yaml::conclusion` 的判词。

**为什么交付链与 §2/§5 的流程不同（关键，别照 §5 复用到本探针）**：
§5 的常规链是「写 `run.py` → CPU 等值门 → `prereg_bind.py` 冻结 → `results.json`」。
本探针实际走的是：**用户本人亲跑 G1 推理 + 本格单一写入者事后独立复算**；该目录的结论文档就是
`experiments/20261118-hook-exit-gpu/CALIBRATED-DEV-RESULT.md`（**以此为唯一结论文档**，
切片根不再保留副本），读数在
`.scratch/2026-11-18-hook-exit/gate-calibrated-20261118.json`（同目录有 `-binding.json`
与其 `used_hashes` 八项）。

因此本目录**有意不补**两件常规链的标本，理由写在这里以免日后被当成缺漏：

- **不补 `prereg_binding.json`**：`prereg_bind.py` 要求绑定记录的提交严格早于读数提交；
  该探针的读数已先于任何绑定落盘，事后补一份等于伪造时序，违反「不签事后追认」纪律。
  该探针的预登记实质是 `thresholds-g1.json` 里的阈值网格（跑前已冻结、跑后被精确复现），
  这一点的证据在结论文档 §3 第 7 条。

  **缺 `prereg_binding.json` 的实际代价（不得省略）**：没有绑定记录 ⇒ 本次 G1 **不是预登记实验**；
  `selected_threshold=0.07316648587584496` 是在 **DEV 上选出来的** ⇒ 它只能当**乐观上界**，
  不能当泛化证据。`thresholds-g1.json` 的冻结能支撑「阈值网格不是跑后编的」，
  但**不能**替代「判据线在读数前已冻结并入库」这层更强的东西。读结论时请按
  `scientific_scope=optimistic_upper_bound_not_generalization` 理解，不要突破它。
- **实际重放入口**。校准和匹配对照由 Codex 使用本地冻结权重执行。两个可运行的驱动是
  [校准 DEV](.scratch/2026-11-18-hook-exit/gate_calibrated.py) 和
  [固定位序复测](.scratch/2026-11-18-hook-exit/gate_registered_control.py)。使用本地 Ouro 解释器，
  每次指定新的输出文件。同目录保留输入哈希、原始结果和锁日志。固定位序复测沿用校准跑得到的
  在线策略读数，通过 `--pilot` 指向该记录。这两份驱动均仅访问 DEV。

**读这份产物时必带的三条边界**（详见该文档 §3–§6，此处只列口径，不复制数值）：

1. 对照臂的实际深度划分是 shuffle 式（depth3 落在 idx 2,3），**不符** `PROTOCOL-gpu.md` §4.3
   的「按 DEV 索引确定性划分」；面板总步数仍精确配平，但报告的 Δ 不是预登记规则意义上的 Δ。
2. 多数样本两臂同深度 ⇒ 结构性并列，有效信息只来自少数被门降深度的例；故
   `indistinguishable` 是**统计力不足**，不是等价性证明，也不是「早停质量安全」的正面证据。
3. 该探针的 Δ 机制解释（`CALIBRATED-DEV-RESULT.md` §5）给出比「不可分」更强的信息：
   Δ 完全由「哪些题被降成深度 3」决定。**下一步该问的不是「Δ 是否显著」，而是「门的落点是否
   优于随机落点」**，需要更多**由门决定的**例，而非更多题。这条判据的确切力上界已算出，见
   `experiments/20261118-hook-exit-gpu/PLACEMENT-POWER-20261118.md`：本批可测例仅 4，精确单侧
   p 下界 `1/C(4,2)=0.167`，故 α≤0.05 下无论效应大小都无法给证据；需 m≥7（α=0.05）/ m≥15（α=0.01）。

`held_out_test_accessed=false`、`split=dev`、`calibration="same_dev_set; exploratory result only"`；
产物自带 `not_human_acceptance=true` / `quality_claim=false` ⇒ 本探针的结论**不是真人验收**。

## 7 预登记口径的固定位序复测（index_order 对照，已跑）

§6 与 §4 表格里登记的读数是校准跑的 **shuffle 落点**口径；那条读数的 Δ 不是 `PROTOCOL-gpu.md` §4.3
预登记规则下的 Δ。此后另跑了一次**按预登记规则取落点**的复测（驱动
`.scratch/2026-11-18-hook-exit/gate_registered_control.py`，`--pilot` 指向校准记录），产物是
`.scratch/2026-11-18-hook-exit/gate-registered-control-20261118.json`
（11065 B，sha256 `4a279afe6efb1d877d37c16a9ca38b78e8ff554c01544d2002e5ebb2219a27d4`；
顶层记录 `registered_control="index_order"`，`pilot_sha256` 与校准产物一致）。

读数为 supported-facts 面板 n=16：mean −0.012324、CI95 [−0.238089, +0.199768]、
improved 0.125 / harmed 0.125 / tie 0.75，判词 indistinguishable；`text` 面板 8 例两臂同深 Δ0、
`missing_facts` 面板 8 例同 Δ0，均为结构性退化（这两块不含门的信息）。

落点（策略臂与固定臂深度不同的例）为 dev-001、dev-008（策略臂深度 3）与 dev-014、dev-015
（固定臂深度 3），即 DEV 索引序的前两位与末两位，符合 §4.3「按 DEV 索引确定性划分」；
其余 12 例两臂同为深度 4、逐位相同 NLL。

两套数并存，各自的口径是：

- **校准跑**（`.scratch/2026-11-18-hook-exit/gate-calibrated-20261118.json`，22565 B，
  sha256 `bdc479cd2ecd3b6a629417536982362547e9e37f4225fb4e0a79cc4669c4bf9c`）：pilot 实测的
  shuffle 落点（深度 3 落在 idx 2,3），mean −0.039475、CI [−0.280879, +0.189325]。
  **不是**预登记规则下的 Δ。
- **本节复测**：按 §4.3 的索引确定性划分取落点，mean −0.012324、CI [−0.238089, +0.199768]。
  这是**预登记口径**的那一次。

两套数都是 DEV 上的 exploratory 读数，都不产生 `project.yaml::conclusion` 的判词；
本节只登记两套数各自的口径，**不对「哪一套更权威」做裁决**。

**方向怎么读**：面板里存的 `stored_delta = strategy_nll − fixed_nll`，符号跟着「哪一臂被叫 strategy」
走，不能当方向读。要判方向须按同一例的 `NLL(d4) − NLL(d3)` 折算：四例分别为 dev-001 −0.755262、
dev-008 −0.842881、dev-014 −1.061635、dev-015 −0.733699，四例全负 ⇒ 深度 4 的 NLL 更低、
深度 3 更差。这是**事后逐例折算**、n=4，不是预登记的统计量，与池化读数的 indistinguishable 不冲突。

**执行者与验收的现状（只登记，不改写）**：本节两个产物都是 DEV 探索读数，
`held_out_test_accessed=false`、`split=dev`，产物自带 `not_human_acceptance=true` / `quality_claim=false`
⇒ **不是真人验收**。那次 GPU 执行的实际执行者以原始产物与运行日志记录的字段为准；
本文件不据口述改写身份叙述、也不据此主张任何真人验收。§6 对该执行者身份的表述目前存在两种写法，
其归属不在此裁定（留待上层取舍）。

**仍待定的一条**：是否把「每例双深度取法」升格为协议层新 prereg（新增契约 + 重绑时序），
属研究设计层决定。本文件不自行改 `PROTOCOL-gpu.md`、也不在本节预先认定。

## 8 上层裁决回报（append-only，2026-11-18T11:06Z）

本节只登记上层已经作出的裁决，用于取代 §7 末尾那条「仍待定」的表述；**§7 正文与其中所有读数、§4/§6 表格均不改动，本文件既有字节一个不变**（本节为纯追加，追加前后前缀逐字节相同）。

1. **§6 L89 / L107 执行者身份叙述：不统一、不改写正文。** 上层裁决为保持 §6 原样，下游一律以 §7 的中立口径为准 —— 产物自带 `not_human_acceptance=true` / `quality_claim=false`，实际执行者以原始产物与运行日志记录字段为准，本文件与下游均不写「用户亲跑」「Codex 执行」这类归属表述。
2. **项目级最终验收已收并接受**：`review-fourarm-cloze-v3/PROJECT-ACCEPTANCE.md`（判词：在「代表系统＋判别证据＋明确边界」意义上收口通过、无阻塞缺口、不是真人验收）；其链接已由上层接回 `docs/plan.md` L27。
3. **「每例双深度取法」是否升格协议层新 prereg：本阶段不新开。** 本阶段以已执行并复核的`index_order` 对照作为有界代表；该取法留待下一轮扩大样本、辨别路由收益时**另行预登记**（届时才改 `PROTOCOL-gpu.md` 并新增契约与绑定时序）。⇒ §7 末条「仍待定」由本条取代，本阶段不再是待决项，也无需真人即时裁决。

**本文件仍未改动 `PROTOCOL-gpu.md` 任何字节**，也未据此认定为预登记结论；§7 四例`NLL(d4)−NLL(d3)` 全负仍是事后逐例折算、n=4、非预登记统计量。

— 本节同样标注：**不是真人验收。**
