# 交付：超过训练循环数（4 → 8）的真 GPU 探针（已执行）

> **模型自测，不是真人验收。** 已走完预登记链：commit `869b54f1…` → 授权 → 单卡取锁 → 真权重前向。
> 全部读数存 `results.json`（sha256 `db8ba1b7b35dd4d79f489b98fb84cbbe4f2d47fe73278bad6ee4b3eb7cd33826`）与
> `evidence/measurements.jsonl`（195 行）。

目录：`experiments/20261118-wide-depth-4v8/`（初稿在 `.scratch/2026-11-18-protocol-8-16/`，已按 parent 裁决 B 提升）。

## 0 执行结果（2026-11-18 16:45，run 后追加）

`complete=true`、`stopped_reason=null`、`error=null`、`elapsed_seconds=42.83`（预算 120 s，余量 2.8×）。
单卡独占（`gpu_lock_acquired`→`released`）；depth-8 前向峰值 **2786.8 MiB allocated / 3056.0 MiB reserved**（16 GB 卡约 19%）；
depth-8 单前向 0.285 s。样本量：text dev 8 / test 16；facts dev 24（16 supported + 8 missing）/ test 48（32 + 16）。

**两道门都过：**
- **DEV 锚点**：depth-4 逐例 NLL 与 `20261114-ouro-fixed-depth` 完全一致，`max_abs=0.0 / mean_abs=0.0`（容差 0.001 / 0.0001）⇒ 8 的解释在同环境下有效。TEST 锚点复跑同样 `max_abs=0.0`（n=16）。
- **DEV 健康门**：depth-4 事实题 supported 15/16 = 0.9375，Wilson95 [0.7167, 0.9889]，多数类 null 0.25 ⇒ `passed=true`。

**读数（均为模型自测，不是真人验收）：**

| 面板 | dev | test | 判定 |
|---|---|---|---|
| 纯文本 `Δ=NLL(8)−NLL(4)` | +0.0514 [0.0335, 0.0723]，8/8 全变差 | +0.0891 [0.0504, 0.1340]，13/16 变差 | **reversed**（8 更差，两 CI 均不含 0） |
| 有答案的事实题 target NLL `Δ` | 16 条，−0.1462 [−0.2646, −0.0290] | 32 条，−0.3259 [−0.4391, −0.2156] | **continues_to_pay**（8 更低，CI 不含 0） |
| 事实题 supported 准确率 | 4:0.9375 → 8:1.0 | 4:0.875 → 8:1.0 | 提高但**不显著**：精确 McNemar p=1.0(dev) / 0.125(test)，α=0.05；翻转全为 rescued（1/16、4/32），broken=0 |
| unknown 拒答准确率 | 4:1.0 → **8:0.75** | 4:1.0 → **8:0.8125** | **退化**：8 步更倾向对「不知道」的题硬答 |

**一句话科学结论**：同一环境、同样本下，把循环从 4 提到 8 **不是单调更好**——纯文本语言建模显著变差；
事实题 target token 概率显著变好但准确率提升不可证；「不知道就说不知道」的能力明显退化。
**「继续赚」只成立于事实题 target NLL 这一个面板，不能外推为整体变强。**

**同一批事实题的三个口径并列（父路径从 `results.json` 逐条重算，不取新读数）：**

| 口径 | dev | test |
|---|---|---|
| 全部题（supported + missing，n=24 / 48） | **+0.2046**（24 题中 15 题变差） | **+0.1073**（48 题中 20 题变差） |
| supported 子集（n=16 / 32，即本报告唯一正收益面板） | −0.1462（9 好 / 7 差） | −0.3259（28 好 / 4 差） |
| missing 子集（n=8 / 16） | **+0.9063**（8 题全变差） | **+0.9738**（16 题全变差） |

加权恒等式两分裂均残差 0（`n_all·Δ_all = n_sup·Δ_sup + n_miss·Δ_miss`）。
⇒ 正收益只在 supported 子集的事实题 token 概率上成立；**对全部事实题、对 missing 题都不成立**。

**对账（SCHEMA §12）**

- 算术。target NLL 以全词表概率计算 `−log p(target)`，下界为 0，无有限上界。两臂的差可正可负。测试集有答案题的 32 对里，28 对的 target NLL 下降，4 对上升。闭集准确率另由五个候选的 argmax 计算，范围为 [0, 1]，测试集 28/32 到 32/32。四次翻转不足以过预登记准确率门。
- 任务。两臂的模型权重、输入 token、预测位置与目标一致。文本比较相同位置的真实下一 token，事实题比较相同提示的最后位置。无答案题另报拒答，未混进有答案题的 target NLL。
- 口径。训练后冻结推理的 NLL 逐样本配对，使用相同 bf16、eager 和无缓存路径。各样本分别执行 96 和 192 个块。质量差对应两档实际执行量，墙钟和显存另报。本实验保留两档的完整质量与计算代价，未执行同预算自适应对照。

## 1 执行前结论（历史，保留）

**代码层就绪，等外部放门。** 唯一新问题是「循环从 4 提到 8（超训练循环数一倍）时
质量继续/饱和/反转」；协议写死了可失败的判据与停手规则，`check_ready.py` exit 0。

## 2 本轮实测证据（全部纯 CPU / 只读旧结果）

| 证据 | 文件 | 结果 |
|---|---|---|
| 作者源码：`total_ut_steps` 只控循环与 cache 容量，无内部 halting | [作者源码快照](../../../../../.scratch/2026-11-14-project-completion/program/ouro-modeling-upstream.py)，第 512、543、546、592、608 行 | 循环体是 `range(self.total_ut_steps)` 无条件跑满；`gate_list` 只参与 logits 加权 |
| CPU 可运行性门（微型随机权重） | `probe_wide_depth.py` → `probe_wide_depth.json` | d=4/8/16 block calls = 16/32/64（=layers×depth）；`hidden_states_list`/`gate_list` 长度 = depth；`exit_at_step=depth-1` 取到的 hidden **逐位等于**末状态；cache 容量 = layers×depth。**all_checks_pass=true** |
| 样本与旧实验逐字一致 | `verify_sample_parity.py` | 24 段 enwik8 原始字节 sha256 **全匹配**；72 条事实题 prompt/id/answer **零差异**；DEV/TEST 提示交集 0。exit 0 |
| 成本外推（线性拟合，三点残差 ≤1.45%） | `extrapolate_cost.py` → `cost-extrapolation.json` | depth 4 前向 9.1 s、depth 8 前向 17.9 s；加载开销 ≈4.7 s；**两臂预计整段 ≈31.7 s**（上限 120 s） |
| 统计与判读单测 | `test_study.py` | **45 项全 PASS**（2026-11-18 重跑：`Ran 45 tests ... OK`，exit 0；含退化护栏、锚点门、McNemar、三分类） |
| 授权门负向测试 | 内联执行 | 拒绝 `allow_gpu=false`；拒绝 `max_seconds=600` |
| 一键就绪检查 | `check_ready.py` → `ready-check.json` | **CODE READY**；唯一 warning = 缺 `prereg_binding.json` |

## 3 本轮发现并堵住的真隐患（不是走过场）

**配对 Δ 全相等时 bootstrap 区间宽度为 0，会被判成「显著」。**
第一版 `paired_summary` 在 [−0.005]×6 上给出零宽区间 ⇒ `high < 0` ⇒ 会误判 `continues_to_pay`。
已加 `degenerate_all_equal` 标记 + `degenerate_undecidable` 分类，并写单测
（`test_all_equal_delta_is_undecidable_not_significant`）。这是本轮唯一改变判读逻辑的修改，
来源是单测当场打出的 `improves_but_marginal != indistinguishable`。

## 4 协议要点（详见 `PROTOCOL.md`）

- 臂：**只 4 与 8**。4 是同次运行内的锚点，不是重复实验；16 留后续。
- 墙钟上限 **120 s**；单卡互斥；`use_cache=false`、bf16、eager（与 `20261114` 同口径）。
- 三道门，顺序不可换：**DEV 全跑 → DEV 健康门（参数化深度）→ DEV 锚点（depth 4 必须复现旧逐例 NLL）**，
  任一不过即 `stopped_reason` 且**不读 TEST**。
- 判据 `Δ = NLL(8) − NLL(4)`，`marginal = 0.05 nats`（约为已测 4−2 收益 −0.571 的 1/10）；
  五分类：continues / marginal / indistinguishable / reversed / degenerate。
- 事实题同形各判一次，翻转让精确 McNemar（α=0.05），**与 NLL 不一致时并列报告不合并**。

## 5 若放门，确切命令序列

```
# 1) 绑定（parent 执行，在任何 GPU 之前）
D:/vibe/pathlm/.tmp/ouro-venv310-cu128/Scripts/python.exe \
  D:/vibe/pathlm/tools/prereg_bind.py \
  D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8 \
  --contract README.md PROTOCOL.md run.py study.py test_study.py config.json .gitattributes

# 2) parent 提交这些文件，记下 commit sha

# 3) 发授权 JSON：allow_gpu=true、experiment="axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8"、
#    max_seconds<=120、source_commit=<上一步 sha>、contract_sha256=<绑定后的 7 个文件 sha>

# 4) 跑（单卡、取锁、拒绝覆盖）
D:/vibe/pathlm/.tmp/ouro-venv310-cu128/Scripts/python.exe run.py --authorization <json>
```

## 6 位置裁决：已定 B（已执行）

parent 2026-11-18 裁决 **取 B**：提升为标准实验目录，**它负责提交**，我负责移动与重跑 check_ready。
已执行：

- 整个目录由 `.scratch/2026-11-18-protocol-8-16/` 移到
  `experiments/20261118-wide-depth-4v8/`（`.scratch` 未跟踪，故为普通移动而非 `git mv`）。
- 位置变化对代码无影响：`run.py`/`check_ready.py` 都用 `HERE.parents[4]` 定位项目根，
  两种摆放深度相同；协议文本里也没有写死自身路径。
- 新位置重跑 `check_ready.py` → exit 0，`hard_failures=[]`；PROTOCOL/config/study/test_study/.gitattributes
  与移动前逐字节相同，`run.py` 因下述缺陷修复已变（绑定必须重做）。

**parent 审查后修的两处真缺陷（本轮已改并加回归测试）**：
1. 旧 `build_samples()` 在 DEV 门前就把 TEST 段读了 ⇒ 拆成 `build_dev_samples()` / `build_test_samples()`，
   后者唯一调用点在两道门之后。
2. `started` 在 `build_samples()` 之后才取 ⇒ 120 s 不覆盖加载与建样本。现计时起点在 `main()` 入口，
   `ensure_within()` 覆盖授权/加载/tokenizer/建样本/模型加载/每个前向，超时落 `stopped_reason`。

放门事项已全部完成：`prereg_bind.py --rebind` → bound_at `2026-11-18T16:43:20+08:00`；parent 精确提交 7+1 文件 → commit `869b54f1f84a431a025d895c1192c5d9a4502d5f`（绑定→提交 22 s，< 10 min 窗）；
授权 JSON `.scratch/2026-11-18-auth/wide-depth-4v8.json`（sha256 `ab5afba3…`）。随后我执行 `run.py --authorization`，结果见第 0 节。
`readings_existing_at_bind={}` ⇒ 本批读数是正规定序的首批。

## 7 边界（能说与不能说）

- **能说**：4/8/16 在本机作者代码上真的跑满对应块调用，无隐性截断；样本与旧实验逐字相同；
  4 锚点门能识别环境漂移；两臂预计 32 s，远低于 120 s。
- **现在能说**（第 0 节）：8 vs 4 的分面板读数如上；全部为**模型自测，不是真人验收**。
- **不能说**：整体「8 步更强」。纯文本面板与 unknown 拒答面板不支持这句话。
- **不能说**：这批事实题够可信作部署依据——test 仅 32 条 supported，McNemar p=0.125 未达显著。
- **不能说**：CPU 微型权重门证明了任何质量结论（随机权重，`quality_claim=false`）。
- **不能说**：同算力稠密对照、部署 tokens/s（都要另起格）。
- 未改 `experiments/20261114-ouro-fixed-depth/` 任何已落盘读数；未改项目外文件；未装包；未下载权重。
