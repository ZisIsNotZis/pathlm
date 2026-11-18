# 独立复核：2.1.3-repeating / 20261118-wide-depth-4v8

> 复核者：`/pathlm/review-2.1.3-wide-depth-4v8`（fresh 只读，不复用执行者上下文）。
> 复核时间 2026-11-18 16:50–16:53（本地）。**本次复核本身不是真人验收。**
> 权限遵守：未改被复核目录任何文件、未 `git add`/`commit`、未起 GPU、未发授权 JSON；本报告为唯一产出。
> **修订 2026-11-18 17:15：被复核切片已由 `cfbca0b1` 补齐 §12 三道对账与口径标注，据此把判词由 FAIL 改为 PASS。16:53 首版判词与全部证据作为历史快照保留不改，新版本的重审视证见文末 §C。**

## 总判词

**（17:15 修订）PASS：§12 对账与口径标注已由 `cfbca0b1` 补齐，我逐项独立复核通过；数据零伪造这一结论自始至终成立。**

> **判词变更记录**：16:53 首版判词为 **FAIL**（第 2、6 条不通过），针对的是当时 **8945 B** 的 REPORT。父路径于 17:13 提交 `cfbca0b1`（`REPORT.md` 10702 B，1 file / +20 −3，仅动 REPORT），补齐三处文档缺口。我按只读义务重审新版本：第 2、6 条改判 **PASS**，第 5 条的「36 vs 45」计数笔误亦已修正为 45。**以下原 FAIL 说明段落为历史快照，保留不改**，新证据与新复算见 §C。

> ⬇ **以下至本节末全部为 16:53 首版的 FAIL 判词原文（历史快照，已不生效）。现行判词是上面的 PASS；依据在 §C。**

按 §14「复核清单缺一即不合格」，第 2 条（§12 三道对账）与第 6 条（口径标注）不通过 ⇒ 本切片**不得记入状态灯**。
但必须把 fail 的性质讲清，供 parent 取舍：

- **被复核的核心数字我全部独立复算到了，与 REPORT 一致，无一处伪造**（见 §A）。锚点 0.0/0.0 属实。
- **定序合规、授权门是硬断言**（见 §B）。
- **结论表述本身是诚实的**：REPORT 明确写了「继续赚只成立于事实题 target NLL 一个面板，不能外推为整体变强」，没有把单面板写成整体。
- fail 的两条属于**文档义务**问题：§12 三道对账在契约与报告里根本没有写（0 处），且事实题 target NLL 那一行的 supported-only 口径未在表内标注，导致表头读起来像覆盖全部 24/48 题。

结论：**读数可用作方向性证据，但不能作为已复核交付**；补上 §12 对账段落与口径标注后重提即可。

---

## §14 七条逐条判定

### 1. 判据线是否被改过 —— PASS

四方哈希一致，全部经 git blob 原始字节（非文本管道）比对：

| 文件 | 磁盘 sha256 | `869b54f1:…` blob | `prereg_binding.json` | `ready-check.json` |
|---|---|---|---|---|
| README.md | b86a220a… | 同 | 同 | 同 |
| PROTOCOL.md | ee8745f1… | 同 | 同 | 同 |
| config.json | 86b2f7c7… | 同 | 同 | 同 |
| run.py | 56eb6c11… | 同 | 同 | 同 |
| study.py | a902269b… | 同 | 同 | 同 |
| test_study.py | e256518d… | 同 | 同 | 同 |
| .gitattributes | 705fd4d6… | 同 | 同 | 同 |

判据线（`marginal_nats_per_token=0.05`、`anchor_tolerance`、五分类规则、两种门的顺序）与 PROTOCOL/config 一致，未见事后放宽。`config.json` 里 `depths=[4,8]`、`anchor_depth=4` 与协议一致。

### 2. §12 三道对账是否做了、是否通过 —— **PASS（原判 FAIL（未做），已由 `cfbca0b1` 补齐，见 §C）**

在 `README.md` / `PROTOCOL.md` / `REPORT.md` 里检索「对账／上下界／Fréchet／部署中对应／同一位置」，**0 命中**。
REPORT 有「§7 边界（能说与不能说）」，写了不能外推整体、不能当部署依据，这有价值，**但它不是 §12 要求的三道对账**：

- **算术对账**：未对该指标给理论上下界。事实题 target NLL 的 Δ 报了点估计与 bootstrap CI，但没说明该量在五选一闭集下的取值范围与实测位置。
- **任务对账**：未显式声明「两臂测的是同一件事」。实际是同一 prompt、同一目标 token、同一位置集（我核过：72 条 prompt 逐字复用，DEV/TEST 提示交集 0），所以**事实成立**，但没有写下来供对账。
- **口径对账**：**这条真的漏了，且会误导**（见第 6 条）。

§12 明确写「对账不过 ⇒ 撤回该结论」。本次没有任何一段对账文字，因此支持假设的数字（事实题 target NLL 更好）在形式上未取得引用资格。

### 3. 对照臂可比性（§13 三要素）—— PASS（要素隐含成立，但未逐条写成三句话）

实测确认三要素在实现上成立：

- **输入分布**：两臂用**同一批**样本 —— 文本 DEV 8 / TEST 16 段，每段 2048 B、129 tok；事实 DEV 24（16+8）/ TEST 48（32+16）。`verify_sample_parity.py` 的结论我按预算基线复核为可信（文本 id 集合与新跑完全一致，见 §A 锚点 id 集合比对）。
- **同一任务定义**：都是「前 128 位置预测后 128 真实 token 的 NLL」与「五选一闭集 argmax」。
- **同一位置集**：同一 `input_ids`、同一 target 偏移，**不是「假上下文 + 真目标」**。两臂唯一差异是 `total_ut_steps`（4 vs 8），我在 measurements 里逐行验过 block_calls 4→96、8→192。
- **部署对应**：PROTOCOL §2 把它写成「推理期算力弹性」，语义上对得上（改的是冻结模型的推理循环数，不改权重）。

扣分点只在文档：这三件事**没有以三句话形式写进契约**，§13 是「必须写明」，此处理解为实质满足、形式欠缺。不单独判 fail，但与第 2 条同因。

### 4. 干预活性 —— PASS

逐行校验 `evidence/measurements.jsonl` 全部 192 条 arm 记录（48 text + 144 fact）：

- depth 4 → `actual_block_calls=96`（24 层 × 4），96 条全对；depth 8 → 192，96 条全对。
- `expected_block_calls` 与 `actual_block_calls` **无一例外相等**，脚本判定 `activation mismatches=0`。
- `use_cache` 192 条**全为 false**（与协议一致，排除缓存把深度差异抹平）。
- 干预活性量非零且与 measurements 一致。**这是本次最硬的一条，没问题。**

形式瑕疵（不影响判定，但记一笔）：§10 要求 `results.json` 落 `intervention:` 块，实际 `results.json` **没有该字段**（顶层键为 `started_at/experiment/code_hashes/source_commit/resolved_config/authorization_sha256/verified_assets/candidate_ids/model_run/trained/data_pretraining_contamination_unknown/text/facts/complete/health_gate/anchor_reproduction/summary/elapsed_seconds/finished_at`）。活性量改在 measurements 的 `actual_block_calls` 里体现，属「等价活性量」，实质满足。

### 5. 证据可回溯 —— **PASS（原「一处计数不符」已由 `cfbca0b1` 改为 45 项，见 §C）**

我独立从 `results.json` / `measurements.jsonl` 重算，未抄执行者的数（详见 §A）。REPORT 的读数与原始记录**逐项对得上**。

唯一不符：REPORT 第 45 行写「`test_study.py` **36 项全 PASS**」，实际是 **45 项**（README 也写 45 项）。同目录两文件自相矛盾，且我实跑为 `Ran 45 tests ... OK`、`EXIT=0`。方向是低估不是夸大，属笔误级。

### 6. 口径标注 —— **PASS（原判 FAIL，已由 `cfbca0b1` 补齐三口径表与 supported-only 标注，见 §C）**

两处：

**(a) 事实题 target NLL 的 supported-only 口径没标在表里（实质问题）。**
REPORT 表格那行写「事实题 target NLL `Δ`」−0.1462 / −0.3259，判定 `continues_to_pay`。这个数**只覆盖有答案题**（dev n=16、test n=32），PROTOCOL 第 101 行确实**预先**写了「事实题（有答案题的 `target_absolute_nll`）」，所以**不是事后挑选**。但 REPORT 表头没写「supported only」，读者会当成全部 24/48 题。

我算了全部题的口径，方向**相反**：

| 子集 | dev Δ(8−4) | test Δ(8−4) |
|---|---|---|
| supported（REPORT 报的） | **−0.146205** (n=16) | **−0.325879** (n=32) |
| unsupported（REPORT 未报） | **+0.906288** (n=8) | **+0.973769** (n=16) |
| 全部题 | **+0.204626** (n=24) | **+0.107337** (n=48) |

即：把缺失题也算进来，depth 8 的事实题 target NLL 是**明显变差**的，不是变好。这不是数据错误（supported-only 是预登记口径），但 §12 要求「不利于假设的数字同样必须报」。REPORT 报了 unknown **拒答准确率**的退化（1.0→0.75、1.0→0.8125），却没有报 unsupported 的 target NLL 退化量，属实质缺口。

**(b) 快照/渐近口径：** 文本侧 `tiny_sample` 标了（dev n=8 必带），`degenerate_all_equal=false` 也落了；墙钟明确写「不进判据」。这部分合规。

### 7. 回归：既有实验未被破坏 —— PASS（有证据限制，如实说明）

- `test_study.py` 我实跑：`Ran 45 tests in 0.048s / OK`（用 `PYTHONDONTWRITEBYTECODE=1` 与 `-p no:cacheprovider`，未写仓库字节码）。
- 目录内无 pytest 可用（三个解释器都没有 pytest 模块），改用文件自带 `unittest` 入口，退出码 0。

**限制必须说清**：`experiments/20261114-ouro-fixed-depth/` 下的 `analysis.md`、`evidence/`、`results.json` 在 git 里是**未跟踪文件**（`??`），`git log -- <该目录>` 为空 ⇒ **无法用 git 证明内容未被改动**。我拿到的旁证：

1. `results.json` / `evidence/measurements.jsonl` mtime 均为 **11-14 08:08**，在本轮执行窗口（16:43–16:46）之前，未被动过。
2. **最强旁证**：新实验的锚点门读的正是旧 `results.json` 的 `arms.4.nll_per_token`，我复算出的新旧逐例差 **max_abs=0.0 / mean_abs=0.0**（见 §A）。若旧结果被篡改过，不可能与本次真权重前向精确逐位相等。⇒ 旧读数内容**与真值一致**。
3. `analysis.md` mtime 是 **11-18 15:41**（今天下午），早于本轮执行。我读了内容：是 `20261114` 自己的判读文档，引用 `.scratch/2026-11-18-ouro-verify/REPORT.md`（101 项复算），属当天早些时候对老实验的复算补写，**不是本轮 wide-depth-4v8 执行者改的**，也没有掺入 4v8 的结论（我检索 `wide|4v8|20261118` 无命中）。

结论：**未发现破坏迹象，但「未被破坏」在 git 层面不可证**，只能靠 mtime + 锚点零差推断。

---

## §B 定序审查（本轮额外要求）

**结论：合规。**

| 事件 | 时间 | 证据 |
|---|---|---|
| `ready-check.json` 落盘 | 16:43:10 | 文件 mtime；`hard_failures=[]`、`gpu_started=false`、`lock_taken=false`、`weights_loaded=false` |
| `prereg_binding.json` 绑定 | 16:43:20 | `bound_at="2026-11-18T16:43:20+08:00"`；`readings_existing_at_bind={}` |
| 契约提交 `869b54f1` | 16:43:42 | `git log -1` = `2026-11-18 16:43:42 +0800`，8 files/1099 insertions |
| 读数产生 | 16:45:01→16:45:36 | `results.json::started_at=08:45:01.191Z`(=16:45:01)、`finished_at=08:45:36.345Z`、`elapsed=42.83s` |
| 读数提交 `3a5988ed` | 16:46:51 | `git log -1`；14 files/11081 insertions，含 REPORT/evidence/results |

- **绑定 → 契约提交 = 22 秒**，远小于 10 分钟窗。
- **读数确实产生于绑定之后**：绑定 16:43:20 < 运行开始 16:45:01。
- **`readings_existing_at_bind={}`** 为空，且 `run.py` 第 140/142 行硬断言拒绝覆盖已存在的 `results.json` / `measurements.jsonl`。⇒ 本批读数是定序后的首批。
- **契约提交里不含读数**（`869b54f1` 的 8 个文件全是契约：.gitattributes/PROTOCOL/README/config/prereg_binding/run/study/test_study），**读数只在第二个提交**。两个提交的文件集分离干净。

**授权门是硬断言，不是软检查。** `run.py::authorize()`（46–64 行）逐条 `assert`：

- `authorization["allow_gpu"] is True and authorization["experiment"] == rel`（实验路径必须精确匹配）
- `0 < authorization["max_seconds"] <= 120`
- `binding["bound_at"] != "unbound"`
- 每个 `authorization["contract_sha256"][name]` 必须等于**磁盘当前** sha（`assert sha(HERE/name)==expected`）
- `required <= set(authorization["contract_sha256"])` 且 `required <= set(binding["contract_files"])`（不能少签）
- `binding["contract_files"][name]` 必须等于磁盘 sha
- **`source_commit` 里的 git blob sha256 必须等于磁盘 sha**（第 60–63 行）—— 这条把提交与磁盘绑死，事后改文件会被抓

REPORT 提到的负向测试（拒绝 `allow_gpu=false`、拒绝 `max_seconds=600`）与代码一致。授权 JSON 本身在 `.scratch/2026-11-18-auth/wide-depth-4v8.json`（目录外，我按权限未去读），其 sha256 `ab5afba3…` 与 `results.json::authorization_sha256=ab5afba3ef5d…` 一致。

另核：`run.py` 第 133–136 行还断言 `config["use_cache"] is False`、`health_gate_depth in depths`、`trained_total_ut_steps == 4`、`sorted(depths)==[4,8]`。协议纪律（先 DEV 两门再读 TEST）在代码里体现为 `build_test_samples()` 只在 `if not stopped_reason` 之后调用。

---

## §A 独立复算数字（我自己算的，未抄执行者）

数据源：`results.json`（sha256 `db8ba1b7…`，与 REPORT 一致）、`evidence/measurements.jsonl`（195 行）、旧实验 `20261114-ouro-fixed-depth/results.json`。

### A1 锚点（depth-4 逐例 NLL vs 旧实验）

```
ANCHOR dev : n_new=8  n_old=8  common=8  max_abs=0  mean_abs=0  (id 集合完全相同)
ANCHOR test: n_new=16 n_old=16 common=16 max_abs=0  mean_abs=0  (id 集合完全相同)
```

**执行者报的 0.0 / 0.0 属实**，容差 (0.001 / 0.0001) 远未触边。这是本次最关键的独立验证，通过。

### A2 纯文本 NLL

```
dev : n=8  mean Δ(8−4)=+0.051448  worse=8/8   better=0
test: n=16 mean Δ(8−4)=+0.089138  worse=13/16 better=3
```

与 REPORT 的 +0.0514 / +0.0891 一致；`summary` 里 CI95 dev [0.03354257, 0.07225972]、test [0.05043198, 0.13403438] 两区间均不含 0 ⇒ `reversed` 判定成立。dev `tiny_sample=true`、`degenerate_all_equal=false` 标记正确。

### A3 事实题

```
ACC dev supported  d4: 15/16=0.9375  d8: 16/16=1.0000
ACC test supported d4: 28/32=0.8750  d8: 32/32=1.0000
REFUSE dev unsupported  d4: 8/8=1.0000  d8: 6/8=0.7500
REFUSE test unsupported d4: 16/16=1.0000 d8: 13/16=0.8125
MCNEMAR dev supported: rescued(b)=1 broken(c)=0 exact_p=1.0000
MCNEMAR test supported: rescued(b)=4 broken(c)=0 exact_p=0.1250
```

全部与 REPORT 一致。**McNemar 精确双尾 p 我独立复算为 1.0 / 0.1250**，与 `summary` 的 `mcnemar_exact_p` 相同。

**准确率表述核查（工单点名的那条）**：REPORT 写「提高但**不显著**：精确 McNemar p=1.0(dev) / 0.125(test)，均 >0.05」，**如实标为不显著，没有叙述成提升**。这一条通过。

### A4 健康门

`health_gate` 记录：depth=4、split=dev、correct=15/16、acc=0.9375、Wilson95 [0.71671, 0.98888]、`majority_null=0.25`、`passed=true`。Wilson 下界 0.7167 > 0.25，门通过。与 REPORT 一致。

### A5 「不能整体变强」的表述核查

**通过**。REPORT 第 0 节原话：「**『继续赚』只成立于事实题 target NLL 这一个面板，不能外推为整体变强**」；§7「不能说：整体 8 步更强 —— 纯文本面板与 unknown 拒答面板不支持这句话」。没有把单面板写成整体。

唯一的口径问题是 A3 之外的 unsupported target NLL 未报（见第 6 条）。

---

## 汇总表

> **此表为 16:53 首版快照（针对 8945 B 的 REPORT），保留不改。** 17:15 修订后的现行判定见下表「现行」列与 §C。

| # | 条目 | 判定 | 依据 |
|---|---|---|---|
| 1 | 判据线未被改 | **PASS** | 三处 sha + git blob 四方一致（§1） |
| 2 | §12 三道对账 | ~~FAIL~~ → **PASS** | 首版：三份文档 0 命中；`cfbca0b1` 补 REPORT L43–46 三段，我逐条实证（§C1） |
| 3 | §13 对照臂可比性 | PASS（形式欠缺） | 同一 prompt/同一位置/同一任务，实质成立；未写成三句话 |
| 4 | 干预活性 | **PASS** | 192/192 条 block_calls 精确，use_cache 全 false |
| 5 | 证据可回溯 | **PASS** | 全部主数字复算一致；计数已由 `cfbca0b1` 改为 45 项（§C3） |
| 6 | 口径标注 | ~~FAIL~~ → **PASS** | 首版：supported-only 未标注；`cfbca0b1` 补 L32–41 三口径表，我逐位复算一致（§C2） |
| 7 | 回归未被破坏 | PASS（git 不可证） | 45 tests OK；靠 mtime + 锚点零差推断 |
| — | 定序审查 | **PASS** | bind→commit 22s，读数在后，硬断言链完整（§B） |

**现行七条判定（17:15 修订）：1 PASS / 2 PASS / 3 PASS / 4 PASS / 5 PASS / 6 PASS / 7 PASS ⇒ 总判词 PASS。**

## 附加发现（收尾核查时发现，非本次复核造成）

> **状态：已修复（17:07 实测）**。本节记录的是 16:53 交付当时的现场，保留不改。该隐患其后真的发生（被 `d3d4e31f` 带进提交），并已由 `c6fa23d2` 精确修好——**index / HEAD / 磁盘现全为 blob `81f85c9c…`（749 B）、7 对 0 错，该切片 `git status` clean**。因此下文「至今只是工作区文件」「尚未修补」等表述均为历史快照，**不是未决隐患**；完整时间线见本节末「订正（17:07）」。

**`ready-check.json` 在 git index 里曾躺着一份过期旧版（16:53 时点：它从未进入任何提交）。**

- `git status` 对该文件报 `AM`：已暂存(`A`) + 工作区又改过(`M`)。
- index 里的副本（blob `2a9eaf38…`，803 B）是**重绑前**的版本：`README.md` sha 为 `d19ffe74…`、`PROTOCOL.md` 为 `ff235766…`（都不同于现行 `b86a220a…`/`ee8745f1…`），`warnings=["need tools/prereg_bind.py before any GPU run"]`。
- 磁盘副本（749 B，mtime **16:43:10**，早于我的复核窗口）是重绑后的正确版本：7 个契约 sha 与 `prereg_binding.json` 完全一致，`warnings=[]`，`gpu_started/lock_taken/weights_loaded` 全 false。
- 该文件**既不在 `869b54f1` 也不在 `3a5988ed`**（两个提交的文件清单里都没有它）。即：证明「进卡前就绪」的那份 `ready-check.json` 至今只是工作区文件。

**影响与判断**：不影响读数与定序（我核的 sha 链以磁盘 + 两提交为准，全部自洽）。但它是个真实的仓库卫生隐患——**若有人按目录 `git add` 就会把重绑前的旧就绪报告提交进去**，那份旧报告里 README/PROTOCOL 的 sha 与现行契约不符，会让后来的复核者误判「判据线被改过」。**（该场景已发生并已修复：`d3d4e31f` 带入了旧版，`c6fa23d2` 覆盖修正。见本节末「订正」。）**

处理建议（parent 决定，我不动手）：提交读数时把**磁盘版** `ready-check.json` 精确单文件加入，并在同一次提交前先 `git add` 该精确路径覆盖 index 里的旧版；或干脆把它与 `check_ready.py` 一起补进一个说明性提交。

---

## 给 parent 的一句话（16:53 首版快照）

> **17:15 更新：下述要求已由 `cfbca0b1` 全部落实并经我逐项复核，本段结论作废，现行总判词为 PASS。** 保留原文仅作历史快照。

### 原 16:53 内容

数据是真的、定序是对的、活性是活的、锚点逐位复现；**但 §12 对账段落与「事实题 Δ 仅 coverage 有答案题」这行口径标注必须补**——补上之前这一片不进状态灯。补的时候请顺手把 unsupported 的 target NLL（dev +0.906 / test +0.974）一并如实写出，否则读者会以为深度 8 在事实题上全面更好。

---

## 复验（2026-11-18 16:55，交付后补记）

- `git log --oneline -3 -- :/axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8` 仍为 `3a5988ed`（读数）/ `869b54f1`（契约）⇒ 被复核对象未变动，本报告结论的时效性成立。
- `git status --porcelain` 对该切片只报一行：`AM …/ready-check.json` ⇒ **当时尚未修补**（后续进展见本节末「订正」）。实测：`git ls-files -s` = `100644 2a9eaf38… 0`（旧版，821 B 文本、`warnings=["need tools/prereg_bind.py before any GPU run"]`）；磁盘版 = `81f85c9c…`、749 B、sha256 `BE6AE1C2…710`、mtime 16:43:10（与 `prereg_binding.json` 一致的正确版）。
- 结论不变：**FAIL**（第 2、6 条），补 §12 对账 + 口径标注后可重提；提交时请精确 `git add` 磁盘版 `ready-check.json` 覆盖 index 旧 blob。**（此项已由 `c6fa23d2` 执行完毕，17:07 复核 index/HEAD/磁盘三者一致。）**
- 本报告仍标注：**不是真人验收**。

### 补查：`check_ready.py` 会重写 `ready-check.json`（影响修复方案选择）

读 `check_ready.py`（5927 B，mtime 16:38:08）确认：结尾是
`(HERE / "ready-check.json").write_bytes(...)`，`HERE = Path(__file__).resolve().parent`——即 **整份覆盖写入实验目录下的该文件，不是追加**。它另会跑 `subprocess.run(...)` 做回归（同一波 CPU 检查），并打印 GPU 锁状态但**不取锁**。

因此两条修法后果不同，请 parent 选：

1. **直接精确 add 磁盘版**（`git add axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8/ready-check.json`）：文件 bytes 与 mtime 都不变，`16:43:10` 早于运行 `16:45:01` 的时序证据保宁。我这边的建议是这个。
2. **重跑 `check_ready.py` 让工具自己重写**：内容应该一样（同一组 sha），但**mtime 会被改成现在**（≈16:55），读起来就变成「就绪检查晚于运行」，反而把这一片唯一的就绪时序证据弄脏了。不建议，除非同时保留旧 mtime 并写明理由。

两种情况都不改变本报告的判词（docs 缺口）。

### 订正（2026-11-18 17:07，本报告关于 ready-check.json 的结论已被时间线推翻，保留原文不改）

这是我预言的隐患**真的发生了**，且已被修好。我重新实测了四个版本：

| 提交 | ready-check.json 字节 | warnings | 契约 sha 对账（对照 `869b54f1` 的 7 个 blob） |
|---|---|---|---|
| `869b54f1` / `3a5988ed` | **该路径不存在**（两提交都未收录） | — | — |
| `d3d4e31f`（6.3.3 读数提交） | 803 B | `["need tools/prereg_bind.py before any GPU run"]` | **3 对 / 4 错** |
| `c6fa23d2` | 749 B | `[]` | **7 对 / 0 错** |
| `HEAD` | 749 B | `[]` | **7 对 / 0 错** |

磁盘版 749 B、blob `81f85c9c…`，与 HEAD 一致；该切片 `git status --porcelain` 现为 **clean**。

事实链：`d3d4e31f`（父路径给 6.3.3 做读数提交时未限路径）把 index 里残留的**重绑前旧版**一并带进了提交——这正是我 16:53 预警的场景，只是发生在另一个切片的提交里。随后 `c6fa23d2` 用精确 `git add` 磁盘版覆盖修正，且未重跑 `check_ready.py`，磁盘 mtime 仍 16:43:10，**就绪早于运行 16:45:01 的时序证据完好**。

对判词的影响：**无**。七条判定仍为原先的第 2、6 条 FAIL（§12 对账、口径标注），历史提交里的旧版就绪报告属于已修复的仓库卫生事件，不构成新的数据或判据线问题。

— 本报告及两次复验/订正均标注：**不是真人验收**。

---

## §C 重审（2026-11-18 17:15，针对 `cfbca0b1` 新版本；这是现行判词的依据）

前置事实（我亲手实测）：

- `cfbca0b1` 只动 **1 个文件**：`REPORT.md`，`1 file changed, 20 insertions(+), 3 deletions(-)`。
- `REPORT.md` 现 **10702 B / 133 LF / CRLF 0 / U+FFFD 0 / sha256 `fdbcacb18d4a067602718dae9895568e01c9e896a68cb7f700f870e02055f7b5`**；`disk_blob == HEAD blob == 9cbbe59b2914`；该切片 `git status --porcelain` 为空。
- **7 个绑定契约文件 sha 全部未变**，`869b54f1` 与磁盘逐文件 blob 比对全 MATCH（README f8c4d57b / PROTOCOL 313f54dd / run.py 54fd16a9 / study.py cf8903e6 / test_study.py 9dde99db / config 00a6dc29 / .gitattributes fa1385d9，均为 git blob 形式）；`results.json`（125833 B, sha16 `db8ba1b7b35dd4d7`, mtime 16:45:36）、`ready-check.json`（749 B, mtime 16:43:10）**均未被碰**。⇒ 判据线与原始读数未因本次修订重启或覆盖。

### C1 第 2 条（§12 三道对账）—— 改判 PASS

REPORT 新增 L43–46「对账（SCHEMA §12）」三段。我不接受「写了就算」，逐条对 `results.json` 实证：

| §12 子项 | REPORT 写法 | 我的实证 | 结论 |
|---|---|---|---|
| 算术 | target NLL = `−log p(target)`，下界 0、无有限上界；闭集准确率由五候选 argmax 计算，范围 [0,1] | 逐条重算：144 条 fact arm 的 `candidate_logits` 长度均 = 5；用 `candidate_labels` 做 argmax **144/144 重现 `prediction`**；`depths=[4,8]` | **成立** |
| 任务 | 两臂同权重、同输入 token、同预测位置、同目标；无答案题只报拒答，不混入 target NLL | 两臂 `input_tokens` 逐条相等（facts 0 mismatch / text 0 mismatch）；两臂唯一差异是 block_calls 96 vs 192 | **成立** |
| 口径 | 冻结推理、逐样本配对、同 bf16 / eager / 无缓存；各样本 96 与 192 块 | `use_cache` **全部为 false**（0 例外）；`dtype=bfloat16`、`attention=eager`、`trained=false`；distinct (arm, actual, expected) = (4,96,96)/(8,192,192) 无例外 | **成立** |

三道对账不仅写下来了，而且每一条我都能在用原始记录重现。**这一条不再是缺口。**

### C2 第 6 条（口径标注）—— 改判 PASS

REPORT 新增 L32–41 三口径表，把「全部题 / supported 子集 / missing 子集」并列。我不抄它的数，从 `results.json` 逐条重算（`Δ = target_nll@8 − target_nll@4`）：

| 子集 | dev 我的复算 | REPORT 写 | test 我的复算 | REPORT 写 | 一致 |
|---|---|---|---|---|---|
| supported (n=16/32) | **−0.1462054905** | −0.1462 | **−0.3258790839** | −0.3259 | ✔ |
| missing/unsupported (n=8/16) | **+0.9062876850** | +0.9063 | **+0.9737694114** | +0.9738 | ✔ |
| 全部题 (n=24/48) | **+0.2046255680** | +0.2046 | **+0.1073370812** | +0.1073 | ✔ |

- 「变差题数」也逐一对上：全部题 dev **15/24**、test **20/48** 变差；supported dev 9 好 / 7 差、test 28 好 / 4 差；missing dev 8/8 全变差、test 16/16 全变差。
- **加权恒等式实测残差为 0**：dev `24×0.204626 = 4.911013633013`，`16×(−0.146205)+8×0.906288 = 4.911013633013`；test 同理 `5.152179896832` 两边相等。REPORT 写「两分裂残差 0」属实。
- 关键点：**不利于假设的方向确实被写出来了** —— 全部题与 missing 子集的 Δ 为正（变差），且 supported-only 在表头被明确标成「即本报告唯一正收益面板」。这正是我首版判 FAIL 要求的实质内容。

### C3 第 5 条计数（36 → 45）—— 已修正

REPORT L62 现为「**45 项全 PASS**（2026-11-18 重跑：`Ran 45 tests ... OK`，exit 0）」。与 README、我 16:55 亲跑的 `Ran 45 tests` 一致。**笔误已除。**

### C4 其余五条维持原判

第 1 条（判据线）、第 3 条（对照臂可比）、第 4 条（干预活性 192/192）、第 7 条（回归 45 tests OK）、§B 定序审查 —— 均维持 **PASS**，且本次修订未改动任何契约或读数（见 C 前置事实），原证据继续有效。

### C5 我顺带发现但**不构成判 FAIL** 的两点（一并交给 parent 权衡）

1. ~~`README.md` 写「36 项」，而 `cfbca0b1` 只把 `REPORT.md` 改成 45 项。两文件现在**仍不同步**（README 未纳入本次修订）。这不属于 §14 七条，但下次有人重提时仍会对不上口径。建议 parent 一并改成 45。~~

> **2026-11-18 17:24 订正：此条为误报，原文保留作历史快照。** 实测 `README.md` 在 `869b54f1` / `3a5988ed` / `c6fa23d2` / `cfbca0b1` / `HEAD` 五个 rev 上均为 4009 B、blob `f8c4d57b`，第 39 行本来写的就是「**45 项**纯 CPU 单测」，「36」零命中；磁盘 sha256 `b86a220a73552547…` 与 `prereg_binding.json` 的 `contract_files["README.md"]` 完全一致 ⇒ README 从未写过 36，对它动手反而破坏预登记契约。真正的 36→45 变化发生在 `REPORT.md`（`3a5988ed`/`c6fa23d2` 的 L45 vs `cfbca0b1` 的 L62），我把旧 REPORT 的计数错安到了 README 头上。证据与影响评估见 §D。
2. REPORT 声称三口径「父路径从 `results.json` 逐条重算」；我独立重算结果与之一致，所以这句话在数据上属真，但**它是执行者对自己工作的描述**，不应被当作第三方证实——真正的第三方证实只能是本报告 §C2 这张表。

### C6 现行总判词

**PASS。** 七条全通过，数据经我独立重算无一伪造，定序与活性成立，§12 三道对账与三口径标注均已落地且被实证。本切片可作为已复核交付记入状态灯。

— §C 重审同样标注：**不是真人验收**。

---

## §D 勘误（2026-11-18 17:24）：§C5 第 1 条撤回，总判词不变

**订正对象**：§C5 第 1 条「`README.md` 仍写 36 项，建议改 45」——经复核为**误报**，该建议已撤回。

**我自己核到的证据**（只读，`git show <rev>:<path>` 取对象后本地计数，未采信任何自述）：

| rev | `README.md` 字节 | blob | 「36」命中 | 「45」命中 | 第 39 行内容 |
| --- | --- | --- | --- | --- | --- |
| `869b54f1` | 4009 | `f8c4d57b` | 0 | 1 | `统计与判读实现 / 45 项纯 CPU 单测` |
| `3a5988ed` | 4009 | `f8c4d57b` | 0 | 1 | 同上 |
| `c6fa23d2` | 4009 | `f8c4d57b` | 0 | 1 | 同上 |
| `cfbca0b1` | 4009 | `f8c4d57b` | 0 | 1 | 同上 |
| `HEAD`       | 4009 | `f8c4d57b` | 0 | 1 | 同上 |

磁盘 `README.md` sha256 前 16 位 `b86a220a73552547` == `prereg_binding.json` 的 `contract_files["README.md"]`；切片 `git status --porcelain` 为空 ⇒ 契约未漂移，README 自 `869b54f1` 绑定以来从未改动。

**36 → 45 的真实位置在 `REPORT.md`**：`3a5988ed` / `c6fa23d2` 的 L45 为「**36 项全 PASS**」，`cfbca0b1` 的 L62 改为「**45 项全 PASS**（`Ran 45 tests ... OK`，exit 0）」。所以我原先把 REPORT 的旧计数错安到了 README 上：**建议 parent 改 README 是错的，改了才会破坏契约**。

**对 §14 七条与总判词的影响：无。** C5 两点本就不构成 FAIL；C5-1 撤回后 C5 仅剩第 2 点（REPORT 里「父路径逐条重算」属执行者自述、第三方证实只能是 §C2 表，措辞问题不影响数据）。§1–§7、§A、§B、§C1–§C4、§C6 的判定与证据全部不变，**现行总判词仍为 PASS**。

— 本条勘误同样标注：**不是真人验收**。

---

## §E 附记（2026-11-18 19:00 本地 = 11:00Z）：两处引用勘误与一次外部漂移，不改七条判词

本节只记事实与影响评估；**§1–§7、§A–§D 的判定与证据全部不变，现行总判词仍为 PASS**。我未改被核目录任何字节；`REVIEW.md` 不在 `prereg_binding.json` 的 `contract_files` 里，本节也不触发重绑。

### E1 被核切片内两处悬空引用：叙述正确、指针不可解析

`tools/check_docs.py --check` 在本仓共报 **4 处违规**（扫描 556 文档 / 10732 处引用 / 45 处已声明缺失），其中两处落在本切片：

| 位置 | 被指向 | 实测 |
| --- | --- | --- |
| `PROTOCOL.md:130` | `20261114/run.py` | `experiments/` 下无 `20261114/` 目录，真目录是 `20261114-ouro-fixed-depth/`，其 `run.py` 277 行存在；叙述（旧健康门把深度写成字面量 4）成立，只是路径少了后缀 |
| `PROTOCOL.md:139` | `modeling_ouro.py:320` | 全仓无 git-tracked `modeling_ouro.py`（`git ls-files` 空）；真实文件在 `.tmp/ouro-1.4b/574fa66c…/modeling_ouro.py`（844 行，`.gitignore` 忽略），其 **L320 正是** `current_ut * self.config.num_hidden_layers + self.layer_idx` ⇒ 行号精确 |

两处都是**叙述正确、指针不可解析**，不是事实错误，也不构成 §14 第 5 条（证据可回溯）FAIL：被核结论所依的读数、源代码快照与 `results.json` 均可在盘上逐字比对。根因在 `check_docs.py` 的 `SKIP_PREFIXES`（L104-107）含 `.tmp/`：指向 `.tmp/` 的目标被整体跳过不判，而 L139 写的是不带前缀的裸文件名，于是被当作可解析路径去查。

另一事实：`prereg_binding.json` 的 `contract_files` **含 `PROTOCOL.md`**（`ee8745f1…`）⇒ 改这两行就会破绑，等于事后追认。父路径 `REVIEW-CLOSURE-20261118.md` §5 已裁「4 个 HEAD 内契约文件引用勘误 → 不授权改动、保持不动」，覆盖这两行，我同意且未动。

### E2 被核文件 `REPORT.md` 的外部漂移（2026-11-18 10:48:51Z，非我所为）

第十一次巡检（10:46:50Z）时本切片 `git status --porcelain` 为空；本轮实测变为 ` M .../4v8/REPORT.md`，盘上 mtime 即 10:48:51Z。

| 版本 | 字节 | sha256 | 行数 |
| --- | --- | --- | --- |
| HEAD `cfbca0b1` | 10702 | `fdbcacb1…` | 133 |
| 磁盘（现） | 10778 | `20108a16…` | 133 |

差异 142 B，**仅 L58 一处**：把「作者源码：`modeling_ouro.py:512,543,546,592,608`（sha `c5c68fbb…`，843 行）」改为指向 `.scratch/2026-11-14-project-completion/program/ouro-modeling-upstream.py` 的相对链接（同列加「第 512、543、546、592、608 行」）。

新目标实测存在：33350 B / sha256 `c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413` / **843 行**，与原引用所述 sha 与行数**一致**；L512/543/546/592/608 内容逐条对得上（`total_ut_steps` getattr、`max_cache_size = total_layers*total_ut_steps`、`for current_ut in range(self.total_ut_steps)`、`gate_list.append(self.early_exit_gate(...))`）。

18 个文件重核：**SAME 17 / DIFF 1（REPORT.md）/ MISS 0**；HEAD 仍 `cfbca0b16c01e602439742a6e4728e29aeb45f47`，未前移。

**影响评估**：这是同一类「引用可达性」修法（把指向 `.tmp/` 未跟踪文件的引用换成 `.scratch` 内已落盘快照）；`REPORT.md` **不在** `contract_files` ⇒ 不触发重绑；新链接目标真实存在、行号对得上、sha 一致，属**改善**而非证据变弱，判定**不变（PASS）**。

说明：改动者身份我无法自证（推测为父路径或本切片自身），已向父路径请求确认归属；归属确认前不引用它作我的核实结果。若 HEAD 前移或其余 17 文件 blob 变化，我会重判。

— 本附记同样标注：**不是真人验收。**
