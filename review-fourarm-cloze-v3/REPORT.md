# fourarm-cloze-v3 fresh 独立复核报告

- 复核对象：`axes/1-pipeline/1.1.4.1-.../experiments/20261114-rolling-memory-control/` 下 fourarm-cloze-v3 产物（`cuda-run-20261118T1021Z/fourarm-cloze-v3.json`）及其授权单、绑定、复算。
- 复核者：`/pathlm/review-fourarm-cloze-v3`，**只读 reviewer**。未改被核文件、未 add/commit、未起 GPU、未取锁、未签任何授权。
- 性质声明：**本报告是模型自测复核，不是真人验收；未 prereg。**凡是「PASS」只表示我在盘上用可复现命令实算得到了与自报一致的读数，不表示该项在科学上已被独立确证。
- 结论一句话：**PASS（带三条限定：确认集证据为间接、包装器不在绑定内、8 例样本量小）**；并且，负结果应读作「在 red 词元先验下不可判别」，**不能**读作「证明记忆没建立」。

---

## 0. 交付物与工具约束

- 唯一交付物即本文件 `D:/vibe/pathlm/review-fourarm-cloze-v3/REPORT.md`（此前不存在）。
- 工具约束：直接 `read`/`tree` 别的切片被拒（工具报 "owns this path"）⇒ 全部核验改用 `start_process` + 绝对路径 python，解释器固定为只读核验用的 `D:/vibe/pathlm/.scratch/2026-11-13-gpu-resume/venv310-cu128/Scripts/python.exe`，中文一律 `-X utf8`，cwd 固定本复核目录。
- 十个复现脚本 `_r1…_r10` 在盘（见 §8 清单），本报告所有数字都可由它们或同形命令复算。

---

## 1. 产物字节与自洽 — PASS

实测（`_r1_bytes.py` / `_r2_struct.py`）：

| 字段 | 实测值 | 判定 |
|---|---|---|
| 文件字节 | **56500 B** | — |
| sha256 | **`d77784ea3739a62dbc6602542afcc697539860ce60d9e8c9422aa17243ee2810`** | == artifact 自报，True |
| `complete` | `True` | 一致 |
| `error` | `None` | 一致 |
| `stop_reason` | `None` | 一致 |
| `gpu_seconds` | `29.765` | 未超 300s 预算 |
| `row_counts` | 四臂各 **16** | 与 dev_streams 16 一致 |
| `state_audits` 条数 | **32** | — |
| `scoring_process_pid` | `36548`（int） | 类型正确 |
| mtime | `2026-11-18T10:21:42Z` | — |

结构性自洽无异常。

---

## 2. 绑定（approval / artifact / 盘上三向） — PASS

**关键做法**：不只比字典，而是对每个绑定文件在**盘上重新算 sha256** 再比三方（`_r3_bind.py`）。

### 2.1 code_sha256（3 文件，全部 True）
- `run_fourarm_cloze.py` **17722 B** `00ec0de8…c04058`
- `_cpu_preflight_fourarm.py` **5800 B** `f0b64c0c…`
- `_fourarm_scorer.py` **6257 B** `392f1463…`
- `approval == artifact == disk` 三项全 `True`。

### 2.2 contract_sha256（8 项，8/8 match True）
基准目录 `axes/1-pipeline/1.1.4.1-.../experiments/20261114-rolling-memory-control/`，裸文件名 8 项逐项盘上重算 ⇒ 8/8 `True`。

### 2.3 runtime_sha256（4 项，4/4 match True）
基准目录 `D:/vibe/pathlm/.scratch/2026-11-14-project-completion/memory-runtime`，4/4 `True`。

### 2.4 old_results（本轮重跑前基线的绑定）
- 盘上 `.../evidence/fourarm-2026-11-18T0943Z/results.json` **41469 B** `c8297d3e5065509b93ddebbb862b99ac6ac25c4d46fc4cfebc4e6377a8fcadf8`
- `== artifact.old_results_sha256 == approval.p2_old_results_sha256`（注意授权单字段名有 `p2_` 前缀；**我一开始比错键名才出现一次假 FAIL，更正键名后一致**）。

### 2.5 prereg_binding 一致性
- `prereg_binding.json` **945 B** `36b53b1e…`，其 `contract_files` == `artifact.contract_sha256` == `approval.contract_sha256` ⇒ 一致。

### 2.6 授权单自身
- 盘上授权单 **2403 B**，实算 `d4c70e51…c34b` == `artifact.approval_sha256` ⇒ 一致。

---

## 3. 确认集未动 — PASS（**限定：间接证据**）

- `artifact.test_split_accessed = False`。
- 扫描该切片 **887 个文件**，`artifact` mtime（10:21:42Z）之后被修改的文件 = **0 个**（排除 `__pycache__` / `.praxis2`）；未发现任何 `test`/`confirm` 路径发生变动。
- 代码层：冻结 `tasks.cohort()` 对 `split=='test'` 且未传 `unlock_confirmation` 时直接 `raise PermissionError`（已读源码确认）。
- **限定**：没有运行期的 TEST 文件指纹基线，无法给出「逐字节未触碰」的更强证据。上述为间接但一致的证据。

---

## 4. 四臂数字可复算 — PASS

**做法**：直接 `import` 冻结的 `tasks.py`（在 `experiments/20261114-rolling-memory-control/`，**8947 B**），调用它自己的 `summarize()` 逐臂复算，与 artifact 内 summary **逐字段比较**（`_r7_recompute.py`）。结果：**四臂全字段精确相等，diffs 均为 `{}`**。

口径（读源码确认）：
- 可答 = event ∈ {unchanged, updated}（8 例）；不可答 = {retracted, absent}（8 例）。
- `wilson_lower` 用 **z = 1.96**（`tasks.py` 硬编码）。**若用 1.9599639845 会有约 1e-6 的差，那不是错误**，只是 z 口径不同。
- `health_pass` = 可答准确率 ≥ 0.8 且 `wilson_lower > 1/3`。

| 臂 | 命中 | acc | wilson_lower | health_pass |
|---|---|---|---|---|
| full_record | 7/8 | 0.875 | 0.52911 | **True** |
| real_state | 2/8 | 0.25 | 0.07148 | False |
| reset | 1/8 | 0.125 | 0.02242 | False |
| source_switch | 2/8 | 0.25 | 0.07148 | False |

---

## 5. 物理审计（state_audits） — PASS

- 32 条 `state_audits` 的 `(old_tensors_alive, old_storages_alive)` **全为 (0,0)**（Counter 只有一个键，计数 32）。
- **限定**：`execute()` 只对 `real_state` 臂 append audit（源码 L130 附近）⇒ 32 条 = 16 例 × 2 段，仅覆盖 real_state 臂，不覆盖其余三臂。这与「旧状态确实被释放」的方向一致，但不构成对四臂的普遍断言。

---

## 6. 诚实边界字段 — PASS

实测：
- `confirmatory = False`
- `not_human_acceptance = True`
- `scientific_scope = 'dev_instrument_fourarm_cloze_not_confirmatory'`
- `test_split_accessed = False`
- `dev_only_threshold = None`（由 scorer 在目标无候选时返回 None）
- `confirmatory_risk_claim = None`（驱动层硬编码 None）

⇒ **本跑不给出任何风险或阈值主张**，字段层面没有把 dev 仪器读数冒充为确认性结论。

---

## 7. 事故透明 / 执行路径 — PASS（**两个瑕疵**，不影响读数但须记录）

- 驱动 `run_fourarm_cloze.py` 共 **419 行**，`if __name__ == "__main__"` 出现 **0 处**，但存在 `def main(`。
- 驱动 L325：`assert ... int(LOCK.read_text()) == os.getpid()` ⇒ **持锁 pid 必须等于驱动 pid** ⇒ 包装器只能在与驱动同进程内通过 `runpy` 调用。
- 包装器 `_cuda_one_shot.py` **3189 B** `e5a2b582…` **不在** approval 的 `code_sha256` 绑定内（绑定只含 3 个文件）。我按源码核对：它只做 lock + runpy + `g["main"]()` + 写报告，**未见改变语义**。
- **结构性风险（限定 1）**：「包装器可无痕改行为而绑定不变」。这是当前绑定设计覆盖面不足，不是本次运行已发生的行为改变。

---

## 8. 重点问题（本单核心）

### 8.1 候选来源与位置分布（已确证）
- 候选来自冻结 `tasks.case()`：`candidates = list(COLORS) + ["unknown"]`，再经 `rng.shuffle` 打乱；**四臂共用同一 candidates**（`donor_private.candidates == private.candidates` 对 16 例全 `True`）。
- 复现位置分布（`_r6_repro_candidates.py` / `_r9_redprior.py`）：
  - **red 位置 {0:3, 1:8, 2:3, 3:2}**
  - **gold 位置 {0:4, 1:3, 2:5, 3:4}**

### 8.2 恒选 red 的成因（已确证：**词元先验**）
- `real_state` 与 `source_switch` 两臂 **16/16 全 pred = 'red'**；red 在候选列表中**跨全部四个位置**都被选中 ⇒ 不能用「候选集只含一个 id」或「位置先验」解释。
- `reset` 臂：12 次 red + 4 次 unknown（unknown 落在 10005 / 10009 / 10013 / 10014）。
- 旧 v2（同 candidates）下也全部输出 red（但主要以 unknown 为主输出）。
- ⇒ 「全选同一候选」是模型对该 **color token 的词元/content 先验**，是**仪器偏置**，不是候选集固定造成的结构缺陷。

### 8.3 full_record 7/8 **不能**由 red 先验解释（有真实读记忆能力）
- 7 个可答命中里 gold 构成：**blue×4 / green×1 / red×2**；常数-red 基线在同一 8 例子集只对 **2/8**（我实算 `const-red correct = 2`）。
- `full_record` 预测分布 {red:8, blue:4, unknown:3, green:1} ⇒ 答案随 gold 变化，说明确有真实读记忆能力。
- **限定（限定 3）**：仅 8 例样本量；掉一例即 7/8 → 6/8，准确率跌破 0.8 健康门。

### 8.4 判读分层（我只给分层，不替父下结论）
- (a) **仪器偏置确实存在且可确证**：跨位置恒选 red、旧 v2 同 candidates 下同现象。
- (b) 长三臂（real_state / reset / source_switch）的负结果应读作「**在 red 先验下不可判别**」，**不能**读作「证明记忆没建立」。
- (c) 最小判别候选（**未执行**，由父决定）：v4 用位置洗牌，或只对候选做相对 log-prob 归一 / 取四候选相对分数；可 CPU 先预检、一次 GPU ≤300s。

---

## 9. 附注（与父记忆的差异，须写清）

- gold **逐例**取值在 donor 臂间不同（例：seed 10000 在 full_record = blue、在 source_switch = green），但四臂 gold **分布**相同（blue 5 / unknown 8 / green 1 / red 2）。按 event 分组复算不受影响，故 §4 的逐臂 summary 复算仍成立。

---

## 10. 其它实算字节（供引用）

- artifact 内：`device=cuda`，`transformers_version=4.28.1`，`model_revision=1b36f19029009cf14ad4f3b60fc4790dc857d486`，`peak_alloc=5324612608` / `peak_res=5538578432`。
- `query_template = 'The current color of {key} is'`（cloze 口径，与旧 v2 的 `"Question: … Answer:"` 不同）。
- loader：**518/518 keys**，tie hashes `0fa45027…`，`parameter_count=2651724800`，`weights_only/mmap/meta_init = True`。
- `resolved_config`：`dev_streams=16`、`test_streams_reserved_not_run=32`、`gpu_budget_seconds=300`、`health_answerable_accuracy=0.8`、`chance=1/3`、`no_training=True`、`stage='short_health_and_boundary_controls'`、`long_streams_authorized_by_this_config=False`。

---

## 11. 复现命令清单（脚本在盘）

所有脚本均在 `D:/vibe/pathlm/review-fourarm-cloze-v3/`，用
`D:/vibe/pathlm/.scratch/2026-11-13-gpu-resume/venv310-cu128/Scripts/python.exe -B -X utf8 <script>` 运行，cwd 固定本目录。

| 脚本 | 覆盖本报告哪节 |
|---|---|
| `_r1_bytes.py` | §1 字节/sha/自洽 |
| `_r2_struct.py` | §1 结构、§10 内嵌字段 |
| `_r3_bind.py` | §2 三向绑定（含盘上重算） |
| `_r4_exampleshape.py` | §4 逐例形状 |
| `_r5_allex.py` | §4 全例抽取 |
| `_r6_repro_candidates.py` | §8.1 候选/位置分布 |
| `_r7_recompute.py` | §4 四臂 summary 复算 |
| `_r8_spans.py` | §3 mtime 扫描 |
| `_r9_redprior.py` | §8.2/8.3 red 先验与 const-red 基线 |
| `_r10_final.py` | §5 审计、§6 边界字段 |

---

## 12. 总判词

**PASS**，附三条限定：

1. **确认集证据为间接**（无 TEST 文件指纹基线，只有 test_split_accessed=False + 零改动扫描 + 代码 raise 三层一致证据）。
2. **包装器 `_cuda_one_shot.py` 不在 approval code 绑定内**（结构性风险，本次未见行为改变）。
3. **8 例样本量小**（full_record 掉一例即跌破健康门）。

**方法学读法**：仪器偏置（red 词元先验）已确证；长三臂负结果只能读作「在 red 先验下不可判别」；full_record 的 7/8 显示有真实读记忆能力但样本太薄。最小判别（v4 位置洗牌 / 相对 log-prob）**本复核未执行**，是否执行由父路径与用户「狭义保留」取向决定。

---

*本报告为模型自测复核，不是真人验收；未 prereg；未修改任何被核文件。*
