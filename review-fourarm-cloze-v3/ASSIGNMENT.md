# 工单：fresh 独立复核 fourarm-cloze-v3（1.1.4.1 阶段C）

## 你的身份与权限
你是 fresh reviewer，**不是**执行者。**只读**：不改被核文件、不 git add/commit、不起 GPU、不取锁、不签/发授权、不改冻结 8 契约与 runtime 四件。模型自测一律标「不是真人验收」。

你的目录：`D:/vibe/pathlm/review-fourarm-cloze-v3`（沙箱真实路径）。`read`/`grep` 直进别人的切片会被拒 ⇒ 用 `start_process` + python 子进程读**绝对路径**。解释器：`D:/vibe/pathlm/.scratch/2026-11-13-gpu-resume/venv310-cu128/Scripts/python.exe -X utf8`（stdlib 够用，**不要**假设它能 import transformers）。`start_process` 的 `read_only:true` 在本部署不可用。

## 被核对象
- 读数：`D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/cuda-run-20261118T1021Z/fourarm-cloze-v3.json`
- 发行者自报：**56500 B / sha256 `d77784ea3739a62dbc6602542afcc697539860ce60d9e8c9422aa17243ee2810`**（你要自己重算，别照抄）
- 授权单：`D:/vibe/pathlm/.scratch/2026-11-18-auth/approval-fourarm-cloze-v3.json`（父签；父手上 2403 B / `d4c70e510ce30b39a8c948ec8983580e1b1bda546b34b546d6c614b833abc34b`，自核）
- 驱动与源码：`D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/` 下 `run_fourarm_cloze.py` / `_fourarm_scorer.py` / `_cpu_preflight_fourarm.py` / `_cuda_one_shot.py`
- 事前读数（旧）：`D:/vibe/pathlm/axes/1-time/1.1.4.1-explicit-memory/experiments/20261114-rolling-memory-control/evidence/fourarm-2026-11-18T0943Z/results.json` 应仍是 41469 B `c8297d3e…`（**未被覆盖**）
- 契约：同切片 `experiments/20261114-rolling-memory-control/prereg_binding.json`

## 必须逐条判 PASS/FAIL 的七项（每项给复现命令与实测值）
1. **字节与自洽**：产物字节/sha 与自报一致；`complete=true`、`error=null`、`stop_reason=null`、`gpu_seconds` ≤ 300、`row_counts` 四臂各 16、`state_audits` 条数与内容一致、`scoring_process_pid` 为真实子进程。
2. **绑定**：产物内 `approval_sha256` == 授权单实算 sha；`used_code_sha256`/`contract_sha256`(8 项)/`runtime_sha256`(4 项)/`old_results_sha256` 四组**同时**等于授权单与盘上实算；`contract_sha256` 再与 `prereg_binding.json` 逐项相同。
3. **确认集未动**：`test_split_accessed=false`，且磁盘上 TEST 相关文件 mtime/sha 未被本次运行改写（自己找证据，别只信标志）。
4. **四臂数字可复算**：从 `arm_analysis[*].examples` 逐例重算 `answerable_accuracy` / `answerable_wilson_lower` / `unanswerable_wrong_nonunknown` / `unanswerable_unknown` / `health_pass`，与 `arm_analysis[*].summary` 逐字段相等。父手上：full_record 7/8、real_state 2/8、reset 1/8、source_switch 2/8，仅 full_record health=True。
5. **物理审计**：`state_audits` 里旧张量/旧 storage 存活计数必须为 0；若有非 0 必须点名臂与条目。
6. **诚实边界**：`confirmatory=false`、`not_human_acceptance=true`、`scientific_scope=dev_instrument_fourarm_cloze_not_confirmatory`、`dev_only_threshold`/`confirmatory_risk_claim` 为 null 属既定行为（驱动硬编码 / scorer 返回空），**不得**因 null 判 FAIL，但要在报告写清它们意味着什么。
7. **事故透明**：驱动 `run_fourarm_cloze.py` 末尾是否有 `if __name__=="__main__": main()`；包装器 `_cuda_one_shot.py` 是否落在授权 `code_sha256` 绑定外。判断「同进程持锁 + 唯一一跑」是否仍成立（持锁 pid 与 scoring pid 的关系要写清）。

## 你最该独立回答的一个问题（本单重点，别只做算术）
四臂里 `real_state` / `reset` / `source_switch` 的**不可答题 16/16 全部选同一个候选**（据称是 red）。请你自己从 `examples` 核实：
- 是不是每个臂、每个 seed 的可答题与不可答题 gold 的候选 id/位置分布都一致？
- 「全选同一候选」是否可以用「候选集固定为那一个 id」解释（即题目根本没变）？还是确实在四选一里挑了同一个？
- full_record 的 7/8 是否也可能由同样的候选集/位置先验解释？

把能证明的与只能推断的分开写。这决定该负结果是「记忆没建立」还是「仪器有偏」——**不要**替父路径下结论，只给证据与判读选项。

## 交付
写 `REPORT.md`（放在**你自己的目录** `D:/vibe/pathlm/review-fourarm-cloze-v3/`）：总判词 PASS/FAIL + 七项逐条 + 上面那个问题的证据 + 一份可复现命令清单 + 「不是真人验收」声明。写完 `ring /pathlm`，note 一行报结论与文件字节/sha。

## 纪律
- 不 `git add`；不改被核文件；不覆盖旧读数/失败产物；不碰 `D:/praxis2`；不装包/不 publish；`ring` note 只能一行。
- 本目录整体应为未跟踪状态，你不 add。
