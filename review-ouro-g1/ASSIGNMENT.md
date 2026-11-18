# 工单：fresh 独立复核 Ouro G1（2.1.3 hook-exit 用户自跑 DEV 读数）

## 你的身份与权限
你是 fresh reviewer，**不是**执行者。**只读**：不改被核文件、不 git add/commit、不起 GPU、不取锁、不签/发授权、不改 `project.yaml`/PROTOCOL/冻结阈值网格。模型自测一律标「不是真人验收」。

你的目录：`D:/vibe/pathlm/review-ouro-g1`（沙箱真实路径）。`read`/`grep` 直进别人的切片会被拒 ⇒ 用 `start_process` + python 子进程读**绝对路径**。解释器：`D:/vibe/pathlm/.scratch/2026-11-13-gpu-resume/venv310-cu128/Scripts/python.exe -X utf8`（纯 stdlib，**不要 import torch/transformers**）。`start_process` 的 `read_only:true` 在本部署不可用；cwd 必须在你自己目录内。

## 背景（一句话）
用户**本人亲手跑**了一次 ouro-1.4b 的 exit-hook 自适应深度 DEV 实验（G1）。产出被写成一份「代表结论」文档。父路径要的是：这份文档的每一句定量主张，第三方能不能独立复现；以及它自己声明的两个重大偏差（对照臂划分、Δ 只是名额落点差）是否如实。

## 被核对象（父已亲算的字节，你要自己重算，别照抄）
目录 `D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu/`
- `CALIBRATED-DEV-RESULT.md` —— 父算 **14690 B / sha256 `2abee43335f061465169ffe718081ef8184d60a94306922cb569d5e29e5efb9b`**
- `PLACEMENT-POWER-20261118.md` —— 父算 **11523 B / `d15264549adaa2013adbf15efc04c3379ee80cacf8882bc4f8eba51a33b319c4`**
- `_verify_calibrated.py` **5737 B / `31dd69aa1c297e2ba907fefd1a1afea78deee86f68876c460ebd437143ca6d44`**（声称纯 stdlib、只读、输出 `PROBLEMS 0`）
- `_placement_power.py` **5273 B / `6ee0a40fbd27c21939c0564d0323faf9ba7716fd63055c579d6cc2ed8868f3f0`**
- `config.json` 1407 B `6cc33b1ae8ca…`；`thresholds-g1.json` 4465 B `25d51ab52b0c…`；`study_gpu.py` 10147 B `a26ae697…`；`adaptive.py` 5987 B `86bcb402…`；`PROTOCOL-gpu.md` 11140 B `7bf712b7…`
- 原始读数（在切片 `.scratch` 下，**不在** experiments 目录）：`D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit/gate-calibrated-20261118.json` —— 父算 **22565 B / `bdc479cd2ecd3b6a629417536982362547e9e37f4225fb4e0a79cc4669c4bf9c`**（CRLF 口径）；同目录还有 `gate-calibrated-20261118-binding.json` 1403 B `df615c5b769b…`、`gate-calibrated-20261118.log` 960 B `ce662fde37c2…`、`separability-cpu-20261118.json` 10829 B `acc7d0908cf8…`、`gate_calibrated.py` 3311 B `c28de6e89b3c…`、`gate_frozen.py` 4406 B `f7d0d0da…`、`gate_policy_dev.py` 7398 B `51984406…`、`probe_hook_exit.py` 9786 B `35946224…`。
- 切片 `RESEARCH.md`：`D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/RESEARCH.md` —— 父算 **11871 B / `3db80ea245db63b473d8922c8546dd850ee0b4488c910b28d3bcb47878eb65e1`**；其中 §6（起始行 81，1-based）span 4155 B，sha256 应为 `579a07c7c4f8e33e9459804587feb4b213d82bafb5b41d69a52ef301373e9188`（请按字节 span 复算，不要按行号取）。

## 必须逐条判 PASS/FAIL（每项给复现命令与实测值）
1. **字节**：上述全部文件字节/sha 与父给值逐项相等（不一致就点名哪项、实测多少）。
2. **重跑断言**：在你自己的目录里跑 `_verify_calibrated.py`（用绝对路径、`-X utf8`），末尾必须是 `PROBLEMS 0` 且 exit 0。若脚本写了盘，明确记录它写了什么、写在哪（这本身要报）。同时检查它是否真的只 import stdlib。
3. **三面板读数**：从 `gate-calibrated-20261118.json` 行级数据**自己重算**：`text` 8×d4、`supported_facts` 14×d4+2×d3、`missing_facts` 8×d3；块调用 768/1488/576 精确相等；`supported_facts` mean ΔNLL = −0.03947504237294197、CI = [−0.2808789797127247, 0.18932519480586052]、tie 0.75 → verdict `indistinguishable`。断言与落盘 summary 逐字段相等（含 CI 端点逐位）。bootstrap 用 `study_gpu.same_budget_summary`（seed 20261114，2000 次）重算。
4. **§5 的代数恒等式**：文档称 Σ ΔNLL 逐位等于「两臂各自两个 depth-3 名额代价之差」（+0.7552623152732849、+0.8428813815116882、−1.0975847244262695、−1.1321596503257751）。自己从行级 NLL 重算这 4 个逐例 Δ，验证恒等式在浮点上是否真成立、是否只是巧合。**这是全文档最有信息量的主张，必须独立算。**
5. **§6.1 对照臂偏差**：验证「control arm == index-order `paired_fixed_assignment`」的结论是 False，并自己判断：实记录的 `fixed_depth` d3 落在哪两个 index、按 PROTOCOL-gpu.md §4.3（L104 附近）索引序应在哪两个 index。明确写出这对报告出的 Δ 有何后果。
6. **预登记复现**：`thresholds-g1.json` 对选中阈值 0.07316648587584496 的预登记 `{depth2:0, depth3:2, depth4:14, mean_steps:3.875}` 与实观测是否 MATCH；`separability-cpu-20261118.json` 是否真的在 GPU 跑之前就存在（看 mtime 与 binding 的 inputs sha）。
7. **样本与未读 TEST**：32 个 id 是否全部 `dev-` 前缀、0 例外；`held_out_test_accessed=false` 有没有字节级旁证。
8. **诚实边界**：文档 §0 标志、§1 的「已被证实 / 成立但力不足」二分、§8 的「能代表/不能代表」是否与你重算的事实一致；有没有把 `indistinguishable` 写成等价、把乐观上界写成泛化。**只核措辞与事实是否相符，不改文档。**
9. **`PLACEMENT-POWER-20261118.md`**：`k=2, m=4` 时精确单侧 p 下界 `1/C(4,2)=0.167` 的算法是否成立；「即便每次挑最优，α≤0.05 也不可能」是否由该读数推出；k=2 时 α=0.05 需 m≥7、α=0.01 需 m≥15 是否算对。

## 两个必须单独回答的问题
A. **`DEV-GATE-CONCLUSION-20261118.md` 不存在**（父亲查 0 命中）。子路径曾报告写过 13566 B。请全目录再确认一次「不存在」，并说明这对「唯一结论文档 = CALIBRATED-DEV-RESULT.md」的说法有无影响。
B. 这份读数的**可复现边界**到底在哪：哪些数是第三方能从字节重算的，哪些只能采信记录（如 2.87 GB 权重未重哈希、无 `gpu_name`/`model_run`）。列成两栏。

## 交付
写 `REPORT.md`（放在**你自己的目录** `D:/vibe/pathlm/review-ouro-g1/`）：总判词 PASS/FAIL + 九项逐条 + 两个单独问题 + 可复现命令清单 + 「不是真人验收」声明。写完 `ring /pathlm`，note 一行报结论与文件字节/sha。

## 纪律
- 不 `git add`；不改被核文件；不覆盖旧读数/失败产物；不碰 `D:/praxis2`；不装包/不 publish；不起 GPU；`ring` note 只能一行。
- 重新生成任何文件都只能落在你自己目录内，文件名前缀 `_`。
