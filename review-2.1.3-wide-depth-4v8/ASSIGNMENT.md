# review-2.1.3-wide-depth-4v8 · 只读复核工单

你是 fresh-context 复核者。**不复用执行者上下文**（`/pathlm/axes/2-depth/2.1.3-repeating`）。
完整工单原件：`D:\vibe\pathlm\.scratch\2026-11-18-parent-order-online.md`「工单一」。以下为可自足副本。

## 被复核对象
- 契约提交 `869b54f1f84a431a025d895c1192c5d9a4502d5f`（16:43:42）
- 读数提交 `3a5988ed18a841c91b4f53fce1948632679cb68f`（16:46:51）
- 目录 `axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8/`

## 权限（硬）
只读。不得改任何文件、不得 `git add`/`commit`、不得起 GPU 任务、不得发授权 JSON、不得写进被复核目录。
发现问题 = 写进你自己的复核报告，不是自己修。报告只落 `D:\vibe\pathlm\review-2.1.3-wide-depth-4v8\`（本目录）。

## 必查七条（`harness/SCHEMA.md` §14，缺一即不合格）
1. 判据线是否被改过（对照 PROTOCOL.md / config.json 与 `prereg_binding.json` 的 sha）
2. §12 三道对账是否做了、是否通过
3. 对照臂可比性（§13 三要素）
4. 干预活性（§10 活性量非零且与 measurements 一致）
5. 证据可回溯（results.json / evidence/measurements.jsonl 的数字与 REPORT.md 逐一对应）
6. 口径标注（快照/渐近等）
7. 回归：`experiments/20261114-ouro-fixed-depth/` 的 mtime 与内容未被破坏

## 本轮额外定序审查（必须显式回答）
- 绑定 16:43:20 → 契约提交 16:43:42（22s，<10min 窗）→ 读数 16:44:52–16:46 落盘 → 读数提交 16:46:51。
  判定：读数是否确实产生于绑定之后；`readings_existing_at_bind` 是否为空。
- 授权 JSON 在 `.scratch/2026-11-18-auth/wide-depth-4v8.json`（目录外，子路径读不到），
  只由 `run.py::authorize()` 进程内断言核验 ⇒ 确认这条在代码里是**硬断言**而不是可绕过的软检查。

## 必须独立复算（不得抄执行者的数）
- DEV/TEST 锚点：depth-4 逐例 NLL 与 20261114 的一致性，容差 max_abs ≤ 0.001、mean_abs ≤ 0.0001。
  执行者报 0.0/0.0 —— 你自己复算。
- 「分裂结论」三面板：纯文本 NLL 8 比 4 差、事实题 target NLL 更好、unknown 拒答退化。
  判断 REPORT.md 有没有把「只在一个面板成立」写成「整体变强」——这是本次最易出的过度声称。
- 准确率 0.9375→1.0 / 0.875→1.0 是否被如实标为**不显著**（McNemar p=1.0 / 0.125），不得叙述成提升。

## 交付与回铃
- 报告：本目录下 `REVIEW.md`，七条逐条 pass/fail + 定序结论 + 复算数字 + **一个总判词（pass/fail + 理由）**。
- 完成即 `ring` 父路径 `/pathlm`，一行说明判词与文件路径。

## 纪律
不 `git add -A/-u/.`；不动工作区他人未提交改动；模型自测一律标「不是真人验收」。
