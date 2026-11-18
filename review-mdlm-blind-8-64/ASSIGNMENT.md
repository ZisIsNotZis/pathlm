# 工单作废（DO NOT DISPATCH）：用户本人已于 2026-11-18T10:13Z 亲自完成盲审

> **本单不派、不 ring、不再执行。** 用户自己先只读盲件写下 P1–P4 判读，再对照 `_blind-key.json` 记录实际步数；结果见
> `D:/vibe/pathlm/.scratch/2026-11-14-project-completion/mdlm-entry/REVIEW-BLIND-8-64-20261118.md`（1753 B `45d7baa1731aac95eb356872786d25d83c7256d5db56c83c92a72772bfa6e414`）。
> 该记录是**真人判读**，优先于本单原定的模型盲审 + 客观指标方案。以下原文保留仅作历史。

---

# 工单：mdlm 匹配 8/64 盲化文本 fresh 盲审（只读）

立单：/pathlm 于 2026-11-18T10:14Z。执行者：/pathlm/review-mdlm-blind-8-64。

## 一句话任务
对一份**已盲化**（隐藏采样步数）的文本对照做 fresh 独立判读：判断 P1–P4 四组里，A、B 哪一段更可读，并报告你能公开复算的客观指标。

## 唯一被审对象（只读，不许改、不许 add）
- 盲化正文：`D:/vibe/pathlm/.scratch/2026-11-14-project-completion/mdlm-entry/BLIND-matched-8-64-20261118.md`
  实测 4360 B / sha256 `1ff9702756bbc0f2542b2985ed46f23f4ba78d3cbb0716c3fc54409118d2877e` / CRLF 0 / 7 个 U+FFFD（这 7 个是原文本真实内容，转写无损，**不是损坏**）。
- 背景材料（可读，用来知道设计，但**不得用来推断答案**）：
  `.../mdlm-entry/PREREG-MATCHED-8-64-20261118.md`（5860 B `642b3d6d…`）
  `.../mdlm-entry/REPORT-20261118-matched-8-64.md`（6684 B `21778f59…`）

## 硬性禁令（违反则本审作废）
1. **绝对不许打开 `.../mdlm-entry/_blind-key.json`**（1229 B `d6ff835bdafdfdb1…`）——那是答案键。也不要打开 `matched-8-64-s101..s104.json` 原始读数（内含步数）。你只许读上面三份文件。
2. 不许修改任何被审文件、不 `git add`、不装包、不 publish、不碰 `D:/praxis2`。
3. **模型判读不是真人验收**：结论必须标注 `not_human_acceptance=true`、`confirmatory=false`、`scientific_scope=readability_descriptive_dev_only_not_generalization`。不要写「用户会更喜欢」这类需要真人才成立的断言。
4. 不许猜 A/B 对应步数并把它当结论。若你忍不住推了，写进单独一节明确标「推测、不作证据」。

## 要交的东西
写 `REVIEW.md`（本目录内），至少含：
1. **P1–P4 逐组判词**：A / B / 判不出（tie）三选一，各附一句理由（引用原文片段，不要只给分数）。
2. **可复算的客观指标表**：每段给字符数、词数、type-token ratio、最长重复词串、三词重复率（distinct-3）、以及「是否语义漂移/出现非词」的标注。**指标与实际正文必须对得上**，写个小脚本 `_metrics.py` 复算并把输出贴进 REVIEW。
3. **方法边界**：你能证什么、不能证什么（例如「我判读的是可读性印象，不是模型能力结论」）。
4. **一致性自检**：盲化件里不该出现的字符串（`num_steps`、`101`–`104`、`distinct`、步数关键词）各自出现次数，实测报告。

## 环境
- 解释器：`D:\vibe\pathlm\.scratch\2026-11-13-gpu-resume\venv310-cu128\Scripts\python.exe`，中文一律加 `-X utf8 -u`。
- `start_process` 的 `cwd` 必须在**你自己目录内**；读外面文件用绝对 `D:/vibe/...` 路径（用 python 读，不要用 read 直进别的切片）。
- `read_only:true` 在本部署不可用，别加。

## 交付后
字节 + sha256 + 行数报清，然后 `ring /pathlm` 一行 note 指 `REVIEW.md`。
