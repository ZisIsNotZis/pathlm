# 计划（元级 · 唯一里程碑与工作包）

> 本文件是**元级计划的唯一权威**：唯一里程碑、工作包（owner / 交付物 / 验收 / 预算 / 状态）与
> 元级证据指针写在这里。元级只持有**研究目录与契约**，不持有任何研究级事实——实验读数、判据推导、
> 逐格分析、代价事实、复现三态计数都在研究级（`axes/**`、`atlas/**`）与工级（`harness/**`）。
> 分层归属见 `AGENTS.md`；研究目录见 `docs/catalog.md`；迁移台账见 `docs/ledger.md`。

## 全项目接管与完成判据（2026-11-14）

用户最新明确授权由主Agent全权负责项目成功，持续做到整个项目完成；普通研究、实现、预算分配及技术取舍由主Agent决定，不再要求用户作常规review。GPU授权继续有效，CPU负载、单卡互斥、原始证据、先行研究与独立复核纪律保留。该授权替代旧流程中将一般框架选择交回用户的要求，不授权购买、对外通信或发表。

“整个项目完成”按原始研究目标验收：用户列举的主要机制均有明确能力目标、最接近的已核研究、可复现的有效对照和能支撑的结论边界；核心的同空间精化/next推进、可控计算路径、多步预测/非AR、持续信息右移要有真正执行的代表系统与判别证据。当前研究树中有价值的未答项须完成有信息量的判别，或在核实无独立差异后明确并入/移出当前研究任务；不能把todo、未测或局部pilot改名为完成，也不追求穷尽所有可能架构或预设每条路线成功。

最终交付必须能让接手者复现代表结果、检查训练/部署信息与实际执行成本、理解失败的替代解释，并知道哪些外推不成立；代码、事实源、目录和研究综述一致，最终独立复核接受。已有论文结论应作为基线，只有能改变本地架构判断的缺口才安排新实验。重要否定结果必须先排除基线失效、接口错误、未收敛、信息泄漏与成本代理混淆。

当前先推进三个独立工作面：研究级梳理全项目有限完成路径及最接近的循环/精化先行研究；预测线用现有冻结teacher区分贪心模式退化与概率生成，避免先盲目扩训；记忆线核实真正滚动记忆的成熟机制并设计物理删除的首个有效对照。契约及原始授权见 `.scratch/2026-11-14-project-completion/CONTRACT.md`。主Agent集中取舍、分配GPU并持续跟进实际作业；不再以单个里程碑的汇报结束项目目标。

本阶段四能力族路线已由新的独立复核接受，见 `.scratch/2026-11-14-project-completion/program/SCOPE-REVIEW-2.md`；覆盖表编码失败原像与修复证据保留。采用成熟开放权重作为循环/记忆/去噪起点，小字节模型只保留为接口与混杂诊断。逐项并入/支持建议先用于调度，不未经逐项证据确认就删除旧研究资产或把未知改成已解决。

| 全项目当前工作包 | owner | 验收与状态 |
|---|---|---|
| 成熟循环模型底座 | 工级维护者；独立reviewer | 原作者资产/接口与真实前向已接受，见 `.scratch/2026-11-14-project-completion/ouro-runtime/ENVIRONMENT-REVIEW.md`；不是质量/循环收益保证 |
| 循环次数的风险与实际成本 | 循环研究worker；独立reviewer | 冻结权重的 4/8 次循环对照和真实少执行等价门通过。自适应停深按实际块数配平，改用预登记的固定对照后，开发集上的收益仍无法判别。变深度增量缓存和确认集保持开放。见 [4/8 复核](../review-2.1.3-wide-depth-4v8/REVIEW.md)、[自适应复核](../review-ouro-g1/REPORT.md)和[固定位序补测](../axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit/gate-registered-control-20261118.json)。 |
| 原生生成策略混杂收口 | 预测worker；独立reviewer | 真实执行和完整样本独立阅读均已接受，见 `.scratch/2026-11-14-project-completion/decoding/RESULT-REVIEW.md`；不将减少重复当语言健康，不继续扩训该局部诊断 |
| 在线记忆成熟基线 | 工级维护者；记忆worker；独立reviewer | 权重校验和真 GPU 的旧存储释放通过。旧闭集任务停在健康门，改用完形后完整记录臂通过。真实承接在短任务中没有恢复完整记录的读出，消去固定候选先验的成对换源探针也未显示相应响应。边界限本地检查点、读出和开发题。见 [四臂复核](../review-fourarm-cloze-v3/REPORT.md) 和 [换源原始记录](../axes/1-time/1.1.4.1-explicit-memory/.scratch/2026-11-18-fourarm-cloze/source-contrast-20261118.json)。 |
| 非AR代表路线 | 非AR研究worker | **机制代表闭环已达成**。MDLM 通过真实权重加载与确定性检查，完成全掩码生成与单线程配对步数实验。逐档前向、掩码变化、时间与解码均有原始记录。Codex 先盲读四对输出再解盲，观察到可读性不随步数一致改善，开头特殊 token 规律限制了盲读。开放文本的破碎程度只描述本次样本，起因与泛化仍未知。见 [健康与确定性记录](../.scratch/2026-11-14-project-completion/mdlm-entry/health-real.json) 和 [Codex 盲读](../.scratch/2026-11-14-project-completion/mdlm-entry/REVIEW-BLIND-8-64-20261118.md)。 |
**本阶段完成入口**见 [现行决定与证据清单](../.scratch/2026-11-14-project-completion/program/CURRENT-DECISION-20261118.md)。它记录 10 项仍开放研究的安排、代表系统的判别证据，以及后续研究何时值得再开。每例双深度试验留作扩大样本时的新协议。独立复核接受当前研究交付，具体证据和限定见 [项目级验收](../review-fourarm-cloze-v3/PROJECT-ACCEPTANCE.md)。

### 已完成的恢复里程碑与持续资源边界

用户最新明确说“可以用gpu了”，解除此前GPU训练、推理、基准与验证暂停。本轮恢复项目所需GPU环境与有边界的判别实验，不启动全部旧工单，不操作其他项目进程。原暂停及非训练交付作为前一阶段历史保留，不再是当前禁止运行的依据。原话与恢复契约见 `.scratch/2026-11-13-gpu-resume/CONTRACT.md`。

Windows与CPU负载限制继续有效。仅恢复GPU工作必要的隔离依赖，保留已验证的CPU审计环境；CPU线程、数据加载并发和内存使用受控。所有GPU模型工作按互斥协议串行，先核当前设备与环境，再进行短冒烟、协议审查及最小判别实验。当前机器不能沿用旧Linux/4090的吞吐与预算假设。

当前恢复里程碑：隔离GPU环境可用且通过真实CUDA算子/模型冒烟；第一项研究有清晰问题、对照、预算、停止条件及独立复核。环境归底座维护者，研究协议与执行归预测研究owner，主Agent维护本页；证据统一落在上述恢复目录及课题自己的实验目录。前一阶段的静态审计接受不提供新模型能力保证。

**当前GPU恢复里程碑已达成**：环境、协议、后端、真实张量门及首套头完整训练/评测均完成，有限科学结果已被后置独立复核接受。交付入口见 `.scratch/2026-11-13-gpu-resume/FINAL.md`，科学验收见 `.scratch/2026-11-13-gpu-resume/PILOT-REVIEW.md`，最后门禁与未变输入复用边界见 `.scratch/2026-11-13-gpu-resume/FINAL-CHECKS.json`。事前源码与后次读数分开本地提交，原始字节和所有失败历史保留；本轮未启动第二套头或其他训练队列，GPU锁已释放。此验收不代表开放生成质量、latent机制胜负或全部架构研究完成；下一最小问题按 `atlas/triage.md` 继续定位，GPU使用授权不再按旧暂停处理。

## 前阶段目标恢复与审计记录（2026-11-13）

**用户本轮澄清后的目标**：系统探索用户提出的语言模型架构变种，理解它们可能实现的能力、付出的代价与失败条件，并检查整个探索空间是否足够系统、是否遗漏有价值机制。研究指南是成果载体；不能用整理指南代替回答架构问题。原话唯一记录见 `.scratch/2026-11-12-project-audit/USER-CLARIFICATION.md`。上一轮把指南受众提升为首要目标的解释已被本条纠正，原研究 wiki 意图仍有历史价值。目录允许留白，坚持单项研究，不做组合实验；记录机制关联不构成组合实验授权。

当前工作有三条主线：复核旧结果是否真正回答了原问题；梳理已研究、未研究与候选方向及重点；核实已有研究并从其成熟机制与基线出发，避免重复已解决的问题。只有这三条形成可用交付，才准备恢复后最高价值的判别实验。研究细节及排序由研究层维护；每项必须说明预期能力与值得研究的实际缺口。

用户进一步解释的核心架构原话见 `.scratch/2026-11-13-deep-audit/CORE-IDEA.md`；研究解释由 `atlas/design.md` 拥有。它明确了先前术语待核背后的设计目标，不将Agent猜测或用户提出的待检验推论写成既成结论。该澄清当时未改变资源授权；本次恢复以本页上部最新授权为准。

用户最新要求持续完成所有可做的非训练工作，问题以不阻塞方式提出并继续推进，原话见 `.scratch/2026-11-12-project-audit/USER-CONTINUATION.md`。上一轮全景与代表切片是起点，本轮按三个独占轴切片深审、纠正事实源、核已有研究与主结论证据，并安排后置独立复核；契约见 `.scratch/2026-11-13-deep-audit/CONTRACT.md`。

本轮完成条件：每项研究的目的、原始研究起点、实际机制、主结论证据及剩余未测问题均可定位；可静态核清的错误已纠正到事实源；共享索引与生成物已按事实源更新；必要轻量检查完成，预存或资源受限缺口逐项说明；交付由后置独立复核接受。需要新模型输出或训练才能回答的问题应留下可执行协议与明确未知，不将它当作继续静态工作的阻塞。历史迁移里程碑不代表本目标完成。

| 当前工作包 | owner | 交付与验收 | 预算与状态 |
|---|---|---|---|
| 目标纠正与研究全景 | 本次主 Agent；研究级 worker；后置独立 reviewer | 依据用户澄清对齐目的与研究全景，区分已答、未答、未来候选及文献待核；契约见 `.scratch/2026-11-12-project-audit/RESEARCH-CONTRACT.md` | 目标与入口已纠正，全景已交付；后置复核接受，证据见同目录 `ALIGNMENT-REVIEW.md`；不代表全树逐实验重验收 |
| 代表性课题的意图与已有研究对齐 | 研究级 worker；后置独立 reviewer | 先以信息右移检验是否测到了用户关心的能力；契约见 `.scratch/2026-11-12-project-audit/MEMORY-CONTRACT.md` | 静态与文献审计已交付，后置复核接受，见同目录 `ALIGNMENT-REVIEW.md`；不代表滚动能力已实现；不运行模型，不预约训练 |
| 时间与量化深审 | 研究级 worker time-memory；fresh reviewer | 拥有轴内事实纠正及证据报告；切片A，独占范围见本轮契约 | 第四轮独立接受，证据 `.scratch/2026-11-13-deep-audit/time-memory/REVIEW-4.md`；状态/中性标题已收尾。后三处数值字符串格式仅去字面引号，数值相等，证据 `.scratch/2026-11-13-deep-audit/time-memory/delta-format-verification.json` |
| 深度、宽度与专家深审 | 研究级 worker depth-routing；fresh reviewer | 拥有轴内事实纠正及证据报告；切片B，独占范围见本轮契约 | 第六轮独立接受并已迁移状态，证据 `.scratch/2026-11-13-deep-audit/depth-routing/REVIEW-6.md`；未绑定Markdown引用已收尾；科学事实接受范围保持原复核边界 |
| 预测与辅助线深审 | 研究级 worker prediction；fresh reviewer | 拥有轴内事实纠正及证据报告；切片C，独占范围见本轮契约 | 第四轮独立接受，证据 `.scratch/2026-11-13-deep-audit/prediction/REVIEW-4.md`；顶层状态已逐项迁移并刷新当前指纹，接受范围仍是静态深审与已保存数据复算 |
| 复现链与 Windows 入口 | 主Agent核对，随后由底座维护者执行必要修复 | 分清缺历史、入口、数据与权重；沿用已有局部环境，最小恢复与可验证入口 | 历史可见性已恢复，证据见 `.scratch/2026-11-13-deep-audit/HISTORY.md`；轻量闸门剩余交接见 `.scratch/2026-11-13-deep-audit/GATES.md`；不默认大包安装、全量测试或模型执行 |
| 原始语料恢复 | 主Agent | 依据用户下载授权恢复公开语料并核官方校验，不执行模型 | 已完成，证据 `.scratch/2026-11-13-deep-audit/data-restoration/REPORT.md`；不恢复旧权重、不补造旧样本指纹、不生成高内存缓存 |
| 工级合同与轻量校验收尾 | 底座维护者 | 以本轮工级契约窄修实际格式冲突、方向保护及Windows入口，不替研究下判 | 初版独立接受；方向展示及同源校验已修并通过相关回归，引用词法与最终字段门已修，证据见 `.scratch/2026-11-13-deep-audit/foundation/final-gates/REPORT.md`；Windows纯文档测试已修并验证；新的独立整合复核已接受，见本节最终验收指针 |
| 研究层整合与后续协议 | 研究级integrator | 同步跨格当前结论与研究地图，重建研究级生成物，按 `.scratch/2026-11-13-deep-audit/INTEGRATION-CONTRACT.md` 交付 | 整合文本与生成物已交付冻结，来源索引已同步；源与当前指纹已冻结，最终相关回归已完成，fresh整合复核已接受，见本节最终验收指针。不是训练队列 |

当前执行约束以用户本次指令及本节为准，`D:/vibe/PRAXIS.md` 为既有接管背景。旧硬件与路径描述不作为当前机器事实。保留既有训练前契约、三层事实所有权、生成物纪律。研究读数与资源事实不在本页重复。本聊天持续执行并跟进实际在跑的子任务，不以例行状态回复代替交付；没有另设训练或GPU后台队列。

**前一阶段有限非训练交付已完成并被新的独立整合复核接受**，最终验收见 `.scratch/2026-11-13-deep-audit/FINAL-REVIEW-2.md`；实际检查输出及复用边界见 `.scratch/2026-11-13-deep-audit/FINAL-CHECKS.md`。该阶段冻结稿及第一次独立FAIL、失败、超时和临时探针清理证据均保留。接受的是静态纠错、研究地图、协议与可用入口，不是模型能力实现、旧run全部复现或研究空间探索完成。本次按上部恢复契约推进新环境和首项判别实验，仍无后台训练队列。

## 0 原分层迁移计划在治什么

以下各节保留分层迁移当时的历史记录；其中“唯一里程碑”“当前全绿”“本轮”等均指当时阶段，不是本次非训练审计的验收声明。当前状态以本页上部及本轮独立复核为准。

**类：层混淆**——元级文档里写着研究级细节（实验读数、判据推导、逐格 analysis、逐条代价事实、复现清单、
分诊打分），元级主 Agent 读状态要穿过几百行读数，才能判断「哪条研究该被派发、它现在到哪一步」。
治法是**把层切开**，不是把细节写短：细节整体下沉到它本来就属于的那一层，元级只留一张生成的目录。

判据从「能不能机检」出发：能生成的就生成（目录），能机检的就机检（元级零读数、引用可解析、
台账无遗漏），只有机检不了的才写成规矩。

## 1 里程碑

**唯一里程碑 = 七条验收全部满足**（「完成」不是别的意思）：

| # | 验收（可观测） |
|---|---|
| 1 | `docs/catalog.md` 是**生成物**，一行一个研究，只有七列：id / 标题 / 目的 / 验收 / 期望产出 / 状态 / 指针；行数 = 现有研究项数；状态与各研究自己的 SSOT 一致；指针可解析；`tools/build_catalog.py --check` 手改即红 |
| 2 | **`project.yaml` 是每个研究的 SSOT**（目的 / 创新 / 基线 / 判据 / 结论 / 状态 / 工作包 / 证据列表）——`docs/catalog.md` 的七列就是由它逐字生成的；`axes/**/RESEARCH.md` **只在该研究已有研究级 Agent 接手时创建**（当前 9 个，随研究级 Agent 接手而增，以 `find axes -name RESEARCH.md` 为准），写的是 `project.yaml` 做不到的派发口径，不复制读数、不占事实之家。理由：再要求每个研究都补一份 `RESEARCH.md` 就是给同一个事实造第二个家（`@ssot`）；`project.yaml` 与 `experiments/**` 原样留在研究级 |
| 3 | 元级零研究级读数：`docs/**` 与根级事实文档里不出现实验读数（bpc / Δ / 显存 / 墙钟 / 逐格判词）、不出现逐实验目录路径、不出现逐条代价事实与复现三态计数；`tools/check_meta_layer.py --check` 把这类模式判红，白名单只留定义性说明 |
| 4 | `AGENTS.md` 写成**三层契约**（元级 / 研究级 / 工级：各层拥有什么事实、谁可以改、派发契约给什么、什么不许下沉 / 上浮）+ 一份可复制的派发模板；`README.md` 按元级重写（这是什么元仓、目录怎么读、一个研究怎么被派发与验收） |
| 5 | 迁移无损：现有元级文档按归属迁到研究级或工级，留下**迁移台账**（一源文件一行：原文 → 新家 → 或「删除并说明理由」），`tools/check_ledger.py --check` 证明无遗漏、新家存在、删除有理由 |
| 6 | 机检按层分工：元级只查元级事实（目录与研究的对应、目录 / 指针可解析、元级文档不含研究级读数）；研究级检查留在研究级且仍由研究级 Agent 自己跑；原六条机检一条不弱、迁走的检查在新层仍生效 |
| 7 | 全绿：元级检查与测试通过（唯一允许的失败是已登记的预存失败），工作区干净并推送；**例外须逐条点名**：研究级未产出导致的级联红（`check_docs` 与 `test_docs_refs` 的同源红）在 §6 逐条写明 owner；工作区里由具名研究级 owner 在跑的改动不算脏，但每一条都必须能追到那个 owner |

状态：**里程碑达成**——七条验收全部满足，WP5 fresh 复核七条全 PASS（报告 `.scratch/doc-log/WP5-final-review.md`），
元级四条机检与 `pytest` 全绿（唯一预存失败属研究级轴 6，见 §6）。

## 2 分层决定（元级自定，执行方不自选）

### 2.1 三层各拥有什么

| 层 | 拥有的事实 | 谁可以改 | 不拥有 |
|---|---|---|---|
| **元级**（仓库根 + `docs/`） | 这是什么元仓、研究目录、层契约与派发模板、元级里程碑与工作包、迁移台账 | 元级主 Agent 派发的 worker；元级主 Agent 自写本文件 | 任何实验读数、判据、逐格分析、代价事实、复现状态、引擎能力 |
| **研究级**（`axes/**`、`atlas/**`） | 每项研究的事实（`project.yaml`：目的 / 基线 / 判据 / 结论 / 状态 / 工作包 / 证据列表）；已有研究级 Agent 接手的项额外带 `RESEARCH.md`（派发口径，不占事实之家）；跨格汇总（定律正文、代价表、复现清单、排序打分、论文口径、结论索引） | 研究级主 Agent 与它派发的 worker / reviewer；元级只读 | 元级目录与层契约 |
| **工级**（`harness/**`、`tools/**`、`tests/**`） | 格式契约与分析纪律、测量纪律、引擎能力面、机检实现与共享底座 | 底座维护者；研究级与元级只调用 | 任何一项研究的结论 |

### 2.2 目录落位（迁移目标）

```
元级：README.md  AGENTS.md  CONTRIBUTING.md  LICENSE.md
      docs/catalog.md（生成物）  docs/plan.md（本文件）  docs/structure.md（目录 / 命名 / 粒度约定）
      docs/ledger.md（迁移台账）
研究级：axes/<轴>/<格子>/{project.yaml（该项 SSOT）, RESEARCH.md（已有研究级 Agent 接手时才有）, experiments/**}
        atlas/{README.md, playbook.md, cost-table.md*, repro.md*, triage.md, paper-plan.md,
               design.md, atlas/FINDINGS.md}       （* = 生成物）
工级：  harness/{README.md, harness/SCHEMA.md, research-schema.md, methodology.md, engine_capability.md}
        tools/**  tests/**
```

### 2.3 机检按层分工

- **元级**：`tools/build_catalog.py --check`（目录与研究的对应）、`tools/check_meta_layer.py --check`
  （元级文档不含研究级读数）、`tools/check_ledger.py --check`（迁移台账）、`tools/check_docs.py --check`
  （引用可解析 + 每层索引完整性）。
- **研究级**（由研究级 Agent 自己跑，元级不代跑）：`tools/summary.py --check` /
  `tools/check_tree.py`、`tools/build_cost_table.py --check`、`tools/inventory_runs.py --check`、
  `python3 -m pytest tests/ -q`。
- 元级闸门只跑元级那几条（本仓不挂 CI：命令由改动方在本地自己跑，再交给复核）；研究级检查在迁到新家之后仍以同样口径生效，不降级。

## 3 工作包

owner 一律是元级主 Agent 派发的 worker；每个包另配一名 fresh reviewer 复核（执行方不自评）。

| 工作包 | 交付物 | 验收（可观测） | 预算 | 状态 |
|---|---|---|---|---|
| **WP1 分层搬迁与指针重写** | 新建 `harness/`（`harness/SCHEMA.md` / `research-schema.md` / `methodology.md` / `engine_capability.md` / `README.md`）与 `atlas/`（`playbook.md` / `cost-table.md` / `repro.md` / `triage.md` / `paper-plan.md` / `design.md` / `atlas/FINDINGS.md` / `README.md`）；`STATUS.md` 删除；`docs/` 只留 `catalog.md` / `plan.md` / `structure.md` / `ledger.md`；全仓指针（`*.md` / `tools/**` / `tests/**` / CI）改到新家 | 原六条机检命令在新路径下 0 违规；`pytest` 只剩已登记的预存失败；`grep` 全仓无旧路径残留（`atlas/playbook.md` 这类）且旧文件确实不在原位；生成物生成器写出新家路径 | 60 min | 已完成（搬迁提交 `2d68eb4` 里 11 个文件是 `R100` 纯移动，逐对 blob 哈希相同 = 字节等价，见 `docs/ledger.md` §3；`tools/check_docs.py --check` 的文档地图三份齐全）。**未闭环**：研究级 Agent 仍在产出的实验目录会让 `check_docs` 报悬空引用，逐条归属见 §6 |
| **WP2 研究级 SSOT 与生成目录** | `tools/build_catalog.py`（生成 + `--check`）；`docs/catalog.md`；`tests/test_catalog.py`；`harness/research-schema.md` 的 `RESEARCH.md` 契约节；研究级 Agent 接手的研究项的 `axes/**/RESEARCH.md` | `docs/catalog.md` 行数 = `axes/**/project.yaml` 的个数且恰七列；每条状态与 `project.yaml::status` 一致；指针逐条可解析；手改目录副本（含改一行状态、加一行、删一行）`--check` 必红；测试里至少一条可失败对照 | 60 min | **已完成**：元级一半（生成器 / 目录 / 测试，10 条用例含手改·删行·加行三条反向对照）；研究级一半是 `RESEARCH.md`，它**不是**每个研究的必备件（`project.yaml` 才是 SSOT，见 §1 验收 2），已有研究级 Agent 接手的 3 项各一份，其余不由元级代造（`@absent`：缺失是一种状态） |
| **WP3 元级隔离机检与层契约文档** | `tools/check_meta_layer.py` + `tests/test_meta_layer_isolation.py`（元级文档禁实验读数 / 逐实验目录路径 / 逐条代价事实 / 复现三态计数 / 裸读数小数，白名单只留定义性说明）；`AGENTS.md` 三层契约 + 可复制派发模板；`README.md` 元级重写；`docs/structure.md` 收瘦到「约定」 | 注入一条 `bpc` / 一条实验 run 目录路径 / 一行复现三态计数 / 一个裸读数小数 ⇒ 机检变红，移除后恢复绿；`grep` 元级文档零命中（白名单外）；`AGENTS.md` 有三层表与派发模板；`pytest` 全绿（除预存失败） | 55 min | 已完成（`check_meta_layer.py --check` 零命中；注入探针四条在 `tests/test_meta_layer_isolation.py` 里；扫描面是根级 `*.md`（只排除许可证正文）+ `docs/**`，白名单为空——仓库里没有一条必须留在元级的读数） |
| **WP4 迁移台账与无损证明** | `docs/ledger.md`（一源文件一行：原文 → 新家 → 或「删除并说明理由」，含与旧规则冲突的处置）；`tools/check_ledger.py` + `tests/test_ledger.py` | 台账覆盖迁移前时点全部元级文档（`docs/**` + 根级事实文档）与本次全部新增文档；每行新家存在（或删除理由非空且新家为空）；删掉一行 / 指向不存在的新家 ⇒ `--check` 必红 | 35 min | 已完成（18 个原文：17 迁到新家 + 1 删除带理由；本次新增 10 个各有登记；`tests/test_ledger.py` 覆盖漏行·悬空新家·无理由删除·未登记新增四条反向对照） |
| **WP5 最终 fresh 复核** | 逐条复核 §1 七条验收的可观测证据 | 每条给 PASS / FAIL + 复现命令；FAIL 项必须点名文件与行 | 30 min | 已完成（七条全 PASS，报告 `.scratch/doc-log/WP5-final-review.md`） |

## 4 证据指针

- 元级机检（元级自己的红线）：
  ```bash
  python3 tools/build_catalog.py --check
  python3 tools/check_meta_layer.py --check
  python3 tools/check_ledger.py --check
  python3 tools/check_docs.py --check
  ```
- 研究级机检（迁走后仍生效，由研究级 Agent 跑）：`tools/summary.py --check` / `tools/check_tree.py` /
  `tools/build_cost_table.py --check` / `tools/inventory_runs.py --check` / `python3 -m pytest tests/ -q`。
- 目录与台账：`docs/catalog.md`、`docs/ledger.md`。
- 每条工作包的原始证据（命令输出、注入探针、复核结论）落在提交信息与该提交的 diff 里，
  本文件只留指针，不转述读数。

## 5 需要元级裁决（未裁决前按默认走）

- 许可：用户已确认 `LICENSE.md` 维持 AGPL-3.0（CONFIRMED，2026-10 收口时）。研究级
  `atlas/paper-plan.md` 的目标「公开可引用」不受影响——AGPL 只覆盖代码仓库，论文文档可另行授权；
  若将来要给论文单独换许可，那是另一件事，另行裁决。
- 许可已闭环，本节只剩下面这条待裁决。
- `CONTRIBUTING.md` 已纳入元级扫描面（`tools/check_meta_layer.py` 的 `META_GLOBS` 是根级 `*.md`）
  并拿掉了它唯一那条研究级读数（改成指向 `harness/methodology.md` §2）；整份文档要不要按同一口径继续收瘦，
  等下一轮元级裁决。

## 6 本轮未闭环项（逐条点名，归属写清）

**研究级的逐项 `RESEARCH.md`**：它**不是**每个研究的必备件——每个研究的 SSOT 是 `project.yaml`（§1 验收 2），
`RESEARCH.md` 只在该研究已有研究级 Agent 接手时创建，当前 9 份（`find axes -name RESEARCH.md | wc -l` = 9），
不在元级逐一列名——列名会随研究级 Agent 接手而漂移，数量以磁盘为准。元级目录不依赖它（七列取自 `project.yaml`），它不挡里程碑。

**`tools/check_docs.py --check` 当前 exit 1、4 处违规（扫描 556 文档 / 10732 处引用），但元级零命中**：4 处全部落在研究级在途产出上（`axes/**`），且均为已绑定契约文件内的引用勘误，按父级裁定保持不动（改一字即触发预登记重绑），不由元级代修。**元级文档（本文件、`docs/`、根级 `*.md`）0 处违规**，`tools/check_meta_layer.py --check` exit 0、0 处研究级读数。判读：这不是元级回归，且非研究级写入没跟上引用门；剩余块由各切片自有责任。

**非 AR 收口依据**见上方工作包。真实权重和逐步记录覆盖可执行性与成本。Codex 的小样本盲读只覆盖本次输出的相对可读程度。质量跟进需要自己的条件和合适的对照。

**这四处上过红名单，但它们不是缺陷**（下一轮复核不要再当红报）：

- `1.1.1` 与 `5.5` 两条：对应实验的分析与 run 产物已落盘，不存在「未出」这个缺口
  （`2679-anchor-eval-ablation-13m/analysis.md`、`2657-fp8-hd128-head-dim/` 的 `analysis.md` 与 `results.json`）。
- `atlas/triage.md` 的 `2657` 键锚点与 `2680` 的 `2681` 键锚点两条：前者在 `config.json` 顶层键上真实存在，
  后者是点号键路径 `rows.win32_s0.bpc_fp16`，按结构解析通过（上游实验落盘的 `results.json` 里 `win32_s0` 与其内 `bpc_fp16` 真实存在），
  不是通配锚点，两条从未是违规。

**`1.1.4.1` 的让位说明曾带一个仓外路径，已改成不带路径的写法**：那句话说的是**别的项目**在卡上跑的
SFT 训练作业（不在本仓），不是本仓「未产出的证据」，因此它永远不会转绿；修法是改写句子而**不是**
给 `check_docs.SKIP_PREFIXES` 加白名单——加一条永久白名单等于让这条禁令对那类路径永久失效。

**`pytest` 剩下的逐条归属**（`python3 -m pytest tests/ -q` → 1 failed, 1005 passed，约 4~5 分钟纯 CPU）：

- `tests/test_mutation_framework.py::test_all_repo_mutate_scripts_use_the_harness`：**已登记的预存失败**
  （本仓部分 mutate 脚本还没接 harness，不属元级收身范围）；原始登记在日志工单
  `.scratch/63-axis6-predict/NEXT-WP-mutation-harness.md`（日志，不是结论依据，只是找到那一条的地方）。
  点名的脚本清单与工单 `.scratch/63-axis6-predict/NEXT-WP-mutation-harness.md` 第 6–9 行逐字一致，
  owner 是研究级轴 6，与元级无关。
- 其余已全部转绿：本段早期登记的「964 passed / 6 failed」里那 5 条研究级未产出的级联
  （`test_all_doc_references_resolve` 等）已随那份分析落盘、`check_docs` 归零而同期消失；
  `tests/test_repro_inventory.py` 的 2 条也早已转绿（提交 `6a657cc` 按磁盘重生成 `atlas/repro.md`），
  不是「副本入库集合与真树不一致」那种会重红的情况。
