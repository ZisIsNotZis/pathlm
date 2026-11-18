[English](README.en.md) | **简体中文**

<img src="assets/logo.svg" alt="pathlm" width="200">

# PathLM Research Wiki

系统探索语言模型架构变种：从跳层、层循环、跳跃读出到信息右移与不同生成方式，理解这些设想可能实现什么能力、付出什么代价、在什么条件下失败。

研究从用户提出的架构设想和已有实验出发，用**研究树与单项实验指南**组织问题、证据和复做办法。目前有 46 个研究项按轴编排；目录用于检查覆盖与遗漏，条目允许留白。索引完整、格式合规与结论可信需要分别检验，现有目录不证明设计空间已经穷尽。

当前重点是逐项审计旧结果是否回答了原问题，梳理已经研究、尚未研究与值得继续的方向，并核实已有研究，在其机制与强基线上寻找实际缺口。旧判词是待复核的研究资产，不能笼统背书，也不能仅因受到质疑便认定全部错误；每项研究都应说明预期能力、实测后果与证据边界。

研究坚持单项实验，不做组合实验。训练与评测可以用于取得研究证据，交付以可核实的研究发现和指南为主。用户已明确恢复GPU授权；Windows与CPU负载限制继续有效，GPU环境与有界实验须按 [当前计划](docs/plan.md) 的隔离、互斥和验收条件逐步执行。授权恢复不表示环境已就绪，也不启动全部旧工单。

## Windows：先做轻量审计

从仓库根目录打开 PowerShell。本机已有的项目解释器为 `D:/vibe/pathlm/.scratch/2026-11-12-runtime/venv310/Scripts/python.exe`；底座复核已验证其 Python、PyYAML 与 pytest。默认 `python` 可能指向另一个版本，不能据此判断项目依赖缺失。当前不需要新建环境或安装大型依赖。

```powershell
$env:PYTHONUTF8='1'
& .scratch/2026-11-12-runtime/venv310/Scripts/python.exe -X utf8 tools/summary.py --check
```

这是只读字段与证据检查入口，不运行模型；校验通过不等于科学结论通过。其他轻量入口与已验证范围见 [底座报告](.scratch/2026-11-13-deep-audit/foundation/REPORT.md)及其独立复核。局部解释器不入库，干净克隆不保证自带它；跨机器环境准备见 `tools/bootstrap.sh`，该说明对应前一审计阶段的CPU环境与依赖最小化；恢复GPU所需的隔离依赖以当前计划为准。

## 现在能做什么

先读 [当前架构研究地图](atlas/research-map.md)：从核心设想进入各项问题、已有证据边界和剩余差异。页面头部说明整合与最终复核状态；本入口不把草稿视为整树已验收。

- **研究目录**：`docs/catalog.md` 一行一个研究项（id / 标题 / 目的 / 验收 / 期望产出 / 状态 / 指针），由 46 份 `project.yaml` 逐字生成，手改即红。
- **六个研究轴 + 三条辅助线**：时间 · 深度 · 宽度 · 专家（MoE） · 量化 · 预测，外加参照线、工程纪律与 backlog（轴 7 / 8 不立项，只记台账与随附实验）。
- **历史定律编号与有界经验**：`atlas/playbook.md` 写正文与适用边界，`atlas/cost-table.md`（生成物）把定律 ↔ 证据 ↔ 观测代价逐行对上。
- **复现清单**：`atlas/repro.md`（生成物）逐实验回答「run 在哪、产物在不在库内、重跑命令是什么、能不能字节级复现、缺什么」。
- **结论索引**：`atlas/FINDINGS.md` 一条结论一行，只指路，不持有数字。
- **研究优先级**：`atlas/triage.md` 按「能否改变判断」给研究项排序，历史批次只作追溯，当前按实际增量定位。
- **引擎与评测底座**：`pathlm/` 里的变深度增量解码（`depth_ar.py`）、评测套件（`eval.py` / `gen_quality.py`）、分配器（`slider.py`）与模型件（`model.py`、`exit_policy.py` 等），配 `configs/` 的实验臂配置和 `train_*.py` / `probe_*.py` 入口。
- **机检**：`tools/` 下每个 `--check` 都是一条可失败的闸门，`tests/` 把纪律钉成单测。

## 仓库怎么组织

仓库按**三层**切开，一条事实只有一个家，别的层只放指针：

| 层 | 目录 | 拥有什么 |
|---|---|---|
| **元级** | 仓库根 + `docs/` | 这是什么仓、研究目录、层契约与派发模板、里程碑与工作包、迁移台账 |
| **研究级** | `axes/**`、`atlas/**` | 每项研究的事实（`project.yaml` 是该项 SSOT）、跨格汇总（定律、代价表、复现清单、排序、论文口径） |
| **工级** | `harness/**`、`tools/**`、`tests/**` | 格式契约与测量纪律、引擎能力面、生成器与机检、共享底座 |

```
README.md / README.en.md   门面（中文为主，英文镜像）
AGENTS.md                  层契约、派发模板、协作纪律（写给 agent）
CONTRIBUTING.md            贡献流程与硬性规则
docs/                      元级：catalog.md（生成物）/ plan.md / structure.md / ledger.md
atlas/                     研究级跨格汇总：playbook / cost-table / repro / triage / FINDINGS / design / paper-plan
axes/                      研究级逐项：<轴>/<研究项>/project.yaml（SSOT）
harness/                   工级：SCHEMA / research-schema / methodology / engine_capability
tools/                     工级：生成器与 --check 机检（含 bootstrap.sh、evalkit/）
tests/                     工级：共享底座测试
pathlm/ configs/ train_*.py probe_*.py slider.py
                           共享底座与历史引擎（原地保留，迁移计划见 atlas/design.md）
.scratch/                  历史工单与原始证据（只读日志，不是权威）
archive/                   旧项目只读资产
assets/                    logo
LICENSE.md                 AGPL-3.0 全文
```

三层之间只通过三种方式说话：**指针**（别处只链到事实之家）、**生成物**（目录 / 代价表 / 复现清单由 `tools/` 从事实源逐字生成，`--check` 与手改副本逐字节比对）、**机检**（`tools/check_meta_layer.py` 判「元级文档里出现研究级读数」，`tools/check_docs.py` 判引用可解析与每层索引完整）。所以「谁拥有这条事实」不是约定，是能跑红的。

一个研究项的寿命是：元级按 `AGENTS.md` 的模板派一张契约（目标 / 范围 / 权威输入 / 交付物与验收 / 预算 / 停止条件）→ 研究级在 `axes/<轴>/<研究项>/` 里预登记判据、跑实验、落读数与判词 → 跨格事实由 `atlas/` 汇总 → fresh 上下文的复核者检阅，直到找不出问题。

## 怎么开发与自检

以下是按需开发入口，不是本轮执行清单。当前只做资源边界允许的静态与轻量检查；模型依赖安装、训练、推理和全量测试均不由这些示例自动授权。Windows轻量命令请使用上方已验证的项目解释器。

```bash
pip install -r requirements-dev.txt        # 完整模型开发的可选依赖；本轮不执行
```

按你动的那一层跑机检（每条都是退出码闸门）：

```bash
# 元级
python3 tools/build_catalog.py --check     # 研究目录与 project.yaml 逐字节一致
python3 tools/check_meta_layer.py --check  # 元级文档不含研究级读数
python3 tools/check_ledger.py --check      # 迁移台账无遗漏、新家存在、删除有理由
python3 tools/check_docs.py --check        # 引用可解析 + 三层索引完整

# 研究级
python3 tools/summary.py --check           # 研究项字段 / 证据 / 口径（= tools/check_tree.py）
python3 tools/build_cost_table.py --check  # atlas/cost-table.md 与 project.yaml 逐字节一致
python3 tools/inventory_runs.py --check    # atlas/repro.md 与磁盘一致
python3 -m pytest tests/ -q                # 完整底座测试，非本轮轻量验收
```

改事实只改事实源，再重跑生成器：目录改 `project.yaml`，代价表改 `project.yaml`，复现清单改磁盘上的 run。**生成物禁止手改**——`--check` 会红。

## 干净克隆重建不了什么

- **数据**：原始语料不入库，干净克隆不会附带或自动下载。本工作区已恢复原始语料，来源与校验见 [数据恢复记录](.scratch/2026-11-13-deep-audit/data-restoration/REPORT.md)；这不代表训练缓存已生成或旧run输入已复原。
- **逐 run 的原始产物**：各实验目录下的 `runs/` 被 `.gitignore` 排除；已入库的 `analysis.md` / `results.json` 在库内。哪些能字节级复现、缺什么，看 `atlas/repro.md`。
- **权重**：派生权重不入库，当前原语料恢复不能恢复旧权重；下载其他权重不能冒充旧run重训或复现。模型执行须另按当前资源与实验契约授权。
- **模型与设备面**：轻量文档检查不需要模型栈；模型及设备相关验证须按各自依赖与能力面另核。本轮不运行模型或全量测试，历史设备记录不作当前环境保证。

## 怎么贡献

- **报问题**：向本仓提 issue 或 PR。一句话说清「哪个文件、哪条结论、你认为它错在哪」，比长篇更容易被处理。
- **提 PR 前**：自己跑一遍属于你那一层的机检（上面那两组命令），并按 `harness/methodology.md` 的口径写数字。
- **贡献规则**：`CONTRIBUTING.md` 是入口；格式契约见 `harness/SCHEMA.md` 与 `harness/research-schema.md`，研究树布局见 `docs/structure.md`。
- 新实验必须在训练前绑定契约（`python3 tools/prereg_bind.py <实验目录>`），绑定完就提交。

## 后续方向

后续问题由 [研究地图](atlas/research-map.md) 和 [当前分诊](atlas/triage.md) 定位：先看已有工作已经回答了什么，再找能改变判断的具体差异。没有独立增量的条目允许保留待研，不为补齐目录启动重复实验。

研究源、历史经验与复现清单是已有资产，其接受边界由相应审计与复核说明。包装改造和论文主张是候选计划，不能代替架构能力验收；论文方向见 `atlas/paper-plan.md`。模型恢复与资源决定只以 `docs/plan.md` 当前边界为准，不在此建立队列或承诺自动继续。

## 许可

**代码许可：AGPL-3.0**，全文见 `LICENSE.md`（版权 ZisIsNotZis）。

**文档与论文的发布许可另议**：`LICENSE.md` 覆盖的是代码；`atlas/paper-plan.md` 的目标是公开可引用，文档通常用 CC BY 一类许可，尚未裁定。
