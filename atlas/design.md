# 核心设计（RAP）与仓库布局

> 「RAP」是用户对本仓库核心设计的简称（沿用对话原文）。本文写**当前研究目标、设计假设**与
> **共享底座**；每一条轴上的实验研究在 `axes/` 下，方法学在 `harness/methodology.md`，
> 历史定律与适用边界在 `atlas/playbook.md`，旧标签不代表本轮重新验收。

## 1. RAP：同空间逐层精化 + 变深度提交

**核心设想已经澄清**：把“在当前token的语义工作空间中补充细节”与“推进到下一个或多个未来token”分开。前者由可跳过、重放或循环的精化层完成，后者由next head完成；循环载体还可分别是latent、logits/softmax或离散实例化选择。用户原话唯一记录在 [核心设想澄清](../.scratch/2026-11-13-deep-audit/CORE-IDEA.md)。此前把idenpotence直接扩展为严格代数幂等的解释已被本次澄清取代。

这是一个有明确能力目标的设计：希望省略精化主要损失细节，重复和重排不会破坏既有语义，并允许next head多步推进。**这些希望是待检验的推论，不是“同空间”自动带来的保证。** 普通AR残差流维度固定，也不等于已证每层都在同一语义坐标中；各层最终受下一token目标训练，不足以证明当前token信息必然被逐层转换掉。

### 把设想拆成可验证的契约

| 契约 | 需要建立什么 | 不能拿什么替代 |
|---|---|---|
| 同坐标 | 中间状态维度与接口兼容 | 兼容不证明语义一致 |
| 同语义工作空间 | 层间共享可用的语义锚，关键事实能持续读出 | tied embedding、共享词表或高相似度不单独证明 |
| 精化 | 任务相关细节或预测风险随计算改善，核心语义不漂移 | 残差更新、低更新范数不自动保证有益 |
| 跳层/重放/重排的稳定性 | 干预后的质量、核心事实与风险在明确容差内 | 原路径单调不保证换路径；比起点不差不等于追平完整模型 |
| next推进 | 显式区分当前状态细化与未来状态/分布预测，部署条件可用 | 普通共享读出不自动是可重新送回模型的状态推进器 |

一个极小反例说明约束缺口：状态x始终表示“同一目标量的估计”，目标0；R₁(x)=x/2，R₂(x)=2x−1。起点1沿原路径为1→0.5→0，平方误差逐步下降；跳过R₁则到1，完整路径后重复R₂则到−1，重排则到0.5。坐标和语义都没换，原路径也确实精化，仍不保证路径干预无伤。它不否证设想，说明需要对干预后可达状态的更新规律施加额外约束。

可行候选应从较弱且有价值的保证起步：共同语义锚近似保持；精化残差限制在可解释的细节子空间；共享风险/能量对可达状态尽量下降；更新步幅或收缩性约束防止重复失稳；训练覆盖将要部署的路径，并配输出风险门。它们是候选机制，不能一起强塞进一项实验；也不能以任一约束代替任务质量验收。精化若产生有用细节，next head应能利用这些细节，但是否更好必须测。

### 当前证据覆盖到了哪里

- 跳层与循环的主定位在 `axes/2-depth/2.1.2-skipping/project.yaml`、`axes/2-depth/2.1.3-repeating/project.yaml`。现有实验测固定层旁路和两种重复调度，没有建立共享语义锚、任意重排或测试时任意循环的无伤契约；固定跳层旧实现还先执行完整Block再mask输出，未兑现省计算。
- 浅层读出与多出口在 `axes/3-width/3.2.1-readout-reparam/project.yaml`、`axes/3-width/3.2.2-per-exit-readout/project.yaml`，只覆盖部分可读性与质量代理。与全深度输出一致率下降不等于绝对浅层质量下降，更不是语义空间漂移的充分证明。
- next head及三类回路的实际映射由预测切片维护，见 `axes/6-predict/6.2-speculative-decoding/project.yaml`、`axes/6-predict/6.3.3-latent-regression/project.yaml`、`axes/9-backlog/9.2-iteration-refinement/project.yaml`。本节不复制其逐项判词。latent能携带未直接读出的信息，logits/softmax与离散选择会引入不同的信息丢失和误差传播，不能视为等价回路。

更完整的逻辑审计、原论文定位与静态证据见 [深度、宽度与路由深审](../.scratch/2026-11-13-deep-audit/depth-routing/REPORT.md)。循环精化已有UT等先行研究，先找用户“精化与推进分离”的独立差异，不以重造通用循环模型当成果。信息右移仍是另一项能力目标，其滚动状态与前缀删除协议由对应研究维护；上述关联不授权组合实验。

原RAP的“全深度验证后提交”保留为可验证草稿路线的协议选择，不强制直接早退和扩散采用同一输出承诺。浅层监督、tied读出、冻结主干挂头均是可替换设计选择，不是所有变种必须接受的普遍不变量。前阶段静态审计没有运行模型；当前已转入代表系统的受控实作，资源与执行边界见 `docs/plan.md` 当前节。


### 已训练循环模型的直接起点

UT、Huginn与Ouro已提供可复用的循环计算起点；本项目不再把从头小字节模型作为所有机制的默认裁判。当前优先以Ouro-1.4B冻结权重的真实循环次数曲线检验质量与风险，Huginn作精化/推进分离及自适应缓存的重要对照。核实范围和首项协议见[能力程序](../.scratch/2026-11-14-project-completion/program/REPORT.md)。

实际静态核查发现：[Ouro作者固定源码](https://huggingface.co/ByteDance/Ouro-1.4B/blob/7ea635ba1575ae9ab4ae1d83d83e16a6e47fe696/modeling_ouro.py)先执行全部循环，再选中间读出；该实现的exit_threshold不是实际跳算证明。先改变total_ut_steps测真实次数，动态停止须另有KV/位置/输出对齐及actual block调用证据。该观察限此源码，不否定论文或其他实现；任意shuffle/重放无伤仍未建立。

## 2. 共享底座（既有RAP实现；变种需声明适用部分）

下表是既有RAP接口，不是整个研究空间的前提；本轮未运行核验。

| # | 偏离点 | 当时设计理由 | 实现 |
|---|---|---|---|
| 1 | **tied 读出 + 无 final LayerNorm** | 旧实现选择 `logits = h·Eᵀ` 作为接口；同维度/tied并不建立同语义或无伤保证 | `pathlm/depth_ar.py::readout` |
| 2 | **变深度增量解码的填充语义** | stock KV cache 无法表达「某些位置只跑到第 k 层」；已退出位置的 KV 用冻结表征经本层投影填充 | `DepthARDecoder._layer_kv`（与并行 forward 逐位一致，单测钉死） |
| 3 | **全深度重打分的定稿不变量** | 变路径下必须有一个与路径无关的正确性判据 | `depth_ar.tf_acceptance` / `spec_cost_model` |

每项仍须给普通decoder-only基线并声明全部偏离，不能把RAP接口偷换成无条件stock对照。

**引擎能力**：`KVHeadProjectionMixin`（KV 头投影从 block 类解耦）+ 窗口掩码作为
**正交装饰层** + `ComposableBlock` 承载 `GQA × carry` ⇒ `GQA × carry × window`
**可组合**，缺省（全关）与 stock `Block` 逐位相同。**完整的接受/拒绝矩阵与拒绝点见
`harness/engine_capability.md`**（由 `tests/test_engine_capability.py` 机器核对）。

## 3. 评测套件：按任务选择可比部分

| 组件 | 作用 | 位置 |
|---|---|---|
| clean bpc / 深度-bpc 曲线 | 税与精化单调性 | `pathlm/depth_ar.py::depth_curve` |
| tf@k（真值前缀上的浅层/末层预测一致率） | 浅层相对一致性代理，不是自由生成质量或逐轮草稿接受率 | `depth_ar.tf_acceptance` |
| 验证的层位置工作代理 | 仅指定布局的归一工作量，完整FLOPs/延迟另核 | `depth_ar.spec_cost_model` |
| workspace 探针 | null 能量 / 有效读出秩 / functional_dirs | `depth_ar.workspace_probe`、`readout_workspace_energy` |
| needle 电池 | 保留/检索（v2 构造） | `pathlm/eval.py` + `probe_*.py` |
| 三信号监测栈 | prob0 / 路径分歧 js / distinct-2 | `pathlm/gen_quality.py` |
| Slider 分配器 | 校准 → 双货币成本模型 → 求解器 → 验证解码 | `pathlm/slider.py` |
| 天平方法学 | 三列账本 / 方差界 / 双货币 / 冒烟+变异 | `harness/methodology.md` |

新研究线先声明输出承诺、条件信息、指标身份与比较分母，再选择适用的旧仪器；扩散、直接生成和验证纠错不能被强行装进同一AR似然或同流承诺。旧探针只有在任务及接口相容时才可复用。

## 4. 仓库布局

当前设计与研究导航在atlas；逐项事实见[研究地图](research-map.md)所链接的事实源；格式/测量契约与机检在harness/tools；目录和元级计划在docs。完整层归属只链接[AGENTS](../AGENTS.md)，不在本页复制。

入口为[研究地图](research-map.md)、[结论导航](FINDINGS.md)、[优先级](triage.md)；逐项读数不在本页重复。旧布局清单完整保存在[整合前像](../.scratch/2026-11-13-deep-audit/integration/before-atlas.json)。

## 5. 代码布局：现状与迁移计划

Python 代码**当前原地保留**（`pathlm/`、`train_*.py`、`probe_*.py` 等，见 §4）。
迁移为可安装包的计划如下（**尚未执行**）：

1. 把 `pathlm/` 变成可安装包（`pyproject.toml` + `pip install -e .`），
   测试与探针改为包内导入；
2. 引擎/历史形态进 `archive/engines/`，**评测套件**抽成 `tools/evalkit/`
   （共享底座，见 §3）；
3. 每个格子实验目录自带 `run.py`，从 `tools/evalkit/` 取天平。

在此之前，任何格子实验都应该：在实验目录写 `run.py` → 调用仓库内现有脚本与
探针 → 把原始结果落进实验目录。

## 6. 阅读路径

先读[研究地图](research-map.md)，再按[本层索引](README.md)进入事实源；本文拥有核心设计解释，不复制逐项判词。
