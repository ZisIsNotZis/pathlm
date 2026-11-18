# 架构研究地图

要回答的是：同一个token能否在语义一致的工作空间中继续补细节，而由next head负责推进到一个或多个未来token；这些计算路径能换到什么能力、付出什么代价、在哪些条件下失败。研究树是组织这些问题的载体，目录完整不是机制已经成功。

**三个切片的非训练深审已独立接受并完成顶层状态收尾。这里只接受当前有界的本地判读与静态审计，不代表全部旧run重新执行、候选模型能力通过或文献已查全。最终来源指纹及复核证据见[整合记录](../.scratch/2026-11-13-deep-audit/integration/REPORT.md)。**

## 从目录到有限能力证据

当前用四族能力组织实作：同空间精化与可控路径、持续信息右移、next推进与多步/非AR、支撑它们的实际资源路径。每族必须有健康代表系统、有效对照、实际成本与可重跑判别；旧局部判读不能替代这些能力。逐项46项的保留、支持、并入或移出执行建议及证据依赖见[研究程序](../.scratch/2026-11-14-project-completion/program/REPORT.md)和[逐项处理表](../.scratch/2026-11-14-project-completion/program/coverage.json)。这些是树管理建议，当前目录身份尚未改变。

首个实作改用已训Ouro-1.4B，先测固定真实循环次数，后核动态停止；Huginn作精化/推进及缓存对照。实际作者参考代码先全算后选出口的边界已写入[设计](design.md)，下载身份与32token首门见[基线入口](../.scratch/2026-11-14-project-completion/program/BASELINE-ENTRY.md)。小字节pilot保留局部接线证据，不作为成熟语言能力上限。

## 核心设计怎样拆开检验

| 问题 | 当前解释与证据边界 | 定位 |
|---|---|---|
| 同空间精化 | 相同维数/tied读出不证明同语义、单调精化或任意跳层重放无伤；完整路径后的重复也须检验 | [设计契约](design.md)、深度/读出各项 |
| next推进 | 单步和多步头的预测跨度、teacher信息和部署追加位置必须对应；裸E/self和T1/next是不同接口 | 预测各项、[接口审计](../.scratch/2026-11-13-deep-audit/prediction/teacher-readout.json) |
| latent、logits、softmax、离散回路 | 连续hidden回送、词表打分线性回送、概率期望embedding和实例化token反馈不能当同一臂；非线性运算上期望输入不等于路径边缘化 | [回路映射及未执行协议](../.scratch/2026-11-13-deep-audit/prediction/REPORT.md#用户核心设想的跨轴定位与未运行协议) |
| 信息右移 | 把旧内容写入右侧状态，承接多次调用后真正删除左侧前缀；持续运行不等于无限精确召回 | [显式记忆事实源](../axes/1-time/1.1.4.1-explicit-memory/project.yaml) |
| 概率与调度 | 当前token正确概率、草稿接受概率及多算一次的边际收益是不同量；信号必须在决策前可用 | [选择器](../axes/9-backlog/9.1-selector-scheduling/project.yaml) |

“无伤”必须指定基线与风险：保持核心语义、不差于无精化起点、不差于完整路径，以及同预算优于最强固定路径是不同承诺。固定验证协议、训练部署路径覆盖及实际执行成本都不能由hidden相似度替代。用户原话见[核心澄清](../.scratch/2026-11-13-deep-audit/CORE-IDEA.md)，不以严格代数幂等替换其目的。

## 已有研究是起点

UT提供循环计算与动态停止的起点，LayerSkip区分早退训练与自投机纠错；Medusa已有多头与共享节点树，EAGLE已有前移token条件的特征草稿。MDLM给出了掩码扩散似然界，Coconut给连续hidden回送的相关路线。StreamingLLM的稳定驱逐不等于语义搬运，Compressive Transformer/AutoCompressors是压缩载体的不同路线。这些工作不自动回答本地特定实现，也不能把“换个规模重复”当独立贡献。

全文/摘要核查及未核配方的边界保留在逐项sota_baseline及三个审计报告；没有“所有相关工作已查全”的承诺。只建立机制关联的条目须先找出能改变判断的具体差异，尚无差异就不排重复训练。

## 研究逐项定位

本表覆盖当前全部研究项，只摘要能力与证据边界，不持有读数或另造状态。顶层judged只表示有明确本地判读，包括特定实现失败，不等于研究家族已终判；以各行链接的事实源为准。跨轴关系仅作导航，不授权组合实验。

| 研究 | 想获得的能力 | 已有认识的边界 | 最小剩余差异 |
|---|---|---|---|
| [1.1.1](../axes/1-time/1.1.1-hard-window/project.yaml) | 少看历史能省什么 | 窗口质量有局部观察，多个窗口种子共用固定full参照 | 配方方差与固定参照方差分开；稠密掩码不当真实省量 |
| [1.1.2](../axes/1-time/1.1.2-soft-decay/project.yaml) | 距离偏置能否兼顾长短程 | 已恢复对数距离偏置历史，不等于ALiBi；带内不证明改善 | 对齐线性/对数偏置和位置构造，先处理已知可见性缺陷 |
| [1.1.3](../axes/1-time/1.1.3-visibility-cap/project.yaml) | 有限键预算如何分配 | 预算约束不是独立压缩算子；训练窗口和评测删除不同 | 复用已有位置/内容对照，定义实际执行与存储预算 |
| [1.1.4.1](../axes/1-time/1.1.4.1-explicit-memory/project.yaml) | 把旧内容搬右后持续删前缀 | 短片段显式状态有信号，尚无跨调用多轮滚动验收 | 状态承接、物理删除、真实dtype预算、衰减和错误确信 |
| [1.1.4.2](../axes/1-time/1.1.4.2-compression/project.yaml) | 压缩表征保留哪些信息 | 已有删除探针不是三类压缩器结果 | 先明确压缩载体与读写目标，不能用低损伤替代保留证明 |
| [1.1.4.3](../axes/1-time/1.1.4.3-compression-trigger/project.yaml) | 何时压缩及保留谁 | 部分排序使用完整序列未来query，不能部署为在线策略 | 仅用决策时可见前缀重建排序，分开oracle辅助参照 |
| [1.1.4.4](../axes/1-time/1.1.4.4-external-retrieval/project.yaml) | 活跃缓存外精确查记忆 | 本地待研；近邻外存已有公开先例 | 外存增长、更新检索费与活跃KV预算分列 |
| [1.1.4.5](../axes/1-time/1.1.4.5-implicit-vs-explicit/project.yaml) | 隐式传播与显式写入有何差异 | 窗口实例失败不否证所有隐式搬运 | 对齐可达性/参数/真实预算和真删除协议 |
| [1.2.1](../axes/1-time/1.2.1-dilated/project.yaml) | 同键数怎样覆盖远处 | 局部与长序列观察依赖布局，未兑现稀疏执行 | 分层布局与每层铺远分开；不由远键删除单独定因 |
| [1.2.2](../axes/1-time/1.2.2-block-sparse/project.yaml) | 稀疏连边或线性核的取舍 | 固定模式、块条带、线性核是不同本地实例 | 不能互相否证或等同Longformer完整语义 |
| [1.2.3](../axes/1-time/1.2.3-content-topk/project.yaml) | 把键预算用于相关内容 | 内容与最近窗口有局部质量差；现代码全量QK和稠密PV | 先区分当前精确选法与可选稀疏检索实现 |
| [1.2.4](../axes/1-time/1.2.4-dynamic-merge/project.yaml) | 更深层能否少处理token | 本地待研，Hourglass已给因果层级先例 | 识别动态合并独立差异及原位置输出的因果恢复 |
| [2.1.1](../axes/2-depth/2.1.1-early-exit/project.yaml) | 简单token能否少算 | 阈值门控只测单checkpoint的固定前沿代理 | 分桶损失定位不是上下文损伤因果分解；独立浅模型仍缺 |
| [2.1.2](../axes/2-depth/2.1.2-skipping/project.yaml) | 跳过哪些层不伤关键内容 | 已测输出旁路质量；旧代码仍执行完整Block | 先实现真跳计算并对齐训练/部署和缓存 |
| [2.1.3](../axes/2-depth/2.1.3-repeating/project.yaml) | 参数共享能否换来更多计算 | 已测循环相对同算力独立深层较差、同参数较好 | 固定两种调度不回答任意shuffle或测试时精化；容量/优化未分 |
| [2.2.1](../axes/2-depth/2.2.1-residual-form/project.yaml) | 残差更新如何稳定 | 局部终点未分辨不等于终质等效 | 中间读出尺度、初始化与端到端能力分别核 |
| [2.2.2](../axes/2-depth/2.2.2-attention-residual/project.yaml) | 按内容读取历史深度 | 两种本地注意聚合未显示质量收益 | 活性/资源和单种子限制，不能否证任意跨层注意 |
| [2.2.3](../axes/2-depth/2.2.3-learned-layer-sum/project.yaml) | 学习复用历史层表示 | 本地加权和未显示收益，DenseFormer并非凸组合要求 | 对齐混合位置、最终DWA及参数结构后才谈未解决差异 |
| [2.2.4](../axes/2-depth/2.2.4-parallel-sublayer/project.yaml) | 层内并行减少依赖链 | 质量点和理论依赖图存在；吞吐未验收 | 同机器实现并发、带宽与资源争用不能靠结构图替代 |
| [2.2.5](../axes/2-depth/2.2.5-weight-sharing/project.yaml) | 共享粒度怎样省参数 | 本项待研，循环邻项已有相关数据 | 和循环边界去重，从UT/ALBERT差异而非重造共享出发 |
| [2.3.1](../axes/2-depth/2.3.1-layer-capacity/project.yaml) | 容量沿深度如何分配 | 只改变FFN分配的局部观测 | 不可外推残差维度、注意容量或所有分配方式 |
| [2.3.2](../axes/2-depth/2.3.2-layer-resolution/project.yaml) | 逐层先粗后细表示 | 本地待研，Hourglass是已有起点 | 因果下采样/上采样、位置恢复与动态合并分开 |
| [3.1.1](../axes/3-width/3.1.1-uniform-narrowing/project.yaml) | 一次训练多档宽度 | 已测部分弹性档；单训对手并未全齐 | 不同MAC点不充同算力比较，缺少档不编成已失败 |
| [3.1.2](../axes/3-width/3.1.2-layer-width/project.yaml) | 逐层改变残差宽度 | 尚无已核独立增量；block内部变宽不是同义 | 先识别相对DeLighT等的因果残差接口差异 |
| [3.1.3](../axes/3-width/3.1.3-position-width/project.yaml) | 按位置或内容分配宽度 | 只有锚探针；内容token路由已有先例 | 位置偏置与内容难度分开，先找不重复的增量 |
| [3.1.4](../axes/3-width/3.1.4-ffn-ratio/project.yaml) | FFN隐藏比怎样分配 | 已测有限分配未检出收益 | 同前缀初始化/通道选择交互尚未隔离 |
| [3.1.5](../axes/3-width/3.1.5-channel-sparsity/project.yaml) | 只激活有用通道 | 稀疏掩码质量可测；旧实现仍执行全矩阵 | 解析可跳零项不是实际执行节省，先过实现前提 |
| [3.2.1](../axes/3-width/3.2.1-readout-reparam/project.yaml) | 让中间/末层状态更可读 | 读出有局部收益，非线性额外贡献未检出 | 不能定因全部是参数或只是优化加速 |
| [3.2.2](../axes/3-width/3.2.2-per-exit-readout/project.yaml) | 不同出口是否需要独立读出 | 浅层绝对质量和相对末层一致率是不同指标 | 一个等参放法不排除所有其他容量配置 |
| [3.2.3](../axes/3-width/3.2.3-tied-untied/project.yaml) | 输入输出权重是否解绑 | 只有锚与准备，新增处理臂为空 | 先取得指定处理臂才可比较；不由目录存在升格判过 |
| [4.1](../axes/4-moe/4.1-sparse-experts/project.yaml) | 专家容量能否少激活而增益 | 旧质量终点保留；归一top1的直接任务梯度前提有缺陷 | 区分浮点残差、权重变化、有效学习与上游表示分区 |
| [4.2](../axes/4-moe/4.2-routing-balance/project.yaml) | 有效分工又不拥塞 | 本项无均衡对照；池化均匀不排除逐层集中 | 先明确任务路由，再对齐均衡/容量控制而非机械补臂 |
| [4.3](../axes/4-moe/4.3-expert-granularity/project.yaml) | 更细粒度和共享专家有什么差异 | 外部已有相关消融，本地未建立独立增量 | 尺度不同不自动等于新机制，先定义可识别差异 |
| [5.1](../axes/5-quant/5.1-kv-quant/project.yaml) | KV低位能省多少存储 | 数值往返与解析格式有证据，非持续打包低位缓存 | 标尺真实dtype、打包张量和内核执行须对应 |
| [5.2](../axes/5-quant/5.2-weight-quant/project.yaml) | 权重低位质量与存储取舍 | 浮点假量化数值实验，不是打包部署 | 实际选定矩阵分母不当全模型字节；完整部署另验 |
| [5.3](../axes/5-quant/5.3-activation-quant/project.yaml) | 激活低位能否降低带宽 | 小样本假量化与解析流量，不是低位GEMM或峰值 | 流量之和、同时常驻、实际内核分开 |
| [5.4](../axes/5-quant/5.4-low-rank/project.yaml) | 低秩状态与低位KV如何比 | 有限潜维和预算点有局部质量比较 | 参数/种子与接口对齐，不能据未见失效推断失效秩 |
| [5.5](../axes/5-quant/5.5-fp8-head-dim/project.yaml) | fp8和标尺摊薄的边界 | 格式字节与往返数值有证据 | 跨head维点来自各自checkpoint，不是免费改变同一模型 |
| [5.6](../axes/5-quant/5.6-window-quant-retrieval/project.yaml) | 窗口低位等复合能力的边界 | 已有部分窗口量化点，检索腿仍缺 | 记录原已授权产物不等于新组合授权；pending不称全无或全齐 |
| [6.2](../axes/6-predict/6.2-speculative-decoding/project.yaml) | 多跨度草稿及条件/概率组合 | 多候选提高局部接受；K行平铺非共享树 | 冻结只指原生质量；R仅层位置代理，非完整FLOPs |
| [6.3.1](../axes/6-predict/6.3.1-diffusion/project.yaml) | K步去噪能否并行生成 | 已有条件首定格CE，不是有效NELBO或生成似然 | 不同信息集不判扩散失败；成本N分母和K方向已修 |
| [6.3.2](../axes/6-predict/6.3.2-pad-fill/project.yaml) | 已知布局的一次填空 | 有双向/因果条件CE，mask表征可见 | 目标隐藏门不代表AR因果；自由生成未验收 |
| [6.3.3](../axes/6-predict/6.3.3-latent-regression/project.yaml) | 未来表征监督及直接/验证输出 | 旧13M监督收益保留；新小模型接线配对改善同前缀预测，原生AR及候选仍重复（有限结果已独立接受） | 旧13M、独立质量与teacher/尾行暴露仍缺；[本次增量证据](../.scratch/2026-11-13-gpu-resume/prediction/PILOT-REPORT.md)，旧整合指纹仅前阶段 |
| [6.4](../axes/6-predict/6.4-training-fill/project.yaml) | 退出行的KV与回送表征 | 填充/同权重提交差有局部观测 | 投影为d²工作；回打分峰值差不定位OOD原因 |
| [9.1](../axes/9-backlog/9.1-selector-scheduling/project.yaml) | 预测正确性还是继续算的收益 | 已核固定候选代理包络，非生成强基线 | 信号/词表成本与决策可用性；校准不等于调度收益 |
| [9.2](../axes/9-backlog/9.2-iteration-refinement/project.yaml) | 同token精化与跨token回路 | 局部重建负结果不否证一般循环 | 无外部新信息不代表无推断收益；回路/读出接口分别定义 |

## 当前资产与执行边界

公开enwik8原始语料已恢复到本项目约定位置，并按官方长度、MD5和SHA1校验通过，见[数据恢复记录](../.scratch/2026-11-13-deep-audit/data-restoration/REPORT.md)。旧checkpoint没有备份，缓存尚未生成；原始语料就绪不恢复旧模型，也不补造旧run缺失的切分/样本随机流指纹。后续协议不再以“原始语料不存在”阻塞，仍须核实际缓存、权重与输入对应关系；后续只生成实际实验需要的缓存，资源与GPU串行执行以当前计划为准。

## 从问题到候选实验

先看[优先级与完整候选协议](triage.md)。其中每个候选说明要改变哪个判断、已有最强基线、单因素干预与不变量、资产缺口及停止条件；没有现机GPU耗时臆测或执行队列。用户已恢复GPU授权，弱CPU与Windows负载边界继续有效；隔离环境及有界实验按[当前计划](../docs/plan.md)执行，隔离环境与首pilot已有限验收，新的开放模型兼容性仍需单独核实。

只要静态证据能定位实现/指标缺陷，就先修协议；修复不保证模型结果变好。真实新效果只能由新授权下的模型结果及后置独立复核建立。两份生成清单[代价表](cost-table.md)、[复现清单](repro.md)分别反映登记字段与入库资产规则，不是新模型实验数量或已逐个跑通的证明。
