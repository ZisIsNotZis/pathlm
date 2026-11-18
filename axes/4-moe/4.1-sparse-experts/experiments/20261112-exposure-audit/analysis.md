# 稀疏专家再分析：先验证路由能否收到有效任务梯度，再讨论延长训练

## 人话结论

旧数据仍说明：在原来的有限预算和实现下，增加专家没有带来可测的质量增益。但当前发现比“要不要多喂数据”更靠前的疑点：**旧实现把唯一选中专家的概率除以它自身，直接消掉了路由器应收到的任务梯度**。旧预检只有百万分之二的路由梯度绝对和，靠“非零”就通过，不能证明路由学会了任务。建议下一笔资源先投入路由梯度/更新的微型验证，而不是直接延训至560M token。此结论不是说路由分配不变，也不是说旧质量数字造假。

## 1 问题、范围与实际工作

调查原始问题：现有学习曲线/逐层专家曝光能否区分欠训练、负载不均与容量无法兑现，从而选择延训或改路由。只读PRAXIS、AGENTS、4.1 project、2611 的 [config.json](../2611-moe-topk-vs-dense-same-active-macs-13m/config.json)、[analysis.md](../2611-moe-topk-vs-dense-same-active-macs-13m/analysis.md)、[results.json](../2611-moe-topk-vs-dense-same-active-macs-13m/results.json)、[preflight.json](../2611-moe-topk-vs-dense-same-active-macs-13m/preflight.json)、[run.py](../2611-moe-topk-vs-dense-same-active-macs-13m/run.py)、训练驱动和../../../../../train_depth_ar.py；只写本目录。无GPU、不安装、不调用LLM，未运行PyTorch。执行标准库脚本audit.py，得到audit.json（输入SHA256、逐批配对差、终评逐层曝光和局部标量有限差分）。这是后验诊断，不是改动旧预登记判据。

复现（仓库根）：

```powershell
python -X utf8 axes/4-moe/4.1-sparse-experts/experiments/20261112-exposure-audit/audit.py
```

旧训练文件均已显式指向相邻2611目录；本目录的 `audit.py` / `audit.json` 为后验审计产物。

## 2 最能改变下一实验的源码证据

### 2.1 来源匹配

实际读取[2611运行脚本](../2611-moe-topk-vs-dense-same-active-macs-13m/run.py) SHA256为 `7cf7c70218cc3d5bc52b6300019e92dded71a4089a2a06b565f60b727f9ddc0c`，与`../2611-moe-topk-vs-dense-same-active-macs-13m/results.json::code_hash_run_py`、code_hashes以及`../2611-moe-topk-vs-dense-same-active-macs-13m/prereg_binding.json::contract_files`中的运行脚本键一致。[2611配置](../2611-moe-topk-vs-dense-same-active-macs-13m/config.json)实际SHA256为 `e998cb19150e0b17e4b167fd23b5d7446bfb3fa3c3528dfbc54489ca1dc9aca1`，也与绑定/结果记录一致；[2611训练驱动](../2611-moe-topk-vs-dense-same-active-macs-13m/train_arms.sh)实际SHA256为 `74ae703bdaa0e95752878734dec9ec143b899c03d3b2eee84e5ebc6703af4147`，同样匹配。此检查建立“本地代码与记录声称的训练代码相符”，不等于重新取得旧权重验算训练。

### 2.2 严格局部推导

config.json声明所有MoE臂 top_k=1、gating.renorm=true、aux_weight=0。../2611-moe-topk-vs-dense-same-active-macs-13m/run.py:82–88：softmax后topk，随后 `topv = topv / topv.sum(-1, keepdim=True).clamp_min(1e-9)`。对top-1，设选中概率为p，则每行分母就是p，选中专家的乘数w=p/p=1。E∈{4,8}时p_max≥1/E，远大于1e-9，clamp不改变式子。

固定输入x与选中专家e、避开argmax并列边界时，前向是 y=f_e(x)，不依赖router权重W；等价地 dw/dp=(p-p)/p²=0，故任务损失 dL/dW=0（实数精确运算）。topi用于argsort/bincount/索引，不提供关于离散选择的梯度（../2611-moe-topk-vs-dense-same-active-macs-13m/run.py:101–117），代码未见直通估计器或其他梯度替代路径。类的其它方法只有共享前向/朴素前向与使用率收集，没有router辅助损失。train_arm调用tdt.train（../2611-moe-topk-vs-dense-same-active-macs-13m/run.py:418–423）；当前../../../../../train_depth_ar.py:305–315仅以model损失及默认关闭的重建项反传，没有MoE路由辅助项。**此为源码路径观察及数学结论，不是本机torch自动微分实跑结论。** ../../../../../train_depth_ar.py哈希单列audit.json；旧绑定未包含它，故它仅证明当前共享训练实现，不冒充已验证其历史字节身份。

### 2.3 现有预检的反证与边界

`../2611-moe-topk-vs-dense-same-active-macs-13m/preflight.json::liveness.router_grad_abs_sum`仅 **0.000002**，router_alive却为true。../2611-moe-topk-vs-dense-same-active-macs-13m/run.py:319–324将所有层router梯度绝对和相加，只要求rgrad>0；该数涉及12,288个router参数，按展示总和除以参数数仅约1.63e-10的平均绝对梯度（总和已舍入到六位小数，只能作量级参考）；无逐元素分布/专家梯度对照，不能据此证明有效更新。不要拿全模型梯度范数当可比router梯度。

精确数学为零，而浮点自动微分计算p/p的两项可能抵消不完全；因此上述微小非零**与数值残差相容**，不能充当有效路由训练的证明。但本次没有Torch/旧权重，**不能确证该2e-6全由舍入造成，更不能声称旧router权重逐位没变**。共享训练器用AdamW（../../../../../train_depth_ar.py:209），权重衰减可能改变参数，Adam的归一化也可能放大微小残差；训练用bf16 autocast（295–296），低精度的量级和实际累计效应尚未测。均匀权重缩放本身不必改变argmax，非均匀残差则可能改变。需要实际微型更新实验来分解，不能将这些更新直接称为有效任务学习。

此外，上游表示x在训练中变化，即使W固定，argmax(Wx)也会变化。因此旧[2611分析](../2611-moe-topk-vs-dense-same-active-macs-13m/analysis.md) §7“使用率随层偏离均匀 ⇒ 路由确实在训练”不成立；它最多证明路由在执行选择。E=1前向恒等、分组与朴素前向等价、全模型梯度健康都不检查router有效任务梯度，故不支持“实现问题已排除”的强表述。此报告不改旧判词或旧绑定代码。

### 2.4 已执行的纯CPU局部反例

audit.py固定logits=[1.2,-0.4,0.1,0.3]、各专家标量输出=[2,-1,0.5,3]、平方误差目标0.7。以epsilon=1e-2/1e-4/1e-6逐logit中央差分：归一top-1的四维梯度三组全为0；不归一对照在epsilon=1e-6时约为[0.32991617,-0.07075990,-0.11666334,-0.14249293]。这排除了有限差分脚本对所有设计都恒报0的简单错误，验证局部推导；**不是旧模型性能实验，也不是PyTorch反传复现**。离散选择边界处函数可跳变，不在局部梯度证明范围内，普通自动微分也不会自动生成跨边界搜索。

## 3 曝光再分析：可见但不能识别欠训练原因

终评每层累计20×16×512=163,840个前向位置；质量损失每序列只有511个预测位置，二者不混计。实际计数位于`../2611-moe-topk-vs-dense-same-active-macs-13m/results.json::arm_table.*.routing.per_layer`；不是训练累计曝光。

有效专家数用1/Σp²（完全均匀为E、集中一个为1）：

| 臂 | 命中原坍缩线的层 | 最坏有效专家数及层 | 最小逐层专家计数 |
|---|---|---|---|
| E4-s0 | 0,1,2,3 | 2.2869（层1） | 204 |
| E8-s0 | 0 | 2.1216（层0） | 5 |
| E4-s1 | 0,1,2 | 1.4085（层1） | 393 |
| E8-s1 | 1 | 2.6175（层1） | 10 |

终点评测说明部分专家几乎未被使用，但**不能把163,840位置按比例直接乘6000步当训练专家token数**。不同层同号专家不是共享参数，跨层池化“所有专家都有使用”不能证明每层有效容量。最小计数5来自E8-s0，旧正文突出10并不穷尽所有逐层近闲置案例。

本地2611无runs目录，无train_log.jsonl；results.json只有每臂同一终点评测的20批bpc、非逐checkpoint曲线。train_arms.out是臂级驱动/收尾记录，不含学习轨迹。因此没有足以估计末段斜率/拟合欠训练曲线的本地数据。**缺产物不等于没做过训练，也不等于训练已收敛或未收敛。**

## 4 对可比质量输入的复核

同seed/同20批窗口、同98,304,000训练token、同主干，bpc为每字符比特数（低好）。复算Δ=对照−实验：E4 -0.010574/-0.0018625，E8 -0.0228045/-0.013146；保留原0.014带与两seed规则，仍无主判正增益，不因此推翻旧终点数字。

新增直接以逐批配对而非两个展示均值相减计算“dense-B0−等参数加宽dense”：+0.007488/+0.014866，批级标准误0.001955/0.002285。一个seed带内、一个越正带，按原两seed规则仍不能给稳定质量排序。这反对“负载不均是所有缩放收益不足的唯一原因”，但**不排除它对MoE gap有贡献**；加宽稠密每token FFN算力为4倍，不能用其相对MoE的优势分离纯路由效应。批级标准误不能替代跨seed变异。

## 5 建议下一步与否证条件

**优先级建议（Manager决策）：先做极小的路由梯度可识别性实验，再选择长训/均衡。** 不申请大GPU；当前环境缺torch，最小新增需求是可用现有torch环境运行CPU模块微测，不需要训练数据或旧权重。不要安装包或修改旧绑定代码。

建议新契约固定同输入、同专家权重、同router初值，比较归一top1、未归一top1与显式冻结router。分别在fp32（可选fp64）及与旧环境相符的bf16路径检查：任务梯度对router与专家的绝对和/最大值、router权重更新范数、扣除权重衰减后的更新、路由选择变化率；同时固定上游与放开上游以免将表示漂移误记成router学习。关闭weight_decay的小步SGD用于隔离任务梯度，再用旧AdamW作实际更新敏感性对照。若归一top1存在超越数值残差、可重复且与任务方向一致的直接梯度，应首先寻找本审计遗漏的路径，从而推翻/修正局部实现解释。若仅残差/衰减而无有效直接任务梯度，则需明确新实验究竟测试固定随机投影分区，还是增加保留有效梯度的门控方案。

不能直接宣称“改成不归一一定改善质量”：它同时改变FFN输出尺度，需预登记尺度对照。top2、辅助均衡、直通梯度等是不同机制，不能在旧实验里静默替换，也不能用均衡改善来证明原本任务路由已正常。

置信度：源码匹配、top1归一的局部数学退化、终评配对数和曝光统计高；旧torch残差的实际来源/训练影响未知；对修正后质量会否提升没有实验证据。
