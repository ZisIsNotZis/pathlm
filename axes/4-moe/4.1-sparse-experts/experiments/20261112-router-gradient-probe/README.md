# 实际旧MoE类的直接任务梯度与数值残差微测契约（待审查绑定）

## 人话目标

先确认旧的专家选择器是否真能从任务损失获得有效学习信号，再决定值不值得继续长训。不是验证“MoE改善质量”，不使用语言模型训练数据，也不修改旧代码或旧绑定。本轮仅准备代码；Manager审查、绑定本目录三文件并通知可用CPU Torch后，才允许运行。

## 问题与可推翻解释

旧2611实验的top-1选中概率被再次归一到1；精确实数运算下直接任务梯度局部为0，旧preflight却用极小非零判活。本实验区分：①有效直接梯度；②浮点抵消残差；③优化器放大残差/权重衰减；④不依赖router学习、仅上游表示变动导致的选择变化。本轮固定上游，直接研究①–③，不对④实际幅度下结论。

若在不翻转专家选择的局部，归一top1在fp64下有可重复、与中央有限差分一致且随目标方向改变的明显直接梯度，应撤回“只有抵消残差”的推测并排查遗漏路径。若只有很小的非零自动微分值而有限差分为0，不能据此判有效学习。更不能从合成任务导出语言模型质量结论。

## 来源、加载方式与可比输入

- 原始类：`../2611-moe-topk-vs-dense-same-active-macs-13m/run.py::TopKMoEFFN`。
- 原文件SHA256固定为`7cf7c70218cc3d5bc52b6300019e92dded71a4089a2a06b565f60b727f9ddc0c`。启动即核对，不符拒绝。
- AST定位唯一类定义，原样编译该节点，仅注入torch/nn命名空间；不执行旧文件级训练导入、不手写替代forward。记录原文件hash、类原文hash、类AST hash及行号。
- 使用微型FFN（B2×T8×d8，隐藏宽16），专家数4/8、seed0/1/2。此形状是梯度结构微测，不冒充旧13M完整模型。
- 同一E/seed从完全相同的初始state复制；合成输入和两组独立目标同源可复算。固定输入与专家参数；专家保留梯度用于正对照，但优化器只接收router参数，断言专家权重位级未变化。
- dtype：fp64主数学诊断，fp32精度敏感性，CPU bf16 autocast单列。CPU bf16不是旧CUDA环境复现。每个E/seed先对实际旧类renorm臂、target_a执行完整CPU bf16 forward/backward能力预检；仅精确匹配本契约指定的index_add Float/BFloat16 RuntimeError时登记该E/seed CPU bf16整组不支持，记录probe条件和跳过的臂/目标。其它错误失败，不扩大捕获范围。

## 对照臂与尺度混杂控制

1. `renorm`：旧归一top1。
2. `raw`：同旧类renorm=False，直接乘选中概率；其输出变小，这是已知尺度混杂，不从它更好下降宣称质量改善。
3. `raw_scale_matched`：同未归一类，但在模块外乘**初始选中概率倒数的detach固定张量**。fp64下初始输出与renorm逐元素对齐；该张量在所有差分扰动和更新中保持固定，不把它放回计算图。它不是新训练方案，仅用于剥离起点输出尺度对局部梯度比较的影响。bf16对齐可能受舍入影响，原始输出范数/hash均披露。
4. `frozen`：旧归一top1，router.requires_grad=False；作为无任务梯度/无优化更新对照。专家仍算梯度但固定。

两个目标均用同合成输入，模块输出对目标的均方误差为任务损失。它是经过真实旧类计算图的简单可微监督，不是语言模型CE指标，也不测试容量兑现。

## 执行与记录

每个E/seed/dtype/臂/目标：

- 启动梯度：router与专家abs_sum、max_abs、L2、参数数；输出范数、loss、输入/目标/初始state/校准张量/hash。
- 局部差分：固定随机方向以及非零自动微分的负梯度单位方向，epsilon=1e-4/1e-5/1e-6。分别记中央差分、梯度投影、相对差、正负方向loss及选择翻转数；两侧选择不变才可作局部一致性判断。小于损失数值分辨率时记为不可辨，不强判无效。
- 两个优化器均从同一初始state重启，3步，仅更新router：SGD lr=0.001/WD=0主隔离；AdamW lr=0.001/WD=0.01为旧配置敏感性。不声称3步可以复现旧长训。
- 每步记梯度、loss前后、router delta、delta减去纯衰减基线、选择相对初始翻转数。AdamW残差放大与权重衰减分开读；纯衰减基线是每步当前权重的-lr×wd×W，None梯度时整步不更新。
- 两个目标之间的梯度方向相似度、大小与散布用于判断目标敏感性；微小残差即使随目标变化，也不足以证明有效直接梯度。
- 输入和源码hash、torch/python/平台版本、CPU设备及线程数写results.json；无CUDA调用。

## 预登记判读线与不允许的结论

fp64的router max_abs≤1e-10、fp32≤1e-6仅标记“近零候选”，不是跨形状通用零判据；CPU bf16不设绝对有效线。正对照的局部方向导数绝对值需>1e-7才可用来检验相对误差；在无选择翻转的fp64条件下，有限差分与自动微分相对误差≤1%视为局部一致。**必须同时呈现原始数、epsilon依赖、专家梯度对照和实际下降，不能把任一阈值独立当最终判词。**

归一臂若仅有近零自动微分、差分看不见，结论是“在本探针分辨率下未测得有效直接梯度”；不能宣称旧router绝无更新。AdamW导致较大更新不等于学到正确路由，须看更新后loss及目标方向。比较不是下游质量实验，任何结果都不能直接推出应采用哪个新门控。

## 测试与停止条件

按Manager限定，仅写README.md/config.json/run.py；测试内置run.py，绑定后执行而非新增第四个文件。测试检查：校准后fp64输出对齐；未归一校准臂路由梯度非零；E1前向与唯一专家位级恒等；冻结router经AdamW不更新；所有条件专家固定。

准备阶段只做AST语法检查，不运行torch、self_tests或新读数。运行入口强制require本目录有效新prereg_binding，三份文件都须绑定，不接受unbound；拒绝覆盖已有results.json。旧绑定不变。

Manager审查后可绑定：

```powershell
<python> tools/prereg_bind.py axes/4-moe/4.1-sparse-experts/experiments/20261112-router-gradient-probe --contract README.md config.json run.py
```

Manager授权并给出已有Torch解释器后：

```powershell
<torch-python> -X utf8 axes/4-moe/4.1-sparse-experts/experiments/20261112-router-gradient-probe/run.py --run
```

预计CPU分钟级，出现源码/契约hash变化、核心自检失败、非有限数值即报错，不尝试更换实现以追求预期结果。若发现契约/代码问题，先报告Manager；未经重审绑定不修改后重跑。

## 当前资源硬边界与矩阵主次

用户已硬暂停所有本地GPU训练、推理、基准及验证，直到用户明确重授权；本包只有小型CPU局部微测许可，不预约/排队GPU、不自动重试、不以CPU大型训练替代。当前仅契约准备；审查提交及绑定前不运行任何新读数。

完整矩阵为2种E×3个seed×3种dtype×4臂×2目标=144条件（CPU bf16不支持时单列缺失）。主比较是fp64下renorm与raw_scale_matched的局部任务梯度、有限差分以及SGD WD0更新；fp32、CPU bf16、未校准raw、AdamW是精度/尺度/优化器敏感性；frozen为零更新对照。所有条件都是同一个微型CPU模块，不是144次模型训练。

入口在导入torch及自测之前拒绝已有results.json。读数先经json.dumps(allow_nan=False)拒绝非有限值，再由工级tools.run_provenance.write_results(...,source=__file__)落盘；除writer提供的code_hashes外，独立保留input_source_hashes（原源码、原类原文/AST）和contract_hashes（三文件含README），避免writer覆盖来源字段。

## 首次失败后的最小修订（新读数前重新绑定）

首次执行的完整失败证据在failure-attempt-1.md与failure-attempt-1.txt；退出码1，wall约7.27秒，无results，部分条件内存计算未保存，不作为数值证据。原契约commit为7c0fdcb92da0c61bdd6475f113598534882763c8。

能力预检从linear-only替换为完整原类forward/backward，仅CPU bf16路径允许精确匹配以下RuntimeError：

```text
index_add_(): self (Float) and source (BFloat16) must have the same scalar type
```

不修改旧类、不自动cast、不改变FP64/FP32主矩阵、不扩大至CUDA结论。其它异常继续失败。对每个E/seed一次能力预检命中该精确错误时，全部8个CPU bf16臂×目标条件登记为unsupported；这不宣称已逐一执行这些被跳过条件。修订不恢复或填充首次失败的任何数值。修订经Manager审查、重新绑定及独立提交，并取得新的一次CPU运行授权后才能执行。
