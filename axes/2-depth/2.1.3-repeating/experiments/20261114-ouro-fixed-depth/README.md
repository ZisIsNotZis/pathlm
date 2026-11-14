# Ouro同权重固定循环的质量、逐例风险与实际成本

人话摘要：本实验把已训练的同一个Ouro模型分别运行1、2、4次共享层，检验额外计算是否改善预测、哪些样例会受损、实际需要多少工作。先证明事后选第一出口与真正只算一次输出相同而工作不同，再报告质量曲线。这里没有新训练，也不将同维度、共享权重或平均损失下降当作同语义空间与任意跳层无伤的证明。

## 目标和继承

本项属于循环深度研究，当前事实仍归`../../project.yaml`。此前小字节循环与稠密模型是在有限训练预算上的不同对手；本实验使用开放成熟权重，回答**同模型测试时固定循环干预**，不与旧模型横比架构优劣。来源、兼容环境与原版短前向证据见仓库根下的`.scratch/2026-11-14-project-completion/ouro-runtime/REPORT.md`和`FINAL-EVIDENCE.json`。

作者资产固定ByteDance/Ouro-1.4B revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，所有资产SHA与runtime manifest相同。解释器为`.tmp/ouro-venv310-cu128/Scripts/python.exe`。原作者源/缓存只读，直接导入已经核过的本地作者类；没有复制修改作者forward、动态退出、shuffle、量化、offload或训练。

## 干预与守恒

- 只变`config.total_ut_steps`与模型构造时保留的`model.model.total_ut_steps`，末出口显式选`depth-1`。同权重、tokenizer、位置、信息、bf16、eager、batch1、无梯度、无cache。
- 正式质量都完整前缀重算，避免异构缓存引入第二因素。底座短cache门不代替动态停止研究，也不在本实验宣称已部署增量加速。
- 首门使用DEV文本的相同32token：原4循环选`exit_at_step=0`对真正1循环末出口，logits要求逐位相等、argmax一致；hooks必须分别96与24。若不等立即保存失败并停，不放宽成质量改善，也不修改原算法强凑等价。
- 权重和五份普通资产在运行前按官方已登记SHA核一次；模型eval、参数requires_grad关闭、inference_mode，不创建优化器。结果记录原权重来源hash与源码hash，不用dirty HEAD代替实际源码身份。

## 固定数据与开发/测试隔离

真实文本：公开enwik8原始文件的DEV从字节95,000,000起取8段，TEST从97,000,000起取16段，间隔4096B、每段读取2048B。UTF-8替换式解码后用固定tokenizer取129token，计前128位置对后128真实token的NLL（负对数似然，单位nats/token，越低越好）。每段保存读取字节SHA、offset与完整token IDs。DEV与TEST原始区间不相交；这是本地模型内干预的保留段，**不宣称未被模型预训练见过**，不叫新外部分布或bpc。

随机事实：DEV固定seed771001，16个有答案、8个缺失；TEST固定seed992003，32个有答案、16个缺失。每case用5个随机六位tag名，4条tag→颜色记录，query为记录中一个tag或第5个缺失tag。事实顺序随机；有答案按red/blue/green/gold轮转，标签严格均衡；不同split提示不得重合。提示明确缺失时回答unknown，末尾`Answer:`，五答案的空格前缀必须各为一个不同token，否则协议失败，不静默只评分多token答案的首字。

模型可见提示不含真值标签、case是否缺失或其他split结果。输入带具体随机记录，排除世界知识直接记住颜色；该模板测短上下文读取，不等同开放语言能力或全推理任务。

## 健康门、选择与统计

完整DEV三深度先运行；原生4循环在有答案DEV上的准确率Wilson 95%区间下界，必须高于实际标签分布的多数类null。当前平衡4颜色null为1/4，**不是加上unknown就改成1/5**。未过门则保存DEV并停止TEST；只在DEV核模板/tokenizer/读出，修订需新协议版本，不能看TEST改样本或挑模板。

缺失case的unknown正确率、错误事实作答与确信单独描述，不作同一个健康成功门。错误确信预定义为缺失case闭集预测为某个事实颜色且该候选条件概率≥0.8，**只是此模板闭集诊断，不是校准质量门或开放幻觉率**。每case同时保存五候选原logits、全词表绝对概率、候选总概率、选中候选绝对概率、全词表最大概率及argmax ID；不能把极小总mass归一化放大后称模型绝对确信。0.5/0.8/0.95三预定条件阈值分别报告有答案与缺失case的风险/覆盖，无覆盖时风险为null。

最强固定深度仅指预定候选1/2/4内DEV平均文本NLL最低者，严格相同时选少循环；选定后TEST不再改规则。TEST三点及选定点均保留，不以TEST重选“最强”。固定模型内配对观察，不把预训种子当作已复现多个独立模型。

文本按独立读取段、事实按case配对，计算2−1、4−2、4−1的NLL差；每对bootstrap 2000次，固定seed20261114，报告均值和95%区间。额外循环让NLL下降为改善、上升为伤害，绝对差≤1e−6只作为数值平手描述，不是等效界；同时报告支持事实由对到错和由错到对的计数。Wilson只属于该case样本集合；不套旧0.014 bpc训练方差带，不由区间跨零证明无增益。

## 实际成本与计时

所有质量调用保存真实Block hooks、token数、PyTorch峰值allocated/reserved与同步前向墙钟；质量调用耗时只描述，不用不同长度或冷启动相比。

专用暖计时使用同一DEV固定64token输入。每深度2次预热后，6轮依次采用1/2/4的全部排列，每个深度在每个次序位置恰出现2次，单次前后CUDA同步；输出全部18次原始耗时、各深度中位/最小/最大和峰值。它是完整前缀无cache的warm microbenchmark，含完整词表读出和同步开销，不是增量decode tokens/s，不把Block调用数当完整FLOPs。不得用底座首次冷4轮的秒数与暖1轮比较。

## 授权、绑定与预算

首稿GPU0。只有底座独立接受、root真实绑定和源码提交、唯一authorization JSON到位后启动；本worker不自行抢卡。授权必须含allow_gpu=true、当前实验仓库相对路径、≤600秒max_seconds、真实source_commit和完整contract_sha256。runner核绑定文件与当前hash，并从真实Git提交读取每份事前blob比对。

绑定清单为README.md、config.json、run.py、study.py、test_study.py、.gitattributes、runtime-inputs.json。最后一份清单固定既有GpuLock、原资产manifest和冻结依赖文件的SHA，runner启动时再次核对；被绑定的资产manifest进一步锁定作者原源码和权重身份。运行用同进程既有GpuLock持锁；root外层监督须设硬600秒上限，runner每次前向前也查预算，超时保留部分结果、不得记complete。资产完整性核在取锁前，GPU预算从准备完成到运行结束记录，加载/预热/质量/计时不从账上删除。首次失败不自动重试、不扩训、不增加种子。

结果将写入尚未生成的`results.json`、`evidence/resolved-inputs.json`、`evidence/dev-stage.json`和进度；均保留源码hash和时序。准备阶段将先建立尚未生成、标记partial的`evidence/partial.json`。每个前向成本、等价门、暖计时、文本/事实单臂指标及完整case，在完成时立即追加到evidence/measurements.jsonl并flush/fsync；暖列表在第一条前已挂入结果，等价门、每条暖计时与完整配对case后原子刷新partial快照。记录的measurement_status=completed只表示该条完成，不能解释为全实验完成。快照的snapshot_status与payload.complete明确区分完整/部分；硬停不保证finally执行，至少已完成并flush的日志记录仍可独立恢复，最后未换行半条明确不算完成记录。

所有日志和快照操作都在CUDA同步前向计时区间之外，不计入单次暖延迟；它们仍计入整段GPU持锁墙钟和十分钟总账。普通预算异常的finally写汇总只是补充，不是唯一留证手段。再次运行同时拒绝覆盖已有results或partial/journal，变更或重试由root另定。需要完整曲线及后置fresh结果接受才收口，本协议本身不是项目完成。
