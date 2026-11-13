# 新张量后端与分阶段执行契约

人话摘要：新增backend.py、train_backend.py及test_backend.py，真实训练/评测调用已接受的interface与scoring。当前尚未运行张量测试或CUDA；语法核验不能替代数值、梯度、性能和模型结果验收。第一阶段接受快照保存在恢复目录prediction/protocol-accepted-snapshot.json，本页及后端需另行fresh审阅。

## 具体模型与口径

复用PathLM的Embedding、cap_norm、固定顺序Block和TransformHead，不改共享文件，不调用其自动附带confidence损失的总forward。teacher实际损失是裸E/self CE与原生T1/next CE的等权和；vocab256全部是原始byte，255也是正常数据，本路径不启用mask/腐蚀。float32、eager、dropout0、CPU线程1、worker0。

主Agent已同意所有测量使用最近128 token并将局部位置重置为0..127，避免prompt64+生成192越过有限学习位置表。interface仍记录全局位置i、目标i+offset与真实追加槽。这个有限上下文任务不评价长期上下文能力。teacher-forced测试在T128的因果输入上计算，原生next有127个真实标签；两个未来头统一使用源行0..124共125行，未来目标分别为2..126和3..127。每批8条时，头训练有效源位置为1000、CE标签2000、MSE标量为2000×d；实际按每步统计，不把输入1024位置当1024有效源行。

排尾产生明确的训练/部署位置暴露差异：头只在局部行0..124受监督，而滚动生成常读取局部尾行127。所有两槽对照共用同一head快照，因此比较仍测指定接线替换；native可能更强、源行暴露不足、未来跨度和生成历史分叉都不能被这组对照单独定因。不会把CE或生成差唯一归因成位置平移。

当前interface要求每次返回完整三输出池，所以instrumented native_ar也计算未使用的未来头；它的token流仍是原生AR贪心，记录的trunk_calls/完整pool是仪器成本。**未测仅运行native的自然AR吞吐/完整成本**，不把此实现中的仪器额外工作当普通AR固有成本，更不据轮数报加速。

## 训练、冻结与模型身份

train_backend分smoke、teacher、head、evaluate四阶段，每阶段单独进程/持锁。smoke新初始化teacher做20步并检查冻结后的头梯度，不保存为正式teacher；正式teacher从相同初始化重新训练。teacher保存后冻结所有参数及E，head训练用no_grad teacher H；head的CE与MSE均使用同一源行i，teacher目标是H_(i+j+2)，未来信息不传给TensorPool部署。保存/加载state_dict与内容hash、冻结前后hash均有具体门。模型权重只放忽略的.tmp资产路径，结果新建且拒绝覆盖。

两个头种子复用同一训练采样流；每个step记录原raw offset，不预提取大特征缓存。训练原始数据90M字节计频率，heldout目标的native CE与该频率CE比较作为弱teacher门。只作有限任务诊断；开放质量仍无独立盲评。生成回打分明确是相关scorer诊断。统计先按prompt聚合再bootstrap，不把每个位置当独立训练种子。

总GPU上限1200秒，全部阶段含冒烟共享同一个ledger；每阶段必须由环境owner提供的同进程GPU锁入口启动，代码验证holder_pid。锁间隔由主Agent/调度者保证至少60秒，入口不自己无界等待。teacher保留后续360秒、head保留后续180秒的预算；到保留线提前收束实际步数并保存，标steps_truncated，不改判据。evaluate硬到预算即停并保存partial/error，不能称完整。第二头种子在首种子evaluate完整之前硬拒绝。资源账与科学读数分开。

## 开跑前硬门与命令形态

只有语法检查不允许训练。协议已独立接受；后端fresh与环境独立接受后，主Agent写明确的execution approval（protocol_accepted/backend_accepted/environment_accepted三项true、gpu_wall_budget_minutes=20、code_sha256含下列十文件的当前hash）。approval只确认已审版本，不能代替预登记。

绑定清单必须覆盖README.md、config.json、BACKEND.md、backend.py、train_backend.py、interface.py、scoring.py、test_backend.py、stage_lifecycle.py、test_lifecycle.py；使用既有prereg_bind按真实当前时间绑定，不伪造历史commit。本入口只核实时hash/时区时间，**不自称提供仓库commit定序验收**，入库/提交纪律由主Agent执行，未经相应证据不写预登记完整通过。新模型正式数据输出必须晚于真实绑定。

正式命令形态为：隔离GPU Python运行环境gpu_lock.py，再传本目录train_backend.py，指定--stage、--approval、--asset-root、--out、--ledger，head/evaluate还指定--seed。不要在外层再持另一把锁。smoke→teacher→head0→evaluate0后才考虑head1/evaluate1，分段释放锁并留礼让窗口；每个out必须不同。entry没有--no-lock或免绑定开关。

模型读数经共享run_provenance.write_results写入。实际源hash全表另记used_code_sha256，避免工具自动code_hashes覆盖；out_dir指定忽略资产，使工具不会把静态run.py误称实际训练入口。HEAD与dirty及源码/config/raw指纹同时记，HEAD单独不代表本次代码。环境torch版本、device、dtype、峰值和阶段耗时记资源账。

本轮仅新增后端及定点测试，未执行模型。语法检查和实际tensor测试/后置审阅是不同接受层；若环境可用，先在CPU用test_backend验证因果、训练梯度、冻结隔离、tensor MSE源行、存取一致、滑窗全局位置与真实分母，再由fresh审阅后持锁CUDA冒烟。

## 异常生命周期窄修

首轮后端静态FAIL指出，CUDA准备发生在结算try之前，且finally先同步可能吞掉预算结算。现在从tensor导入之前进入纯标准库StageLifecycle；最小CPU payload提前存在，关闭、同步、属性查询各自隔离，原始异常及其traceback优先保留，清理错误另记。失败记录不依赖健康CUDA或provenance导入，准备失败仍写failure.json及资源账。

开始前先原子预留ledger全部剩余预算，正常退出或可处理失败后按单调时钟实际消耗结算；进程硬退出或最终ledger写失败保留耗尽的预留，后续重试不能拿旧余额。真实测得超限不截成1200伪造未超限，而是保留实际消耗、标阶段失败、余额归零并拒绝后续阶段。单个阻塞CUDA调用不能由Python保证精确秒级强停，这一物理限制不靠隐藏失败耗时规避。外层GPU锁仍由既有wrapper的with释放，本模块从不取放另一把锁。

10项标准库故障注入测试已独立于torch实现；它们不替代尚未执行的10项张量测试。原科学训练/测量body经AST逐节点与FAIL前像相等；这次仅修控制流、绑定覆盖及异常结算证据。
