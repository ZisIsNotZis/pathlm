# RMT滚动记忆的短健康与独立状态控制

人话摘要：这是已接受连续删除协议的第一执行阶段。先核同一RMT权重会不会短事实任务，再比较两段承接、清空状态与实际改变来源的控制。当前无模型结果，不是长程能力验收；GPU必须等完整权重校验、fresh实现接受、真实绑定与root单卡信号。

## 契约

- 模型/资产：config固定RMT revision与作者commit，环境来源是本轮memory-runtime/ASSET-SPEC.md；仅OPT导入适配，原forward/权重不改。实际依赖、权重manifest与原源码SHA随批准记录保存。
- 只变状态：同权重原始材料一次完整单段（短满上下文）；两个写入段后只保留50槽；每边界清空状态；配对改变实际来源后重摄入。各臂共享候选整串打分。无训练、量化、offload或额外检索。
- 第一阶段只访问16条开发流，每种无更新/合法更新/撤回/从未给出各4条；确认集32条保留不访问。确认集不靠「没被调用」而靠运行路径硬拒绝：`tasks.cohort("test", n)` 在未显式传 `unlock_confirmation=True` 时抛 PermissionError，只有确认阶段入口才传该参数。独立CPU评分进程持有fixture/真值并写详细结果，模型进程只接当前输入消息；不接gold/任务类型或完整fixture。每段的文本和token列表处理后立即删除，旧输入tensor/storage另有硬门。查询在state冻结后才向评分进程请求，clone后独立运行，不写回。模型进程只保留统计摘要与无原文遥测；详细token/logscore/事件gold留在评分进程及证据文件，不作为模型输入。
- 模型短满上下文可答正确率≥80%，且流级Wilson95%下界高于可答子集三种颜色的机会值1/3，才开始压缩控制。相对原协议的四候选25%门，此处明确收紧以免排除UNKNOWN后套错机会值；原80%门不变。不通过则终结为本任务适用性失败，不用长流失分否证记忆机制。UNKNOWN项单独报告，永远unknown不能通过可答门。
- 候选为red/blue/green/unknown，以实际tokenizer检查等token长度；使用显式prefix token与候选token拼接，保存精确token ids。候选不作为文字选项给模型；条件整串log概率、候选归一化概率、正确/错误/UNKNOWN分开。闭集错答/确信不等于开放幻觉。
- 开发阶段拒答候选阈值网格和10%经验错误目标在config冻结；从满足目标的阈值选覆盖最大者，无可行点就None。它仅用于后续确认，不从这16开发流提出确认性风险保证。
- 512为当前片段/完整打分输入上限，实际首任务远小于2048原生位置上限。超上限不能重置position冒充原生全历史参考。长流、同预算窗口/Pareto和真实文本阶段不在本次5分钟内自动展开，完整要求归已接受PROTOCOL。

## 真实状态门

rolling.Adapter在每次ingest复制输入state，forward结束仅保留softprompt的detach.clone.contiguous结果；核storage_offset=0、底层storage真字节等于自身numel字节、storage身份不同于原view。审计旧输入/输出/hidden/KV的弱tensor引用及StorageWeakRef，原storage仍存活立即失败，不能只看._base。按unique storage计字节，瞬时forward storage与边界state分列；设备峰值另记，不把向量字节叫全部显存。

小fake CPU测试有故意保留旧输入的反例、inference_mode切片、共享storage去重、原位污染查询的隔离、候选长度偏置拒绝、事件gold/毁源以及永远unknown反例。它们是接口验证，不是预训练RMT质量证据。原作者tiny接口等值另归工级底座，不能相互替代。

## 命令与绑定

纯准备（不导入Torch/模型）：`python run.py --prepare`。小张量测试：使用已存在RMT解释器运行 `python test_rolling.py`，CPU1线程，不加载大模型。

root完成独立实现审阅后，绑定清单必须包含本目录README.md、config.json、rolling.py、tasks.py、run.py、test_rolling.py、test_author_interface.py、.gitattributes；入口要求这些当前hash与prereg绑定、批准记录逐一一致。不要先跑后补绑；源码/绑定先独立提交，执行者不自行提交。runtime的opt_adapter.py、safe_loader.py、author-source-manifest.json、weight-manifest.json由root冻结hash进批准记录。

批准JSON须含experiment（本实验仓库相对路径）、gpu_wall_budget_seconds=300，implementation_accepted/runtime_accepted/assets_verified均为true，code_sha256和runtime_sha256映射。root按本仓现有方式在启动进程的GPU锁holder_pid写入实际PID；入口发现非同进程锁拒绝。执行命令为 `python run.py --approval <root批准文件> --out <本目录/evidence/新的目录>`。没有默认批准文件或自动重试。

CPU安全载入已核权重后，GPU预算从model.to(cuda)开始300秒，逐forward检查；root另控制总进程墙钟。超时/异常保留complete=false的部分行与原因，不冒充完整阶段。所有读数经tools.run_provenance写出，另登记适配器/任务/运行底座指纹。结果完整也只接受本短阶段；根据信号继续长流须新契约与预算。

## 实际状态

实现尚待fresh复核，原始大权重仍由独占工级owner下载校验。本worker未执行GPU/大模型；fake测试与原作者tiny随机模型接线测试均不能写成预训练RMT实测。协议来源为同研究目录protocols/20261114-online-retention/PROTOCOL.md及本轮memory/PROTOCOL-REVIEW.md。

CPU 侧当前证据（均为模型自测，不是真人验收，也不是预训练RMT读数）：

- 单元/接口测试 `test_rolling` 15 条全绿（含超时留 complete=false 与 error.type、健康门失败提前停且无长臂摘要、健康路径四臂真跑、donor 改摄入文本、确认集硬拒绝）；`test_author_interface` 原作者 tiny 模型单段调度/打分等值 1 条通过。
- 协议门 G1–G13 全 PASS（`.scratch/2026-11-18-rolling-prep/cpu-gates.py`，结果 cpu-gates-result.json）。其中 G6/G7 由「donor 从 streamed 文本 replace 派生」改为「同 seed 逐事件重建摄入文本」后转 PASS：absent 不再得到逐字节副本，updated 不再出现 `replacing X` 而 X 从未作为当前值。G10 由源码字符串检查改为行为拒绝检验后转 PASS。
- config 的 `test_streams_reserved_not_run` 现为硬锁语义，不只是声明。
