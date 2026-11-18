# GPU恢复与首项模型试验交付

人话摘要：隔离GPU环境已恢复，首套未来头训练与配对评测已完整执行并由独立复核接受。指定目标预测得到局部改善，开放生成仍退化；这份交付不宣布latent机制胜负。所有本轮模型作业已结束、GPU锁释放，没有其他训练队列。

## 当前权威与运行入口

- 资源授权与下一阶段入口：仓库docs/plan.md；GPU可用授权继续有效，CPU负载限制保留。
- 运行环境：environment/REPORT.md与ENVIRONMENT-REVIEW.md；GPU解释器位于本目录venv310-cu128/Scripts/python.exe，原CPU审计环境未变。
- 科学结果：课题20261113-position-alignment-pilot/analysis.md、pilot-summary.json及project.yaml；独立接受见PILOT-REVIEW.md。
- 下一最小研究问题：atlas/triage.md首项，先隔离原生AR生成健康与尾部训练暴露，保留同空间精化/滚动记忆等其余研究主线。
- 权重只在.tmp/pathlm-assets/pilot-20261113-01/，原始语料在.tmp/enwik8；均未入库。

## 证据与提交先后

事前源码及真实绑定先单独提交（fd6c20ea），模型运行后才提交48份小型读数与支持快照（9232a571）；历史复核快照随后仅改为raw.txt证据类型（48a7ee3a）。Git对象逐字相同，原Markdown路径仍在前次提交可追溯。未发布/推送；其他既有工作区审计修改保留，没有混入这些实验提交。

ROOT-COMMIT-VERIFICATION、ROOT-RESULTS-COMMIT-VERIFICATION记录分别核对十契约/绑定、48份提交blob与磁盘相同，所有大资产排除。原始报告快照保留其原上下文，当前字段指向raw文本证据。

## 验收范围

科学、CPU张量门、环境、后端、入库/复现清单、方向作用域均有分别的独立接受；工具改动没有回写模型/绑定/原始读数。FINAL-CHECKS.json明确合并未变五门与最后树/引用门的实际输出，不将旧失败、超时或多次测试相加抹除。末次树/引用门退出0，其他五门按其原输出复用。

未重新跑共享全量测试、旧13M权重或全部旧run；本轮新小模型与旧13M数值不横比。训练频率CE门和原生AR生成退化门分别解释，续写匹配、自家回打分和重复描述都不冒充独立开放质量。模型数值、统计单位与限制以研究层分析为准。
