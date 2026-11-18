# 冻结原生AR的选择规则诊断

人话摘要：同一冻结teacher、同一窗口和prompt下，新贪心流先完整逐token复现父pilot，再把唯一选择规则换成温度1祖先采样。生成4-gram循环重复大幅下降，说明父流的高重复对贪心选择非常敏感，不能仅凭贪心循环就说整个条件分布已坍缩。不过最长相同字节段均值反而更长，少重复、多样性或自评得分均不证明健康语言；完整样本仍需独立reader看，不把此普通解码对照称作新语言生成方法。

## 已执行的机制对照

没有训练、未来头、温度网格、top-k/top-p或重复惩罚。只复用父908,547参数byte teacher的原生T1读出；byte词表256，固定最近128 token并重置局部位置。16个固定prompt长度64，每条续写192个byte；父贪心3072个位置全部相同后，才产生四个预定seed×16提示共64条祖先续写。所有参数无梯度，teacher内容与checkpoint字节前后守恒。

这回答的是“父贪心循环是否也必然出现在标准概率生成中”，不是开放质量、latent回路稳定或训练扩展是否成功。后续历史分叉是选择干预的结果；初始共享前缀的分布hash在每个采样seed上均相同，不能把之后不同前缀的熵差解释成同条件的分布变化。

## 主指标与预定统计

每prompt先对四个采样seed平均4-gram重复比例，再减该prompt贪心值，最后按16个prompt聚类做2000次bootstrap。采样减贪心的差为-0.928240740741，95%区间[-0.9443617724867726, -0.9096395502645502]。该区间只描述固定teacher、固定16提示与四个随机seed，不代表训练种子总体、整个验证语料或开放质量，也没有套旧噪声带。

| 描述量 | greedy（16条） | ancestral T=1（64条） |
|---|---|---|
| repeat4_rate | 0.943452381 | 0.015211640 |
| distinct2_rate | 0.036976440 | 0.699280105 |
| max_identical_run | 1.250000000 | 4.953125000 |
| mean_entropy_nats | 2.531234045 | 2.576862080 |
| mean_top1_probability | 0.276325567 | 0.291404928 |
| mean_top5_mass | 0.646744948 | 0.642833774 |
| non_argmax_fraction | 0.000000000 | 0.713297526 |
| true_continuation_match_rate | 0.072591146 | 0.050130208 |
| self_nll_nats_per_byte | 1.442772502 | 2.582701307 |

repeat4_rate是重复4-gram比例；distinct2_rate是不同2-gram比例；max_identical_run是最长同byte段。4-gram重复从约94.35%到1.52%，但最长同byte段均值由1.25增至4.95，不能笼统写“所有重复都变好”。

条件熵均值为2.531/2.577 nats、top1概率均值为0.276/0.291；贪心访问前缀仍有相当非最大token质量。采样约71.33%位置选择非argmax，表明它实际探索了原分布的其他分支，而非只换seed标签。上述均值描述各自访问的前缀，不提供分布健康的通过阈值。

## 质量与完整样本边界

真实续写逐位置匹配从约7.26%到5.01%，单条参考续写不是所有合法文本；自家条件NLL从1.443升至2.583 nats/byte，采样会选择比argmax概率低的token，这种变化本身也不是质量损失。不能以较低重复判语言健康，也不能用匹配或NLL反向决定开放质量。

所有80条完整192-byte输出在[evidence/run-01/results.json](evidence/run-01/results.json)；独立reader先看[evidence/run-01/complete-samples.raw.txt](evidence/run-01/complete-samples.raw.txt)，再用[evidence/run-01/samples-key.json](evidence/run-01/samples-key.json)揭示策略/seed，必要时按offset只读本地raw恢复prompt。盲化文本不是原始prompt拷贝，异常UTF8字节以反斜杠保留可见性，原token始终在JSON。未请求用户评分，当前独立完整样本观察及结果复核仍待进行。

## 执行、守恒与来源

GPU账33.454秒（上限300秒），单阶段完整、无自动重试、cleanup错误为空。作业结束时同进程wrapper明确释放锁；后来其他获准GPU所有者不属于本实验。源提交HEAD实际为bcfcf2b0db46cc844f3f455dcd0ffedad82f724e，同时记录dirty与完整实际依赖hash，不能只凭HEAD代表整个工作区。

teacher内容hash仍为c5a3e04c3194464826777ed636a7964743216b02e9ff2df01eb43c90abe67db7；checkpoint文件hash仍为3dd77bae57ba3679399a37026aa411b450ebfbf95597f6f5b29ecdc3d7ab9c5a。模型、父原始结果、raw及旧绑定源码均未写入；没有新teacher或未来头权重。峰值仅为本次PyTorch已分配张量，详见resources，不能冒充整机显存或自然AR吞吐。

独立标准库复算检查完整token重复、PRNG每个uniform、被选概率/logp、初始共享分布hash、分母及prompt聚类端点，与原结果相同，未重跑模型。父贪心的selected logp使用double softmax，父原打分曾用float32，这不影响逐token硬门，不要求旧NLL字节同一。

## 结论与接续

父pilot“贪心原生AR循环”观测保留，但其生成退化不能笼统升级为冻结teacher所有概率生成都会同样循环。温度1显著减少特定4-gram循环，是解码混杂被隔离的局部诊断；不构成语言质量或latent机制通过。无需为此再做温度网格、重训或更多同样seed对照。后续架构判别应复用有正常生成能力证据的成熟基线，并保留单因素/训练部署暴露差异，而不是把这套小字节模型的贪心坏流当普遍否证。

支持源码快照在evidence/execution-support，仅作运行后来源固化；按 `evidence/execution-support/sources.json` 恢复原仓内位置后才可使用，不能在快照位置直接执行，也没有声称helpers事前已提交。完整结果待新fresh后置验收；旧pilot的有限PASS不提前覆盖本次新结果。
