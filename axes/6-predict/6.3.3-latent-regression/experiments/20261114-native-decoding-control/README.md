# 冻结原生AR：贪心与温度1祖先采样

人话摘要：父pilot的原生AR会循环，但这还不能区分贪心选择落入高概率模式与条件分布本身近乎坍缩。本实验不改teacher、窗口或训练：先逐token复现父pilot全部原生贪心续写，只有完全一致后才运行温度1逐步祖先采样。观察重复、条件熵和概率集中度，完整样本交独立reviewer阅读；不把随机性、真实续写匹配或自评分数当开放语言质量。

## 唯一干预与父输入

使用父实验20261113-position-alignment-pilot的已保存teacher，文件hash、tensor内容hash、raw SHA、config及父评测结果SHA在本目录config.json固定。只读既有backend.hidden与T1读出，不加载/调用未来头，不训练、不改变路径，不加温度网格、top-k/top-p或重复惩罚。

16个固定prompt沿用验证区间起点90000000、stride256、长度64，每项生成192个byte。所有路径统一最近128 token、局部位置重置，原生T1(H_i)@E.T预测下一位置。新贪心选择须先与父评测每一项native_ar完整192 token逐位相同；任一不同时先保存位置、预期/实际token与失败，停止而不运行采样臂。省去父仪器未使用的未来头计算不改变native数学路径；若实际数值/接线仍改变流，保真硬门会抓住，不能降低要求掩盖。

采样只改变token选择：相同原生logits在CPU用稳定double softmax，温度严格1，用标准库PRNG的均匀数作逆CDF选择，再将选中byte追加。每个(prompt,seed)有独立、预定且记录的随机流；四个基础seed为202611140..202611143，实际seed=基础seed+1000×prompt_index。贪心取原生logits首个最大值，不消费随机数。第一个共同前缀的分布hash须一致，后续前缀分叉是选择干预的后果，不能声称整段一直是相同条件。

## 预定观测与统计单位

主指标为生成4-gram重复比例，另报最长同byte段、distinct-2、逐步条件熵、top1概率和top5质量。每一步记录实际seed、均匀数、被选token概率、log概率、top1 token/概率、熵和分布hash，保留全部生成byte。高条件熵或重复减少都不能单独证明语言健康：均匀噪声也少重复；熵还依赖已经生成的历史。

先对每prompt的四个采样seed平均重复率，再与该prompt的贪心作差（采样减贪心），最后对16个prompt作2000次聚类bootstrap，随机种子20261114。CI只描述固定teacher、这些prompt和采样seed，不代表训练种子总体；不设有利结果阈值，不套旧0.014带，不把含0写成等效。逐seed/逐prompt数据全部保留，不能把64条样本当64个独立prompt。

真实续写逐位置匹配、被选流在teacher自身条件分布下的NLL只描述选择策略；采样本来就会选较低概率token，所以自评NLL升高不构成语言质量下降。完整生成样本按预定盲化顺序存为raw.txt，键表单独存，独立reviewer可在不向用户索要评分的情况下看全部样本；没有外部量表或开放质量通过承诺。

## 运行门、预算与失败

源/协议先经定点测试及fresh审阅，root用真实时间绑定并单独本地提交，再给当前版本approval与GPU信号。run.py同时核source绑定、当前approval、父输入hash及同进程GPU锁。CPU线程1/worker0，float32模型/eager、无梯度、teacher参数全部冻结；前后内容hash及checkpoint文件hash均保持。复用已接受的父StageLifecycle，但新ledger上限为300秒，含准备；失败/同步异常也结算，单个阻塞CUDA调用不具Python级精确硬实时保证，保守预留不允许免费重试。

GPU最多5分钟，仅一次固定对照，无第二teacher、头训练或自动重试。预算中途失败保留partial/error和原异常，不能删prompt/seed或改规则宣布完整。若完整，报告只能支持“在此冻结模型下选择策略对循环/分布行为的影响”，不能判latent机制、长期记忆或整个架构成功/失败。

## 预登记与产物

最小绑定文件为 `README.md`、`config.json`、`native_decoding.py`、`run.py`、`test_native_decoding.py`、`.gitattributes`。本阶段尚未生成 `prereg_binding.json`，由root在真实绑定时产出；root仅提交明确新文件，不碰父十绑定源码。依赖的父backend/interface/scoring/lifecycle、共享模型/config、锁入口均以实际hash冻结在config中，不声称本次重新提交了它们。

本阶段尚未生成 `evidence/run-01/results.json`，运行后由真实模型入口产出。

本阶段尚未生成 `evidence/run-01/resources.json`，运行后记录资源账。

本阶段尚未生成 `evidence/run-01/complete-samples.raw.txt`，运行后保存完整样本。

本阶段尚未生成 `evidence/run-01/samples-key.json`，运行后保存样本盲化键表。

数据与checkpoint不复制入库。当前首次交付只执行标准库测试，无GPU。实际命令在本轮decoding交接目录，`run.py`没有免绑定/免锁入口。
