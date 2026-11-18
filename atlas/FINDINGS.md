# 结论导航与纠正记录

这里只定位结论，不复制读数、不另持有研究状态。全部研究见[研究地图](research-map.md)，逐项当前结论以[地图](research-map.md)所链接的事实源为准。

## 可以保留的有界认识

| 认识 | 权威入口 | 限制 |
|---|---|---|
| 固定预算循环可用参数存储换计算，但未赢过已测同算力独立深层 | [循环](../axes/2-depth/2.1.3-repeating/project.yaml) | 不否证一般测试时精化，也未区分容量和优化 |
| 早退的绝对浅层质量与相对末层一致率不同 | [多出口读出](../axes/3-width/3.2.2-per-exit-readout/project.yaml) | 不能合成早退普遍有害 |
| 冻结主干的草稿头可保持原生读出质量 | [多位置预测](../axes/6-predict/6.2-speculative-decoding/project.yaml) | 不表示计算免费；多候选接受收益带额外工作 |
| 同参数化的latent匹配监督可改善局部命中/接受 | [未来表征](../axes/6-predict/6.3.3-latent-regression/project.yaml) | 旧直接生成错接不能给正确路径下失败判词 |
| 一次填空与去噪有局部条件CE数据 | [填空](../axes/6-predict/6.3.2-pad-fill/project.yaml)、[去噪](../axes/6-predict/6.3.1-diffusion/project.yaml) | 不等信息集CE不是生成似然，轨迹均值不是NELBO |
| 退出KV填充与提交规则影响局部结果 | [填充](../axes/6-predict/6.4-training-fill/project.yaml) | 同权重峰值差不识别OOD原因；投影需计d²工作 |
| 显式状态有短片段来源敏感度信号 | [记忆](../axes/1-time/1.1.4.1-explicit-memory/project.yaml) | 未交付多次调用承接、真删前缀及长期可靠性 |
| 低位格式和潜维可以给出数值/解析预算比较 | [KV量化](../axes/5-quant/5.1-kv-quant/project.yaml)、[低秩](../axes/5-quant/5.4-low-rank/project.yaml) | 假量化往返不等于打包缓存/低位执行或峰值收益 |
| 固定候选代理包络能复算 | [选择器](../axes/9-backlog/9.1-selector-scheduling/project.yaml) | 校准与代理最优不等于生成质量的同预算优胜 |

## 已被纠正的强解释

| 旧读法 | 当前替代 | 定位 |
|---|---|---|
| 主干一动必付税、旁路免费 | 特定实现的质量观测，不是跨架构定理；原生质量、参数与计算分报 | [经验条目](playbook.md) |
| 未检出差异即无增益/等效 | 只表示当前判据未分辨；等效需要专门边界和证据 | [逐项地图](research-map.md) |
| 稀疏/跳层掩码已省执行 | 已执行全矩阵再mask时，解析非零工作不是实际执行 | [跳层](../axes/2-depth/2.1.2-skipping/project.yaml)、[通道](../axes/3-width/3.1.5-channel-sparsity/project.yaml) |
| 特定路由失败证明MoE无价值 | 有效任务路由前提未建立，保留旧终点、撤回普遍归因 | [专家](../axes/4-moe/4.1-sparse-experts/project.yaml) |
| 条件去噪误差否证扩散生成 | 指标/信息集/成本分母先对齐，不以旧误称NELBO下终判 | [去噪](../axes/6-predict/6.3.1-diffusion/project.yaml) |
| 有目录或审计通过就是能力通过 | 目录是定位，审计校正可采信范围，模型能力须有相应结果 | [研究地图](research-map.md) |

原长索引及旧读数叙述完整保存在[整合前像](../.scratch/2026-11-13-deep-audit/integration/before-atlas.json)，不再作当前结论。新审计不删除旧负结果，也不保证修复后会成功。
