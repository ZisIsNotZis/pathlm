# 派发：成熟MDLM扩散基线的可执行入口

- **角色**：研究级CPU情报worker；向root交付入口，另由fresh复核，不自审。
- **目标**：成熟mask/diffusion基线的真实资产、依赖与采样接口可据此派runtime接线，并识别本项目能改变判断的最小实验。
- **范围**：仅本目录REPORT.md、assets-spec.json与少量原始元数据/源码captures；本文件记录派发。
- **排除**：不改现有科学源、atlas、共享引擎/环境或其他实验；不安装、不下载大权重、不模型/GPU，不把未核兼容性称已运行。
- **权威输入**：root本轮派发、用户mask/diffusion及迭代空间目标、既有预测轴证据边界；作者kuleshov-group/mdlm及官方HF kuleshov-group/mdlm-owt元数据/模型卡/源码。
- **交付物**：REPORT.md、固定身份的source captures与assets-spec.json；权重大小/SHA/许可、Windows依赖面、sampler接线、AR/SEDD条件与16GB最小判别。
- **验收**：revision/资产身份可复查；元数据和实际内容hash分清；采样/指标/可见信息/成本口径不偷换；已有贡献、独立增量和不适用范围明确，runtime可直接按接口派发；未经运行的能力标未验。
- **预算**：15分钟首窗，CPU1，GPU0；网络仅小元数据与源码。
- **停止条件**：可派发具体入口交付，或可操作真实资产/API边界；普通取舍交root，不问用户，不穷举文献。
- **证据**：本目录原始captures、REPORT与assets-spec；不提交/推送。
