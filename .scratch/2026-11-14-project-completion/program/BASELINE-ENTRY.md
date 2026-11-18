# Ouro开放权重首项入口

人话摘要：首选作者Ouro-1.4B base，直接研究已训循环模型的固定深度质量/成本曲线。以下资产来自2026-11-14即时官方Hub API；这里只读元数据和33KB源码，未下载权重或运行模型。

## 固定身份和来源

- [论文](https://arxiv.org/html/2510.25741v1)、[作者项目页](https://ouro-llm.github.io/)、[官方模型卡](https://huggingface.co/ByteDance/Ouro-1.4B/blob/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/README.md)。公开推理代码在这个ByteDance模型仓库；未核到另一个官方GitHub训练仓，不把第三方重实现当官方。
- 固定整个模型仓revision：574fa66cb8bf5abdc979642d01cf2b79b16bfab1。Apache-2.0；API显示private=false、gated=false。原API字段见ouro-hub-metadata.json，模型卡许可也已核。
- 唯一权重model.safetensors，2,869,336,434字节，官方LFS SHA256=58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af。官方[固定下载URL](https://huggingface.co/ByteDance/Ouro-1.4B/resolve/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/model.safetensors)。这是远端声明，下载后必须实核长度和SHA才称本地权重就绪。
- config.json 1472B；configuration_ouro.py 11550B；modeling_ouro.py 33350B；tokenizer.json 3522644B；tokenizer_config.json 4211B。固定revision一起取，不跨revision拼EOS/tokenizer。metadata保留Git blobId，不把它冒充文件SHA256。
- 当前config：24层、hidden2048、16注意头及16KV头、head_dim128、49152词表、bf16、默认total_ut_steps=4，early_exit_threshold=1.0，use_cache=true。不要把max_position_embeddings=65536当本机能跑64K的保证。

## 实际接口和源码证据

[当前固定源码](https://huggingface.co/ByteDance/Ouro-1.4B/blob/574fa66cb8bf5abdc979642d01cf2b79b16bfab1/modeling_ouro.py)与先前定位的7ea635ba1575ae9ab4ae1d83d83e16a6e47fe696源码字节相同，SHA256=c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413；原字节保存ouro-modeling-upstream.py。

- OuroModel.forward第592行循环全部self.total_ut_steps，第607行存hidden列表。OuroForCausalLM.forward第696行先调用完整model，第775–800行才按exit_at_step或CDF阈值选hidden。因此exit_threshold/exit_at_step在此版是事后选读出，不是已少执行循环；实际循环是否少执行须计hook。
- 固定次数应设置config.total_ut_steps并核model.model.total_ut_steps实际值；不要只改配置而让构造时拷贝属性仍旧4。固定1/2/4有24/48/96次block调用；后两者只是待核预期，不是实测吞吐。
- 缓存为UniversalTransformerCache，最大层槽=layers×循环次数；attention第317行更新缓存，循环/层索引隔离。每个固定深度开始新cache，不跨深度复用。动态早停后缺深层KV的策略是新协议义务，不能用全算缓存制造已少算印象。

## 16GB与依赖的首个有效动作

已有GPU环境不全局升级；固定作者源码导入transformers.masking_utils、modeling_layers、check_model_inputs等。README旧建议4.54.1与当前源码较新的API有潜在冲突，config记4.55.0也不是兼容证书。维护者先以固定源码/小配置核API版本，选择一套隔离已实测兼容组合，保留原作者forward。必要本地兼容补丁另存明确版本，原文件/权重不改。

GPU首门：batch1、32token、bf16、inference_mode、无梯度、use_cache=False，原版4循环，logits形状/有限、重复输入确定性、block调用96。随后1循环同输入调用24；首门成功才做短增量cache与前缀重算一致性。16GB不保证适配成功；权重约2.87GB只是磁盘实物，峰值及加载CPU内存/速度必须实测，暂不量化/不offload混入机制干预。

健康门与后续固定深度曲线见REPORT.md。开放模型不是小byte模型的同训练因果对手；先用它提供成熟能力基线与冻结模型内路径干预证据。
