# RMT首项真实资产与版本选择

准备阶段：尚未完成大权重下载或真实模型GPU门；不得据此声称RMT运行成功。仅取同一RMT的两片权重，不另取FullAttention模型。

- 官方模型：princeton-nlp/RMT-2.7b-8k；整个Hub固定revision为1b36f19029009cf14ad4f3b60fc4790dc857d486。
- 原checkpoint只有两个.bin分片，总11,636,577,718字节；config标float32，真实张量dtype仍将用安全加载核实，运行计划BF16。
- pytorch_model-00001-of-00002.bin：9,977,143,619字节；官方LFS SHA256=8dd00ea17890c16d77ebe69ffcaf5f18f0fc74888954e0cfbc34ea460c2b2276。
- pytorch_model-00002-of-00002.bin：1,659,434,099字节；官方LFS SHA256=c027a14bf2ed7f13515730a554c57732dcd3bb7b54e479ff2af8663fe34556c0。
- 下载地址统一为https://huggingface.co/princeton-nlp/RMT-2.7b-8k/resolve/加固定revision和文件名；普通Git blobId是LFS指针身份，不当作权重SHA256。完整官方元数据在hub-metadata.json。
- 实际配置accumulate_summary=false、summary_length=50、hidden_size=2560、32层、位置2048；配置SHA256=0b902ab7c86d777183fc139942f2f87cd94b31df60938a36695d0a8969404682。模型卡accumulation字句不覆盖真实配置。
- 作者代码仓princeton-nlp/AutoCompressors固定commit=80352a4233c4a70504c75bf95c5f3e6d2533a863；原auto_compressor.py SHA256=ff66827de3c652e421dc1ab43805a6cf75d2e383153271b1d13a8190588f51b8。完整原代码及Git blob核验见author-source-manifest.json。
- 独立解释器.tmp/rmt-venv310-cu128/Scripts/python.exe；复用已核本地Torch2.9.1+cu128轮子/cache，HF候选4.28.1对齐实际config记录，需tiny实际API门；numpy1.26.4、safetensors0.6.2，不改Ouro或旧环境。
- 原模块无条件导入无关Llama/FlashAttention分支；root批准单独OPT导入adapter，只排除此导入及Llama类，保留全部OPT/mixin/forward AST，原作者文件不改。不会伪装已装FlashAttention。
- 原softprompt是末段hidden的50槽view。跨调用边界须detach.clone.contiguous，真实BF16状态应为256000字节；实际storage与旧hidden/cache释放仍待小门核，不把算术当实测。
- 两条8MiB Range流复用前一底座的已验算法，逐段206/Content-Range/长度硬核，最终每片完整SHA后更名。大文件健康增长时在30分钟复评点据真实速率续接，不从零重下。
- 安全加载固定torch.load(...,weights_only=True)，优先mmap/meta逐片转BF16，核参数覆盖与绑定权重；不关闭安全路径，不运行时offload或量化。
