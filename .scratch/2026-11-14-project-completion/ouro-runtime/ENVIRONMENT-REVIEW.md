# Ouro运行底座独立复核

人话摘要：固定官方资产和作者原实现已经完成真实权重的短前向、循环次数与短缓存数值门。底座切片 **PASS**，可进入另行登记的能力试验；这不表示模型语言质量健康、少循环划算或动态提前退出已省计算。

## 身份与API

独立读取REPORT、FINAL-EVIDENCE、两次attempt的原始日志/脚本、CPU探针与本地作者源。对五个非权重资产重新计算SHA256及带 `blob <bytes>\0` 前缀的Git SHA1，全部与manifest官方Git blob一致。权重仅核真实长度2,869,336,434及已保存的官方LFS SHA256/下载后和运行后核验记录；遵守预算未重扫3GB权重。官方LFS SHA与Git指针blob分开保存，没有混用。固定revision为574fa66cb8bf5abdc979642d01cf2b79b16bfab1。

作者源未改：本地hash匹配官方blob；直接导入本地已核类，CPU小配置实际导入/缓存探针及固定依赖记录支持API兼容性。所有FINAL-EVIDENCE登记runner hash重新匹配，attempt-02启动记录中的脚本hash与保存脚本一致，raw gpu-smoke.json与FINAL-EVIDENCE的GPU对象完全相同。没有安装、模型导入或GPU复跑。

静态确认作者 `modeling_ouro.py` 592行先执行 `range(self.total_ut_steps)` 全部block，696行先取得全部hidden，775行之后才选择读出。因此固定深度必须同时设置config与model属性；现有runner确实这样做并选择最后一轮。`exit_threshold` 本身是事后读出选择，不能证明真实少算。

## 真实门与资源

- 实际RTX 5080 Laptop GPU、BF16、eager、inference_mode、batch1×32 token；4轮hook=96、1轮hook=24，logits形状均[1,32,49152]且有限，相同输入重复误差0。
- 每深度不传前一深度cache，从31 token新前缀建立独立cache，再追加1 token，与完整32 token末位比较。槽数96/24；最大绝对差0.125/0.0625，在atol=0.125、rtol=0.01内。该容差已存在于保留的attempt-01脚本；attempt-01因CPU观测器失败未运行CUDA，attempt-02启动时保存了包含相同容差的脚本hash。没有发现看完GPU差值后放宽容差。缓存贪心argmax一致性未记录，不能由数值close门推导；本PASS限定短缓存数值兼容。
- attempt-02 exit0、无超时，launcher墙钟27.613秒，GPU门记录18.375秒。attempt-01 exit1、7.766秒，错误在CPU `GetProcessMemoryInfo` HANDLE签名；原异常保留、锁已释放。两脚本差异是64位观测签名和将输出分离到新attempt目录，科学门/容差未变；另有root明确续接信号。
- Torch allocated峰值2,915,018,240/2,924,488,192字节，reserved峰值3,120,562,176/3,126,853,632字节。它们为同进程累计峰值，不能当两深度各自纯模型占用。Windows峰值working set 3,576,090,624字节、commit 7,299,100,672字节，是进程量。整卡采样最大4383 MiB含桌面等其他占用，离散采样不是连续峰值。
- 固定4→1顺序，首4轮含CUDA冷启动；13.266秒与0.015秒不能横比成加速比。作者报告已明确。成功日志有同owner锁获取/释放，作业结束释放记录无锁；不把当前其他研究者的锁归于本作业。

## 接受范围

接受固定资产身份、隔离依赖、作者API可运行、真实执行次数、有限结果、短cache数值门和诚实资源记账。不接受任何语言质量、完整上下文cache、动态在线停止、长期记忆或质量成本曲线结论；这些后续试验尚未执行，不构成本底座slice失败理由。普通资产身份本次独立复核，3GB权重完整hash依赖已保存的两次原核验而未重复扫描，明确保留该复核边界。
