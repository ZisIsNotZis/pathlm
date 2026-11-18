# 成熟 MDLM 扩散基线的可执行入口（CPU 情报，未跑模型）

人话摘要：这条非AR路线的资产身份、采样接口、Windows 依赖阻塞点都已核清，并且把「权重能落进不依赖 flash-attn 的结构」做成了在本机跑通的实测证据（参数量与 hub 声明逐位相等）。**没有下载权重、没有跑 GPU、没有任何能力或质量结论**；下面每条区分「实测」与「只读源码推断」。

## 1 资产身份（可复查）

| 项 | 值 | 来源 |
|---|---|---|
| HF 仓库 | `kuleshov-group/mdlm-owt` | `captures/hub-metadata.json` |
| HF revision | `d0958fa851335ece6c15260ce0025f030673c0fb` | 同上 |
| 作者仓 commit | `c112c526d193436838c98d81455ee51f90309470` | `captures/source-manifest.json`，逐个 `git_blob_verified: true` 并用 `sha256` 另存 |
| 权重文件 | `model.safetensors`，678,522,728 bytes | `hub-metadata.json::siblings` |
| 权重 LFS sha256 | `47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4` | 同上 |
| 参数量 | 169,627,250（全 F32） | `hub-metadata.json::safetensors` |
| 许可 | apache-2.0（代码仓另为自带 LICENSE，见 `captures/repo/LICENSE`） | `hub-metadata.json::tags`、模型卡 |
| 结构 | 12 blocks / 768 hidden / 12 heads / 1024 ctx / vocab 50258，`time_conditioning: false` | `captures/hub/config.json` |

**元数据 hash 与实际内容 hash 分列**：`source-manifest.json` 里 `sha` 是 git/HF 的 blob id，`sha256` 是本地下载字节的哈希；不能用前者冒充后者。权重文件本身未下载，所以权重的**实际内容 hash 未核**，只有 HF 声明的 LFS sha256 可引。

## 2 已实测的结论：权重结构不需要 flash-attn 就能落

阻塞点先说：仓库与 hub 两份模型文件都在**顶层**导入 flash-attn ——

- `captures/repo/models/dit.py:4-5`（`import flash_attn` / `import flash_attn.layers.rotary`），并在 `:115` 与 `:272` 直接调用
- `captures/hub/modeling_mdlm.py:7-9`（同样顶层导入），`apply_rotary_pos_emb` 与 attention 走 `flash_attn_interface.flash_attn_varlen_qkvpacked_func`
- `captures/repo/requirements.yaml` 钉 `flash-attn==2.5.6`、`triton==2.2.0`、`python=3.9`、`cuda-nvcc=12.4.99`

本机实测（`venv310` 与 `venv310-cu128` 两个解释器）：`flash_attn`、`einops`、`transformers` **均不存在**；系统 Python 是 3.14 且无 torch。flash-attn 在 Windows 无官方预编译 wheel、需 nvcc 现场编译，所以「照原样 import」在本机不是配置问题而是**不可用**。

所以入口问题的真形式是：**这个权重能否被一个不依赖 flash-attn 的等价结构加载**。`parameter_reconciliation.py`（同目录，纯 CPU、纯 torch、不下载权重）按 `config.json` 复刻 DITBackbone 拓扑，把注意力换成 `torch.nn.functional.scaled_dot_product_attention(is_causal=False)`（在无 padding 单序列上等价于原 varlen 调用），结果：

| 项 | 值 |
|---|---|
| 官方模块名在重建结构里的缺失 | **0** |
| 重建 parameters | 169,627,218 |
| 重建 buffers（`Rotary.inv_freq`，head_dim 64 → 32） | 32 |
| 合计 | **169,627,250 = hub 声明值，delta 0** |
| 前向 shape | `[2, 16, 50258]`，logits 全有限 |

产物：`parameter-reconciliation.json`（脚本退出码 0）。

这条证据的边界要说清：它证明的是**结构拓扑与参数量逐位吻合**，没有证明权重数值能正确映射（那要真读 safetensors）、也没有证明替换注意力后输出与 flash-attn 版本逐位一致。后两者都要下载权重才能验，本轮明确没做。

## 3 采样接口（只读源码，未运行）

两条互不相同的入口，别混：

**A. 仓库 Lightning 路径（有真正的扩散采样器）**
- `captures/repo/main.py:196-199`：`mode` 取 `sample_eval` / `ppl_eval` / 其余进训练
- `main.py:86-117` `generate_samples` → `model.restore_model_and_sample(num_steps=config.sampling.steps)`
- `captures/repo/diffusion.py:700-719` `restore_model_and_sample` → `_sample(num_steps, eps)`
- `diffusion.py:658-698` `_sample`：从全 mask 先验出发，`torch.linspace(1, eps, num_steps+1)`，逐 `t` 走 `_ddpm_update` / `_ddpm_caching_update` / `_analytic_update`（`sampler` 取 `ddpm` / `ddpm_cache` / 其它即 analytic），末步按 `sampling.noise_removal` 决定是否 `_denoiser_update`
- 半自回归变体：`diffusion.py:958` `sample_subs_guidance`、`diffusion.py:999` `restore_model_and_semi_ar_sample`，被 `main.py:97-102` 在 `sampling.semi_ar=true` 时调用
- 代价口径：一步采样 = 一次完整 1024-token 前向；`num_steps` 次 → 前向次数 = `num_steps`（semi-ar 为 `num_strides × stride_length` 量级），这是**调用次数**，不是墙钟加速声明

**B. HF `AutoModelForMaskedLM` 路径（模型卡示例）**
- `captures/hub/README.md` 的示例只用 `AutoModelForMaskedLM.from_pretrained('kuleshov-group/mdlm-owt')` + gpt2 tokenizer
- hub 的 `MDLM.forward` 只吃 `input_ids` 与 `timesteps`（见 `modeling_mdlm.py` 的 `forward`），**不含 `_sample`**：这条路径只给「给定 mask 模式的前向打分」，采样循环要自己写。想在 HF 路径上采样，必须自己实现 §3A 的 `analytic`/`ddpm` 迭代。

AR / SEDD 条件接口也在同一文件里：`diffusion.py:639` `_ar_sampler`（AR）、`:286` `_sedd_parameterization`（SEDD 参数化）、`:279` `_d3pm_parameterization`（D3PM）、`:261` `_subs_parameterization`（SUBS，`parameterization=subs` 是 OWT 发布模型的自洽口径，见 `scripts/eval_owt_T_mdlm.sh`）。三条参数化**不可混用**，指标口径不同（`:44` NLL / `:48` BPD / `:58` Perplexity）。

## 4 Windows 依赖面（实测 + 源码）

| 依赖 | 状态 | 备注 |
|---|---|---|
| torch | ✅ 已装（`venv310` 2.9.1+cpu；`venv310-cu128` 有 CUDA 版） | 复用的是既有环境，未新建 |
| transformers | ❌ 两个 venv 都没有 | HF 路径才需要；纯 torch 重建路径不需要 |
| einops | ❌ 没有 | 原文件 `rearrange` 用；重建路径已避开 |
| flash_attn | ❌ 没有，Windows 无 wheel | **真正的阻塞点**，见 §2 |
| triton | ❌ 没有 | 只有 flash-attn 编译期需要 |
| lightning / hydra / omegaconf / h5py / wandb | ❌ 没有 | 只有仓库训练/评测路径需要 |
| 16GB 显存 | 够用 | 权重 F32 约 0.68 GB；1024 ctx × 12 层全注意力在 16GB 上不是约束 |

结论：走「仓库 Lightning 路径」要装一大堆（且 flash-attn 装不上）；走「纯 torch 重建 + 自写采样循环」只需 torch，**这条路本机今天就能跑**。

## 5 已有成果 vs 本项目能加的判别增量

**已有（论文 2406.07524 / 发布模型卡）**：OWT 上 169M 的 MDLM，零样本困惑度与生成困惑度已有作者报告的数值；SUBS 参数化、semi-AR 采样、T 个扩散步的训练/采样曲线都是已发表结论。**这些不要再复造。**

**本项目不能重复的旧条件 CE 试验**：预测轴已完成的 native-decoding 控制（`.scratch/2026-11-14-project-completion/decoding/RESULT-REVIEW.md`）已经把「贪心模式退化 vs 概率生成」的混杂分离掉了。拿同一批样本再跑一遍同条件 CE/困惑度**没有独立增量**，不做。

**本路径仍待判的问题（供分配 GPU 时二选一，不在本文件宣称答案）**：

1. **「多步预测/非AR」在固定计算下的位次**：同一份冻结 MDLM 权重，把 `num_steps` 固定在使**总前向次数**与 AR 基线相同的档位，比较「非AR 多步」与「AR 逐 token」在**同一批 held-out 文本**上的下一段续写质量（判据事先登记：主指标 + 最小效应 + 失败门）。判别点在于：非AR 的并行步是否在同算力下真的换来更好的联合分布拟合，而不是只换来更快的墙钟。
2. **噪声/步数饱和曲线**：固定 `eps`、扫描 `num_steps`，看生成质量在哪个步数饱和；若在远小于 1024 的步数就饱和，那说明「多步」的实际代价可以远低于名义值。这一条与深度轴的「循环次数饱和/过饱和」是同一族问题，可共用判据写法。

两条都**必须先有可加载权重**。因此按依赖顺序，下一动作不是开 GPU，而是：下载 `model.safetensors`（0.68 GB，单文件，HF 公开、apache-2.0）→ 用纯 torch 重建结构加载并对若干层权重数值抽查（形状 + 有限性 + 与 hub 声明 dtype 一致）→ 再谈采样协议。这一步是 CPU/小带宽，且**不占 GPU 锁**。

## 6 不适用范围

- 本文件**没有**运行模型，不给任何 bpc / 困惑度 / 生成质量读数。
- 「结构等价」不等于「数值等价」：替换注意力后没有与 flash-attn 版本做逐位比对。
- 发布权重是 **OWT 英文**、1024 ctx；不外推到本项目 enwik8 上已跑过的任何 bpc 结论，两者语料与 tokenizer 不同。
- `time_conditioning: false`：这个发布权重的 sigma 被内部置零，所以**它本身不是「步数可变还能保持质量」的证据**，扫 `num_steps` 改的是采样器步长而不是模型条件，这一点在 §5 第 2 条做协议时必须写进去。
- 未核：Windows 上 `torch.nn.functional.scaled_dot_product_attention` 是否会静默选 flash/cudnn 后端并在数值上与内存表现上不同于 CPU 路径；这要在真跑时记录后端名字。

## 7 复现命令

```
D:\\vibe\\pathlm\\.scratch\\2026-11-12-runtime\\venv310\\Scripts\\python.exe -X utf8 ^
  .scratch/2026-11-14-project-completion/mdlm-entry/parameter_reconciliation.py
```

期望：退出码 0，`matches_declared_total: true`，`official_module_names_missing_in_reconstruction: []`。本机实测输出见 `parameter-reconciliation.json`。
