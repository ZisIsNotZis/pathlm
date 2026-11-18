# 派发：mdlm 执行层（CPU 先通，GPU 单卡待批）

- 下发：`/pathlm`，2026-11-18T17:01+08:00
- 承接：本目录 owner（`/pathlm` 的直接子路径，cwd 已设为本目录）
- 上游目标：成熟非 AR（mask/diffusion）基线的**执行层**落地，先 CPU 自证，再凭 checksum 申请单卡。

## 0 你手上已有什么（先自己读，别问我）

| 文件 | 作用 |
|---|---|
| `CONTRACT.md` | 上一轮派发契约（情报层，已完成） |
| `REPORT.md` | §1 资产身份（作者仓 commit `c112c526…`、HF revision `d0958fa8…`、权重 LFS sha256 `47149e73…`）、§2 权重可落不依赖 flash-attn、§3 采样接口（A: `diffusion.py:658-698 _sample`；B: hub `MDLM.forward` 无采样）、§4 Windows 依赖面、§6 不适用范围 |
| `PREREG-CANDIDATES.md` | 两个候选判别问题草案 + 共同前置（**已写好判据，未执行，可直接沿用或按需修订**） |
| `assets-spec.json` | 资产/接口机器可读规格 |
| `parameter_reconciliation.py` | 纯 CPU 复刻 DITBackbone 拓扑、验证参数数 169,627,250 |
| `safetensors_loadcheck.py` | 权重字节数 + sha256 + 张量名/形状 + 有限性检查；`EXPECT_SHA256` 已写死为 `47149e73…` |
| `captures/repo/`, `captures/hub/` | 原作者源码冻结副本（`diffusion.py`、`models/dit.py`、`modeling_mdlm.py` 等） |
| `fetch_weights.py` | 断点续传下载脚本 |
| `weights/model.safetensors.part` | **父路径持有的下载正在进行中**（见 §3） |

## 1 你要交付什么（按序，CPU 全通才谈 GPU）

**D1. 可运行的采样入口 `sample_mdlm.py`**
- 复刻 `captures/repo/diffusion.py:658-698` 的 `analytic` 口径（`parameterization=subs`，与 `scripts/eval_owt_T_mdlm.sh` 自洽），注意力用 `torch.nn.functional.scaled_dot_product_attention(is_causal=False)` 替换 varlen。
- 只用冻结资产：`captures/repo` + `captures/hub` 的源码语义，不 pip install 原作者包。
- CLI 至少支持：`--weights`、`--num-steps`、`--seed`、`--batch`、`--device`、`--out`。

**D2. Health checks `health_mdlm.py`（进 GPU 前的硬门）**
把 REPORT §2 / §6 里现在标「未核」的那几条变成可执行断言，全部 CPU 可跑（权重到位前用随机权重跑结构门，到位后跑数值门）：
1. 结构门：参数量 169,627,250、张量名/形状与 `config.json` 对齐（可直接复用 `safetensors_loadcheck.py`）。
2. 前向门：全 mask 输入能跑通，输出 logits 形状 = `(B, L, vocab=50258?)` 以 `config.json` 为准，全 finite。
3. 确定性门：同 seed 同输入两次采样**逐位相等**（这是 `PREREG-CANDIDATES.md` §0.2 的自校验门，不过则整个实验作废）。
4. SDPA 后端门：记录实际选中的后端名（`torch.backends.cuda.flash_sdp_enabled()` 等 + `torch.nn.attention.sdpa_kernel` 状态）。**CPU 上跑只算记录，不算验证 GPU 后端**——这一点必须如实标。
5. `time_conditioning: false` 门：确认发布权重的 sigma 被置零，否则「扫 num_steps」的解释是错的（REPORT §6）。

**D3. CPU 冒烟结果 `cpu-smoke.json`**
用 `parameter_reconciliation.py` 复刻的小拓扑（或极小随机权重）跑 `num_steps ∈ {2,4}`、`B=2`、`L=64`，证明：采样循环能走完、mask 数单调下降、输出落在词表内、两次同 seed 一致。**这是 CPU 结构证据，不是质量结论。**

**D4. 一页 `ENTRY.md`**
给父路径看：D1–D3 怎么跑（逐字命令行）、哪些门已过、哪些仍未核（必须明确列出）、预估 GPU 成本（前向次数 × 每步实测 ms，标「估算」）。

**D5（不执行）GPU 申请单**
按 D4 的实测/估算填一份 `.scratch/2026-11-18-auth/` 同格式的授权 JSON 草案（字段见 §4），**只写不签**，等我批。

## 2 硬边界

- **不得复制、移动、重命名、重启 `weights/model.safetensors.part`，不得起第二个下载进程。** 下载由父路径 pid=18232 持有，完成时父路径会主动醒转并跑 `safetensors_loadcheck.py`。你只读、只等待，不碰字节数。
- 不装包、不 `pip install`、不下载大权重；网络只可用于只读小元数据。
- 不 publish、不 push、不提交（本目录在 `.scratch/` 下且未被 git 跟踪；如需提交先问我）。
- 不碰 `D:/praxis2`、不动其它轴/切片、不覆盖任何已有读数或采集。
- 不宣称任何质量、能力、tok/s、墙钟加速结论。**能力一律标「未验」**。
- `PREREG-CANDIDATES.md` 里的判据线（0.02 nat/token、0.01 饱和阈、256 段、128/128 切分）**要么原样沿用，要么在跑之前改并写明，不得跑完再改**。

## 3 权重下载的现状（只读事实）

`.part` 正在被父路径续传。完成条件：`sha256 == 47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4` → 改名 `model.safetensors` → `safetensors_loadcheck.py` PASS。**在此之前 D2 的数值门、D3 的真权重冒烟都做不了**；先把 D1、D2 的结构/确定性部分、D4 写出来。父路径会在检查通过后醒你。

## 4 GPU 申请单格式（照抄，不要自创字段）

模板：`D:/vibe/pathlm/.scratch/2026-11-18-auth/wide-depth-4v8.json`（1014 B），字段 `allow_gpu / experiment / max_seconds / source_commit / issued_by / issued_at / scope / contract_sha256{7 文件}`。注意：兄弟切片的 `run.py::authorize()` 会硬断言 `0 < max_seconds <= 120`，**你的 config 和申请单必须自洽**，别签出来第一秒就触发断言。

## 5 回铃条件（二选一）

- **A. CPU 交付完成**：D1–D4 落盘，D3 的 `cpu-smoke.json` 有真跑输出，`ENTRY.md` 列出全部未核项 → 回铃 `/pathlm`，带：文件清单+字节数、每道门的实测结论、一句「哪条最该先上 GPU」、以及 D5 草案路径。
- **B. 遇到我才能解的阻塞**（例如权重结构门 FAIL、`config.json` 与张量名对不上、`PREREG-CANDIDATES.md` 的预算需要我改）→ 立刻回铃，别自己绕过。

回铃必须含 `complete` / `stopped_reason` / `error` 三字段。

## 6 环境

- 解释器：`D:\vibe\pathlm\.scratch\2026-11-13-gpu-resume\venv310-cu128\Scripts\python.exe`（有 torch，无 transformers）。需要 transformers 的路径用 `D:\vibe\pathlm\.tmp\ouro-venv310-cu128\Scripts\python.exe`。
- `start_process` 的 `read_only: true` 在本部署不可用，普通进程即可。
- PowerShell 控制台中文会显示成 GBK 乱码，读中文文件用 `python -X utf8`。
- `git` 必须 `git -C D:/vibe/pathlm ...`。

## 7 模型自测纪律

全程产出标「模型自测，不是真人验收」。GPU 前的任何数字都不得写成质量结论。
