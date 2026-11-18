# mdlm-entry 执行层（D1–D4 已落地，D5 只写未签）

- 目录：`.scratch/2026-11-14-project-completion/mdlm-entry`
- 解释器：`D:\vibe\pathlm\.scratch\2026-11-13-gpu-resume\venv310-cu128\Scripts\python.exe`
- 状态：**CPU 侧全部可跑；真权重数值门与真权重冒烟等权重下载完成**
- 声明：全部产物为**模型自测，不是真人验收**。没有任何质量/能力/tok-s 结论。

---

## 1 逐字命令行

### D1 采样入口 `sample_mdlm.py`

无权重自检（小拓扑）：

```
cd D:\vibe\pathlm\.scratch\2026-11-14-project-completion\mdlm-entry
..\..\2026-11-13-gpu-resume\venv310-cu128\Scripts\python.exe -X utf8 sample_mdlm.py ^
  --tiny --num-steps 4 --batch 2 --length 16 --seed 0 --out tiny-4.json
```

真权重（**现在不可跑**，`weights/model.safetensors` 尚不存在，只有 `.part`）：

```
..\..\2026-11-13-gpu-resume\venv310-cu128\Scripts\python.exe -X utf8 sample_mdlm.py ^
  --weights weights\model.safetensors --num-steps 128 --batch 4 --length 1024 ^
  --seed 0 --device cpu --out real-128.json
```

CLI：`--weights / --tiny / --num-steps / --batch / --length / --seed / --device / --eps / --out`。

### D2 硬门 `health_mdlm.py`

```
..\..\2026-11-13-gpu-resume\venv310-cu128\Scripts\python.exe -X utf8 health_mdlm.py ^
  --tiny --out health-tiny.json --smoke-out cpu-smoke.json

REM 权重到位后：
..\..\2026-11-13-gpu-resume\venv310-cu128\Scripts\python.exe -X utf8 health_mdlm.py ^
  --weights weights\model.safetensors --out health-real.json --smoke-out cpu-smoke-real.json
```

退出码 0 = 全门 PASS；1 = 有 FAIL（`hard_fails` 列出哪几条）。

**权重未到位时的行为已实测**（2026-11-18 09:29Z，本机只有 `.part`）：

- `safetensors_loadcheck.py`（无参数，路径写死）→ **rc 2 / `verdict: "BLOCKED"`**，`blocker` 明写 `weight file missing: ...weights/model.safetensors`。是干净拒绝，不是抛异常。所以「rc 2 + BLOCKED」**不构成**权重门已通过的证据。
- `health_mdlm.py` 的 gate 信息里 `device_used_by_this_gate: "cpu"`（它会**探测** `torch.cuda.is_available()` 并记录 SDPA 后端名，但本门自身不用卡）。⇒ 真权重数值门**不占 GPU 锁**，可与父路径的 GPU 串行队列并行，只要权重文件在。
- CPU 前向耗时（`cpu-forward-timing.json`，24 线程，合成拓扑）：L=64 约 0.03 s、L=256 约 0.09 s、**L=1024 约 0.34 s**。真权重一次 1024-token 前向同量级 ⇒ 4 步冒烟采样约 1.4 s 前向，主要耗时在加载与 678 MB 哈希。

### 单测

```
..\..\2026-11-13-gpu-resume\venv310-cu128\Scripts\python.exe -X utf8 -m unittest test_sdpa_forward -v
```

---

## 2 口径（逐行对照冻结源码，非自掋）

| 环节 | 源码位置 | 复刻位置 |
|---|---|---|
| 采样循环 | `captures/repo/diffusion.py:658-698` `_sample` | `sample_mdlm.Sampler.sample` |
| subs 参数化 | `diffusion.py:261-277` | `Sampler.model_output` |
| 分数 | `diffusion.py:721-764` `get_score` | `Sampler.get_score` |
| staggered | `diffusion.py:766-771` | `Sampler._staggered_score` |
| analytic 更新 | `diffusion.py:773-780` | `Sampler._analytic_update` |
| denoiser 末步 | `diffusion.py:782-789` | `Sampler._denoiser_update` |
| 转移矩阵 | `diffusion.py:791-798` | `Sampler._transp_transition` |
| 分类采样 | `diffusion.py:24-28` | `_sample_categorical` |
| 噪声表 | `noise_schedule.py:126-144` `LogLinearNoise(eps=1e-3)` | `sample_mdlm.LogLinearNoise` |
| 前向 | `captures/hub/modeling_mdlm.py:385-404` | `sdpa_forward.forward` |
| Rotary | `modeling_mdlm.py:88-130`（half-split，v 恒等） | `sdpa_forward.token_attention` |

关键事实（源码直读，不靠记忆）：

- `time_conditioning: false`（`hub/config.json` 与 `configs/config.yaml` 均如此）⇒ 前向内 `sigma = zeros_like(sigma)`。
- `vocab_size=50258`，其中 `tokenizer.vocab_size=50257`，`mask_index=50257`（追加的 mask 维）。
- 起点全 mask；`timesteps=linspace(1, 1e-5, num_steps+1)`，`dt=(1-1e-5)/num_steps`。
- `LogLinearNoise.total_noise(t) = -log1p(-(1-1e-3)*t)`；注意 **eps=1e-3 在噪声表、1e-5 在采样 timetable，两者不同**。
- 注意力：官方 `flash_attn_varlen_qkvpacked_func(..., causal=False)`；我用 `F.scaled_dot_product_attention(is_causal=False)`。**结构等价替换，不是数值等价证明**。
- `scale_by_sigma` 在 repo 的 `DIT` 里存了但 `forward` 没用；hub 版干脆没这个字段 ⇒ 无影响。

---

## 3 每道门实测结论（tiny 小拓扑，2026-11-18 17:21）

`health-tiny.json` / `cpu-smoke.json`：

| 门 | 结果 | 证据 |
|---|---|---|
| G1 结构 | `TOPOLOGY_ONLY` | 无权重，只证拓扑自洽（`parameter_reconciliation` 已单独证 169,627,250）|
| G2 前向 | **PASS** | 全 mask 输入 → logits `(2,16,64)` 全 finite |
| G3 确定性 | **PASS** | 同 seed 两轮采样逐位相等；两次前向逐位相等 |
| G4 SDPA 后端 | `RECORDED_CPU_ONLY` | 已记录 `torch.__version__` 与三个 backend 开关；**CPU 上不等于验证 GPU 后端** |
| G5 time_cond | **PASS** | `sigma=0.1` 与 `sigma=9.0` 输出逐位相等 ⇒ sigma 确实被置零 |
| D3 冒烟 | **PASS** | `num_steps∈{2,4}`、`B=2`、`L=64`：循环走完、mask 数单调不增、输出全在词表内、同 seed 逐位相等 |

`sample_mdlm.py --tiny`：`mask 32 -> 0 monotone=True in_vocab=True 0.04s`。

`test_sdpa_forward.py` 两项已过：分头+half-split RoPE 与 float64 显式参考对照（`rtol=atol=1e-12`）。

### 3.1 装载路径预演（`_probe_loader.py` / `_probe-loader.json`，2026-11-18 17:24）

真权重没到，但 `--weights` 那条路（`sample_mdlm.load_safetensors_into` + `health_mdlm --weights`）**此前一次都没执行过**。为了不让它在权重落地那一刻才第一次跑，我用 tiny 拓扑按 hub 命名（`backbone.*`、`backbone.vocab_embed.embedding`、`backbone.rotary_emb.inv_freq`）合成一个 safetensors 文件，把这条路径真跑了一遍：

| 检查 | 结果 |
|---|---|
| 写出的头字节数 == 8 + 声明长度 | true（31 张量）|
| 装入全新模型后与原 state_dict **逐位相等** | true（mismatch 0）|
| 装入后所有参数非全零（排除「比的是同一个对象」）| true |
| 缺 `rotary_emb.inv_freq` 的文件 | 抛 `RuntimeError: 权重缺键：['rotary_inv_freq']` —— 硬失败，不半装 |

结论：映射表（含 `rotary_inv_freq` 改名）、mmap 切片、`frombuffer` + `copy_` 的 dtype 转换这条链在结构上是通的。**但这只证明机制，不证明真文件的 sha256/元素数**——后者仍需真权重。

**顺带查出一个真脆弱点**：`torch.frombuffer` **不支持 BF16**（`TypeError: Got unsupported ScalarType BFloat16`）。当前不炸，因为真文件按 `678,522,728 / 169,627,250 = 4.00008` 字节/元素推算 **dtype 是 F32**；但若将来换成 BF16 发布的权重，`load_safetensors_into` 与 `safetensors_loadcheck.py` 都会直接失败（不会静默给错数）。

---

## 4 仍未核（必需明列）

1. **G1 的权重新份**：`safetensors` 未到位，所以「169,627,250 / 张量名 / 形状 / 元素总数 / sha256」**未实测**。权重下载完成、跑 `safetensors_loadcheck.py` 与 `health_mdlm.py --weights` 才算。（注：§3.1 已用合成文件证了装载**机制**，但结构门必须拿真文件才算数。）
2. **真权重数值门**：真权重下 logits finite、采样可跑 —— 未跑。
3. **真权重冒烟**：`num_steps∈{2,4}`、`B=2`、`L=64` 的真权重版 —— 未跑。
4. **GPU 后端**：SDPA 实际选的是 flash / mem-efficient / math，**完全未知**。G4 只记录了开关，没有验证选择。
5. **SDPA ↔ flash-attn 数值一致性**：只有结构等价 + float64 对照，没有与官方 flash-attn 输出逐位或近的比对。
6. **任何质量结论**：无。未算 NLL/perplexity，未与官方采样结果对比指纹。
7. **`length=1024` 的真权重前向**：tiny 模式下 L=1024 的计时是随机权重的，不代表真权重性能。

> 关于 `after_download.py`（串「结构门 → 五门+冒烟」）：**分支覆盖情况**——(a) 阻塞路径已实测（真文件缺失 → rc 2、`status:BLOCKED`、带出 `.part` 进度、未生成任何 `*-real.json`）；(b) 2026-11-18 09:33Z **用临时目录 + 伪造同尺寸文件**（`_selftest_dryrun.py`，不碰真文件）补测了 `--dry-run` 成功分支 rc 0 / `status:dry_run_ok`，以及 size 不符 rc 2、输出已存在拒绝覆盖 rc 2，三次运行后临时目录只剩 `weights/`（**dry-run 不落产物**）。**仍未经实证的只有「真权重下的非 dry-run 串联」**——即下游两个脚本真跑通；其参数接口已静态核对：`health_mdlm.py` 的 `--weights/--out/--smoke-out` 三参数在源码 L236-238 逐字存在，`safetensors_loadcheck.py` 无参数、路径写死 `HERE/weights/model.safetensors`（L20），与 `after_download.py` 的 `WEIGHTS` 同一落点，链上头尾一致。它不碰 GPU，因此不占 GPU 锁——这一条 2026-11-18 09:34Z 已按源码亲核，不只是采信自报：`health_mdlm.py` 全文无任何 `.to(` / `float16` / `bfloat16` 搬移，所有前向都在 `torch.no_grad()` 下的 CPU 张量上；唯一出现 `cuda` 的地方是 G4（L153-165），只做 `torch.cuda.is_available()` 探测与后端开关记录，并自己写明 `device_used_by_this_gate=cpu`、`verdict=RECORDED_CPU_ONLY`、`does_not_prove` GPU 实际选中路径。⇒ 权重到位后可直接跑 `after_download.py`，无需排队等 GPU。

---

## 5 GPU 成本（估算，不是实测）

CPU 实测单次前向（24 线程，`cpu-forward-timing.json`，**随机权重**）：

| L | 前向耗时（s） |
|---|---|
| 64 | 0.03–0.04 |
| 256 | 0.09–0.10 |
| 1024 | 0.34–0.35 |

analytic 采样每步 **1 次前向**（`_analytic_update` 只调一次 `get_score`）；末步 `noise_removal` 再 1 次。故前向次数 = `num_steps + 1`。

> 计数口径：读数里的 `mask_counts_per_step` 长度是 **`num_steps + 2`**（起点 1 项 + 每步 1 项 + 末步 `noise_removal` 之后 1 项）。所以 `num_steps=2` 是 4 项、`num_steps=4` 是 6 项，不是「步数对不上」。前向次数用的是另一本账（`num_steps + 1`，`noise_removal` 那次不算打分前向），两者口径不同，别混着比。

候选 GPU 阶段（每次前向数 × 假设 GPU 加速比）：

- 如实说：**我不知道这块卡（RTX 5080 Laptop，17:2x 实测存在）上这个 169M 参数模型的单次前向耗时**。CPU 0.35 s（L=1024, B=1）只能当上界参考。
- 若与 CPU 同量级（保守，laptop 卡 + 小模型常受 kernel 启动/内存带宽限制）：`B=1, L=256, num_steps=8` ⇒ 9 次前向 ≈ 9×0.10 s CPU ≈ **<1 s CPU**；即使 GPU 不加速也不紧。
- 权重加载（678.5 MB → GPU）是主要固定成本，估算 **数秒量级（估算，未测）**。
- 若 `max_seconds=120`，按上述估算留了很大余量；真实峰值应在 **数秒到数十秒** 内。标注：**全部为估算**。

---

## 6 D5 授权（两张草案，均**未签**）

**为什么不是 4v8 那套 JSON 严格模式**（父路径 `ASSIGNMENT-GPU-EXEC.md` 第 1 节已核）：4v8 的 `run.py::authorize` 最后一道是 `git show <source_commit>:<rel>/<name>` 与磁盘 sha 三方比对。**本目录从未入库**（`git ls-files .scratch/2026-11-14-project-completion/mdlm-entry` 输出为空），`source_commit` 填任何 commit 都取不到这些文件 ⇒ 该模式对 `.scratch` 下的执行层结构性不可用。硬凑只会得到一张永远验不过的授权单。

改走同目录 `memory-runtime/attempt-01/` 的先例（文本授权单 + 受控启动器 + `gpu-execution.json`），拆成两份：

1. **`gpu-authorization-draft.json`** —— 机器可读的契约快照。`contract_provenance: "untracked under .scratch; sha256 recorded from disk only"`，7 个 `contract_sha256` 按磁盘现字节算（父路径已独立重算 **7/7 一致**）。`issued_at: null`、`issued_by` 含 DRAFT ONLY。
2. **`GPU-AUTHORIZATION-DRAFT.txt`** —— 人要签的文本单：受控阶段清单、每阶段命令、总限 120 s、明确的排除项，末尾 `APPROVED_BY: ______ (未签)`。

**执行器**：`launch_gpu.py`（6324 B，sha256 `aecedd129e48556a…`）。它不是「签了就算受控」——它**强制**预算：

| 保证 | 实现 | 自测证据 |
|---|---|---|
| 预算硬上限 | `0 < N <= 120` 否则 exit 2，**不取锁不启动不写产物** | `--seconds 121` → rc 2、`--seconds 0` → rc 2，产物未生成 |
| 授权单必存在 | 文件不存在/空 → exit 2 | rc 2 |
| 单占用 | `GpuLock(D:/tmp/pathlm_gpu.lock, timeout=20)` | 活持有者 → rc 4 / 30 s 后放弃；**子进程 stdout 文件从未创建**（`child_spawned=false`） |
| 必释放 | 锁在 `finally` 里释放 | 全部用例 `lock_left_behind=false`；死持有者（pid 999999）被回收后正常跑 rc 0 |
| 硬超时 | `p.wait(timeout=N)` → `taskkill /F /T /PID` | 2 s 预算跑 `sleep 30`：`timed_out=true`、`elapsed≈2.x s`、锁已释放 |
| 不覆盖旧读数 | `gpu-execution.json` 已存在 → exit 3 | 预置哨兵文件，运行后原文未变 |

**仍未签的三条理由**：
1. 权重还在下（`weights/model.safetensors.part`），签了也跑不了。
2. 文本单的 `APPROVED_BY` 必须由人（或父路径授权的签署者）落笔；我不替自己签。
3. `contract_sha256` 是**磁盘快照**不是 commit 绑定——所以单子必须写明它只能证明「签的那一刻执行层是这 7 个字节串」，不能证明「这 7 个文件与某个入库 rev 相同」。这对 `.scratch` 下执行层是诚实的上限。

---

## 7 文件清单

| 文件 | 字节 | 作用 |
|---|---|---|
| `sample_mdlm.py` | 12261 | D1 采样入口 |
| `health_mdlm.py` | 12000 | D2 五门 + D3 冒烟 |
| `sdpa_forward.py` | 2324 | SDPA 前向（复用） |
| `test_sdpa_forward.py` | 2050 | 前向单测 |
| `safetensors_loadcheck.py` | 6042 | 权重结构抽查（已修 `rotary_inv_freq` 映射） |
| `parameter_reconciliation.py` | 8672 | 拓扑重建 |
| `health-tiny.json` | — | tiny 五门读数 |
| `cpu-smoke.json` | — | D3 CPU 冒烟读数 |
| `cpu-forward-timing.json` | — | CPU 前向耗时 |
| `tiny-4.json` | — | D1 tiny 采样读数 |
| `gpu-authorization-draft.json` | 2409 | D5 机器可读草案（`contract_provenance` = disk snapshot）|
| `GPU-AUTHORIZATION-DRAFT.txt` | 3321 | D5 文本授权单（待签，`APPROVED BY: ______`）|
| `launch_gpu.py` | 6324 | GPU 受控执行器：预算断言 + 锁 + 硬超时 + 不覆盖 |
| `_selftest_launch.py` / `_selftest_lock.py` / `_selftest_lock2.py` | — | 执行器自测（子进程仅 sleep，**未跑 GPU**）|
| `_verify_gpu_block.py` | — | 本轮产物校验（sha / JSON / 未跑 GPU 三项）|
| `after_download.py` | 3019 | 权重到位后的两步串联（结构门 → 五门+冒烟），首失败即停 |
| `_selftest_dryrun.py` | 2929 | 本轮新增：dry-run 成功分支 + size 不符 + 拒绝覆盖 三条自测（临时目录伪造，不碰真文件）|

---

## 8 线程封顶 + 可读真实采样（2026-11-18 09:5xZ，`not_human_acceptance = true`）

本节对应父级 09:52Z 的增补约束（必须单线程、必须记 CPU 时间、只跑 L64/128 B=1 小样本）。详报见 `REPORT-20261118-threads-and-decode.md`（7,332 B `ab287836…`）。全部为模型自测/仪器观察，**不是真人验收**，无质量结论。

### 8.1 `sample_text.py`（非契约文件，`??` 未跟踪，可改）

改后 **15,157 B `1043226f36309078…`**。新增：

- `import torch` **之前** `os.environ.setdefault` 写 `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `NUMEXPR_NUM_THREADS` / `VECLIB_MAXIMUM_THREADS` = `1`（不覆盖外部显式值）。
- `--threads`（默认 1）；张量运算前 `torch.set_num_threads()`，`set_num_interop_threads` 用 try/except RuntimeError 兜（该池只能设一次）。
- `run_once` 每档 `cpu_seconds`（`time.process_time()` 差值）；顶层 `process_cpu_seconds_total`；顶层 `thread_control` 块记 requested / torch 两级 / 五个 env 实测值。

实测生效：`thread_control` 五 env 全 `"1"`、两级 torch 均 1；L128 两档 **CPU/墙钟 = 0.992 / 0.988**（≈1.0）。对比 pid 35592 那次 200 s 墙钟耗 3437 CPU 秒（≈17 线程）——**按父级更正：那是用户主动 kill，不是 OOM、不是原生崩溃**；我此前「内存算术 ⇒ 不可行」的假设作废。

### 8.2 新小样本 `sample-text-L128-s0-t1.json`

**203,991 B `06a7407a1ce2d62e5e072b7ef15c6b8827b7dd920afb42f599c6149ccfbd874b`**，L=128 / B=1 / seed=0 / tiers=[8,64]，`weights_sha256 47149e73f7552f39…`，`device cpu`、`gpu_used=false`、`threads=1`，墙钟 79.15 s / CPU 78.062 s，`not_human_acceptance=true`、`self_score_used_as_quality=false`。

| 档 | fwd 实测/期望 | mask 单调 | 终态 mask | POST-UNMASK | 墙钟 | CPU | 逐位复现 | byte_exact |
|---|---|---|---|---|---|---|---|---|
| 8 | 9 / 9 | True | 0 | 0 | 4.962 s | 4.922 s | True | True |
| 64 | 65 / 65 | True | 0 | 0 | 33.786 s | 33.391 s | True | True |

重复（L=128）：8 步 `distinct_1 0.7656`、`longest_repeat_tokens 3`；64 步 `distinct_1 0.5469`、`distinct_3 0.8968`、`longest_repeat_tokens 5`、`longest_identical_run 2`。步数越多重复越强，两份记录方向一致。

**两档实际文本见报告 §3.1 逐字照抄**：8 步档是碎片化短语堆叠，64 步档是语法连贯但语义漂移的说明文（`theophagus` 这类不存在的词、反复回到 `limbic system`）。这是可读性/退化的定性观察，不作评分。

### 8.3 UTF-8 严格解码归因（更正我此前一句错话）

旧记录 `sample-text-8-64.json`（390,243 B `3356ec99…`，L=256 B=1 seed=0，保留不覆盖）逐 token `token_bytes` 拼接后严格 `decode('utf-8')`：

| 档 | 总字节 | 严格解码 | 说明 |
|---|---|---|---|
| 8 | 995 | **FAIL** | 位置 613 字节 `0x9d` 为非法起始字节 |
| 64 | 1177 | OK | 整条合法 |

违规区间：token idx 148、**id 251**、vocab 串 `'Ŀ'`、单字节 `b'\x9d'`、span [613,614)，上下文 `b'\xe2\x80\x9d f- H t\x9d in SEC  C'`。

**归因：不是解码器 bug。** `0x9d` 是 UTF-8 续接字节（10xxxxxx），单独出现必然非法 ⇒ 模型吐出的 token 序列在字节层面本身不合法（多字节字符前半截丢了）。`byte_exact=False` 是对事实的如实标记，**保留为真实观察，不要当 bug 修**。我旧记忆里「整条拼接解码无损」这句在 8 步档上不成立，已在报告与本节更正。

### 8.4 需不需要 GPU 授权

**目前不需要。** 用户要的可读真实采样 + 计算曲线已由 CPU 单线程满足（L128 64 步仅 33.8 s）。若要扩到更长序列或更多 seed，再按共享锁申请 slot；届时注意 `sample_text.py` **不在** `gpu-authorization-draft.json` 的 scope 内（草案只绑 7 个契约文件），且其采样循环 `x`/`timesteps`/`t` 硬编码 CPU，GPU 路须另写循环。

### 8.5 契约与入库状态

7 个契约文件字节**逐一亲核未变**：`ASSIGNMENT.md` 6701 `a7c5b3cb` / `CONTRACT.md` 1551 `abd1bd92` / `sample_mdlm.py` 12261 `b2f05905` / `health_mdlm.py` 12000 `d3a2abd5` / `sdpa_forward.py` 2324 `2f8ceda5` / `safetensors_loadcheck.py` 6042 `35e64e0d` / `parameter_reconciliation.py` 8672 `cd9b65d5`。本目录仍整体 `??` 未跟踪，未 `git add`。
