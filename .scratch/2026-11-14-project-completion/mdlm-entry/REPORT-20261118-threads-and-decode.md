# mdlm-entry 回铃短报（2026-11-18 约 09:57Z）

标记：`not_human_acceptance = true`。以下全部是模型自测/仪器观察，**不是真人验收**，不含质量或能力结论。

## 1. UTF-8 严格解码结论（父级要的那条）

先更正我此前记下的一句错话：**我原来的记忆写「整条拼接后 utf-8 解码是无损的」，这在 8 步档上不成立。**

实测（`sample-text-8-64.json`，L=256 B=1 seed=0）：把 `token_ids` 逐个 `token_bytes` 拼成 buf 后做**严格** `buf.decode('utf-8')`：

| 档 | 总字节 | 严格解码 | 说明 |
|---|---|---|---|
| num_steps=8 | 995 | **FAIL** | 位置 613 字节 `0x9d` 为非法起始字节 |
| num_steps=64 | 1177 | **OK** | 整条严格 UTF-8 合法 |

违规区间定位（8 步档）：token idx 148，**id 251**，vocab token 串 `'Ŀ'`，其字节为单字节 `b'\x9d'`，覆盖 span [613, 614)。上下文 `b'\xe2\x80\x9d f- H t\x9d in SEC  C'` —— 前面那个是 `”`（U+201D 右双引号）。

**归因**：不是解码器 bug。`0x9d` 是 UTF-8 的**续接字节**（10xxxxxx），单独出现必然非法。也就是说模型在 8 步这一档吐出的 token 序列**在字节层面本身就不是合法 UTF-8**——某个多字节字符的前半截丢了。`byte_exact=False` 是对这一事实的如实标记，不是缺陷。**保留为真实观察结果，不要当 bug 修掉。**

64 步档严格解码通过、`byte_exact=True`、`unknown_ids=[]`、全部 in-vocab。新跑的 L128 两档也都是 `byte_exact=True`。

## 2. 线程封顶 + CPU 时间（父级 09:52Z 新约束，已完成并实测生效）

`sample_text.py`（改后 15,157 B `sha256 1043226f36309078…`，非契约文件，`git status` 为 `??` 未跟踪，可改）新增：

- `import torch` **之前**用 `os.environ.setdefault` 写 `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `NUMEXPR_NUM_THREADS` / `VECLIB_MAXIMUM_THREADS` = `1`（setdefault，不覆盖外部显式设置）。
- `--threads`（默认 1）；`main()` 里在任何张量运算前 `torch.set_num_threads(args.threads)`，`set_num_interop_threads` 兜 RuntimeError（该池只能设一次）。
- `run_once` 每档记 `cpu_seconds`（`time.process_time()` 差值）；顶层记 `process_cpu_seconds_total`。
- 顶层新增 `thread_control` 块：`requested_threads` / `torch_num_threads` / `torch_num_interop_threads` / 五个 env 实测值 / 说明。

实测生效证据：`tiny-text-threads.json` 与真实权重那份记录的 `thread_control` 里，五个 env 全为 `"1"`、`torch_num_threads=1`、`torch_num_interop_threads=1`。**CPU/墙钟比值** L128 两档分别 0.992、0.988（≈1.0）⇒ 确实单线程在跑，没有再出现 3437 CPU 秒 / 200 秒墙钟那种多线程满载。

## 3. 小样本（按约束：L64/128、B=1、少量 seed、不再全规模）

### 新跑：`sample-text-L128-s0-t1.json`
- 203,991 B，sha256 `06a7407a1ce2d62e5e072b7ef15c6b8827b7dd920afb42f599c6149ccfbd874b`
- `length=128 batch=1 seed=0 tiers=[8,64]`、`weights_sha256 47149e73f7552f39…`、`device cpu`、`gpu_used=false`、`threads=1`
- 墙钟 79.15 s / 进程 CPU 78.062 s

| 档 | fwd 实测/期望 | mask 单调 | 终态 mask | POST-UNMASK 违例 | 墙钟 | CPU | 逐位复现 | byte_exact |
|---|---|---|---|---|---|---|---|
| 8 | 9 / 9 | True | 0 | 0 | 4.962 s | 4.922 s | True | True |
| 64 | 65 / 65 | True | 0 | 0 | 33.786 s | 33.391 s | True | True |

### 3.1 两档实际生成的文本（用户要的「可读真实采样」，逐字照抄自 JSON 的 `decoded[0].text`）

**num_steps=8**（128 token，522 字符）：

```
<|endoftext|> successfully represented effectively, suitably equipped..)”

’Oreanted’ off in Tucson.

To make sure the This week’s HN grew to a limb. next was a Panthers sponsored, icy driving contest. a roundup… well was “Harbooth Ugly vs Saturday Pastime car” because he takes the 7 foot document….. coming to town seriously, really.

Show vision of demolished whole party for John McCain step2 plan overhaul diet. you can expect shock during the study period and 3 of3 interviewers hand<|endoftext|>ninja

I decoded the
```

**num_steps=64**（128 token，665 字符）：

```
<|endoftext|> was represented (almost unavoidably) in words of some kind of verbal vocabulary. The amygdala and cortex in many ways an upper neuroscientific virtual territory, probably at the least more or less connected the limbic system was related among allies to different aspects of brain connectivity. Besides, it was possible that the limbic system was connected to the theophagus (which involved contacts) and it was also related to activity inside the eye (which involved better vision). It was possible that the limb system was connected to the limbic system of social, and it was related to movement of the right hand (which was to voice). The right hand
```

肉眼可见的差别：8 步档是碎片化短语堆叠（`..)”`、`’Oreanted’`、省略号与重复空格、中途冒出 `<|endoftext|>`），64 步档是语法连贯的说明文，主语/从句/指代都成立，但语义在漂（`theophagus` 这类不存在的词、`limbic system` 反复回到同一批词）。**这只是可读性/退化的定性观察，不是质量评分，也不是真人验收。**

重复指标（L=128）：8 步 `distinct_1 0.7656`、`longest_repeat_tokens 3`；64 步 `distinct_1 0.5469`、`distinct_3 0.8968`、`longest_repeat_tokens 5`（trigram `[262,25035,291]`、`[25035,291,1080]` 各 3 次）、`longest_identical_run 2`。**步数越多重复越强**这个方向在两份记录里一致。

### 旧跑（保留，未覆盖）：`sample-text-8-64.json`
- 390,243 B，sha256 `3356ec993ecfe3a8ee22767beaa9e68fec082da246d43b10f4fcf83927a0612c`
- L=256 B=1 seed=0，`wall_seconds_total 49.596`；fwd 9/65 精确、mask 单调、viol 0、bitwise_identical true。**该记录缺线程封顶与 CPU 时间字段**（跑在加限制之前），保留原样不重跑覆盖。

### 关于 pid 35592 那条
按父级更正记：**是用户主动 kill，不是 OOM、不是原生崩溃**。我此前写的「内存算术 ⇒ 不可行」假设**作废，不会写进任何记录**。`real-128.json` 不存在。B=4×L=1024×128 步不重试。

## 4. 是否需要父级签 GPU 授权

**目前不需要。** 用户 09:49Z 要的「可读真实采样 + 计算曲线」已用 CPU 单线程小样本满足（两档 num_steps、原始 token id + 文本、实测前向次数、墙钟与 CPU 时间、重复/违例/证据边界俱全）。CPU 单线程 L128 64 步 33.8 s，成本可接受。

若之后要扩大到更长序列或更多 seed 观察趋势，再按共享锁向父级申请 slot。届时若用 `sample_text.py` 跑 GPU，注意它**不在** `gpu-authorization-draft.json` 的 scope 内（草案只绑 7 个契约文件），必须先单独登记；且 `sample_text.py` 的采样循环里 `x`/`timesteps`/`t` 硬编码在 CPU，GPU 路线得另写循环。

## 5. 契约文件未动

7 个契约文件（ASSIGNMENT.md / CONTRACT.md / `sample_mdlm.py` b2f05905 / health_mdlm.py / sdpa_forward.py / safetensors_loadcheck.py / parameter_reconciliation.py）**一个字节都没改**。改动只在 `sample_text.py`（新文件）、本报告与 json 产物。未 `git add`（`.scratch` 未入库）。
