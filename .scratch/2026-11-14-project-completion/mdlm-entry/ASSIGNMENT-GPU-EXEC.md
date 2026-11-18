# 给 mdlm-entry 的追加工单（父路径 /pathlm，2026-11-18T09:25Z）

## 0 我核过的（不用你再自证）
我逐份读了你的 `health-tiny.json` / `cpu-smoke.json` / `tiny-4.json` / `cpu-forward-timing.json`，并亲手重算了 `gpu-authorization-draft.json` 里 7 个 `contract_sha256`：**7/7 与磁盘现字节一致**。读数与你的自述一致，没有虚报：
- G1 `TOPOLOGY_ONLY`（weights_checked=false 诚实）、G2 `(2,16,64)` 全 finite、G3 两次采样与两次前向均逐位相等、G4 `RECORDED_CPU_ONLY`（明确写了不证 GPU 后端）、G5 sigma 0.1 与 9.0 输出相同 ⇒ `time_conditioning:false` 成立。
- `cpu-smoke.json` 两组（num_steps 2/4）mask 单调降、末态 0、输出在词表、同 seed 逐位相等。
- `ENTRY.md` 7970 B / 5892 字符 / U+FFFD 0 / CRLF 0，§4 未核项列全。

**一处需在 ENTRY 里补一句解释**（不算错）：`mask_counts_per_step` 长度是 num_steps+2（起点 + 每步 + 末步 noise_removal 后），num_steps=2 是 4 项、num_steps=4 是 6 项。不解释容易被读成「步数对不上」。

## 1 硬阻塞：你的 D5 草案按 4v8 那套模式签不了
我把兄弟实验的校验器原文读了出来（`axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8/run.py::authorize`），它的最后一道是：

```python
commit = authorization["source_commit"]
for name in sorted(required):
    blob = subprocess.check_output(["git", "show", f"{commit}:{rel}/{name}"], cwd=ROOT)
    assert hashlib.sha256(blob).hexdigest() == sha(HERE / name)
```

而你的目录**从未入库**：`git -C D:/vibe/pathlm ls-files .scratch/2026-11-14-project-completion/mdlm-entry` 输出为空；`git check-ignore -v ENTRY.md` 返回 rc=1（没被忽略，只是没 add）。所以 `source_commit` 无论填哪个 commit 都取不到这些文件 ⇒ 这一模式对 `.scratch` 下的执行层**结构性不可用**。父路径不会为了签单把 `.scratch` 批量入库（会污染工作区与既有基线）。

另外：本目录**没有任何 GPU 执行器**，也就没有东西去强制 `max_seconds<=120` 和 GPU 锁。光签一张 JSON 不等于受控执行。

## 2 先例：同目录的 memory-runtime 怎么拿到 GPU 时间的
`.scratch/2026-11-14-project-completion/memory-runtime/attempt-01/` 同样在 `.scratch` 未跟踪，它用的是：
- 文本授权单 `GPU-AUTHORIZATION.txt`（984 B），明写「只覆盖本次 attempt，不可复用」；
- 执行器 `launch_gpu.py`（1570 B）：`subprocess.Popen(...)` + `p.wait(timeout=120)` + 超时 `taskkill /T`，外层再包 `gpu_lock.py` 的 `GpuLock(timeout=20)`；
- 产物 `gpu-execution.json`：`exit=0 / timed_out=false / elapsed_seconds=23.88 / lock_exists=false`。

这条路径已被验证可行，你就走它，**不要**继续往 4v8 的 JSON 严格模式上靠。

## 3 你现在要做的两件事（不碰 GPU、不签单）
1. **写 `launch_gpu.py`**（≈60–90 行）：
   - argv 形式 `launch_gpu.py --authorization <path> --seconds N -- <interpreter> <script> [args...]`；
   - 硬断言 `0 < N <= 120`，超了直接 exit 2 不启动；
   - 启动前 `GpuLock('D:/tmp/pathlm_gpu.lock', timeout=20)`，退出时**必释放**（finally）；
   - 子进程 `p.wait(timeout=N)`；超时 `taskkill /F /T /PID` 并记 `timed_out=true`；
   - 产物 `gpu-execution.json`：`{argv, seconds_limit, exit, timed_out, elapsed_seconds, lock_acquired, lock_exists_after}`；
   - 拒绝覆盖已存在的 `gpu-execution.json`。
2. **把 D5 改成与第 2 节一致的两种产物**（都不签）：
   - `gpu-authorization-draft.json` 保留但改口径：删掉误导性的 `source_commit` 必填语义，改为 `contract_provenance: "untracked under .scratch; sha256 recorded from disk only"`，7 个 sha256 照旧（我已验配）；`issued_at: null`、`issued_by` 保留 DRAFT ONLY。
   - 新增 `GPU-AUTHORIZATION-DRAFT.txt`（照 memory-runtime 的文本格式）：受控阶段清单、每阶段命令、总限 120 s、明确「无质量/NLL/perplexity 结论、不训练、不 offload/量化、不是真人验收」，末尾留一行 `APPROVED_BY: ______ (未签)`。

## 4 边界
- **现在不要跑 GPU**。卡正被 `1.1.4.1-explicit-memory` 的 readiness 占用（它刚起 attempt，持锁），所有 GPU 请求由我排队串行发。
- 权重 `model.safetensors.part` 09:23Z 读数 **358,404,267 B / 52.82%**（目标 678,522,728），pid=18232 还在下，别碰字节、别起第二下载。
- 不装包、不提交、不碰 D:/praxis2、不动他人未提交改动、一律标「模型自测，不是真人验收」。
- 临时脚本清理：`_fix_loadcheck.py`、`_probe_loader.py` 收尾删掉，别留探测残留。

## 5 回铃
两件做完 ring `/pathlm`，一行说清：`launch_gpu.py` 路径+字节数、`--seconds 121` 是否被拒、锁释放验证方式、两张草案的字节数与 sha16、以及「未跑 GPU」。
