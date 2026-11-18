# MDLM 下载交接记录（mdlm-entry 侧只读观测）

时间：2026-11-18 09:37Z 前后。**本目录不写 `.part`、不跑校验、不跑 `after_download.py`；等人工回执。**

## 1. 交接触发时我看到的实况（观测，非推测）

| 项目 | 值 |
|---|---|
| `.part` 大小（暂停点） | **502,092,286 B**（67,8522,728 的 73.998%） |
| `.part` mtime | 09:36:57Z |
| 剩余 | 176,430,442 B |
| 真文件 `weights/model.safetensors` | **不存在** |
| GPU 锁 `D:/tmp/pathlm_gpu.lock` | 不存在 |

速率观测：17:34→17:36 期间每 ~60 s 推进 1 MiB（1,048,576 B）台阶，与父路径「7 分钟只写 ~8 MB」的结论一致。原下载慢是传输层问题，非进程假死。

## 2. 旧下载进程是三层进程树（重要，别只杀最外层）

```
18232 powershell.exe  (venv310 python -X utf8 -u fetch_weights.py)
  └ 15288 由 uv 装的 cpython-3.10 python.exe  (shim)
      └ 17432 uv cpython-3.10 python.exe  (真正在写的那个)
```

接管脚本已按此结构核身份（父链 + 命令行正则）后 `Stop-Process` 17432，并二次确认无残留。18232 随后退出 —— **退出原因是被接管终止，不是自己跑完**；不要把「18232 退出码」当成下载成功的信号。

## 3. 新写入路径与我的交付件兼容（已核源码，非采信）

`fetch_weights_ranges.py`（82 行 / 3657 B）：
- `from fetch_weights import EXPECTED_BYTES, EXPECTED_SHA256, PART, SRC, URL, sha256_of` —— **复用同一套常量**；
- 续传以 `offset = part.stat().st_size` 为起点，`CHUNK` 分片，边下边 `append` 到 `.part`；
- 落盘前门：`if offset != EXPECTED_BYTES or sha256_of(part) != EXPECTED_SHA256: <不 replace>`，通过才 `os.replace(part, final)`。

所以完成后产物仍落在 `weights/model.safetensors`，字节数 678,522,728，sha256 `47149e73f7552f39…`。

与我的交付件逐项对齐：

| 项 | `fetch_weights*.py` | `after_download.py` | 结论 |
|---|---|---|---|
| 真文件路径 | `HERE/weights/model.safetensors` | `HERE/weights/model.safetensors` | **同名同路径** |
| 期望字节 | 678,522,728 | 678,522,728 | 一致 |
| 期望 sha256 | `47149e73f7552f39…` | （由 `health_mdlm` / loadcheck 侧核） | 一致 |

⇒ **人工回执（真文件出现且 sha 相符）后，`after_download.py` 无需改动即可串跑。**

## 4. 中间产物（不用管，但别误会成污染）

`weights/` 下现有多出：
```
model.safetensors.part.range-502092286-504189437   2097152
model.safetensors.part.range-504189438-506286589   1507328
```
这是接管脚本的分片暂存（`f"{part}.range-{first}-{last}"`）。它们在 `os.replace` 前不参与最终文件，真文件出现后属可清理残留。

## 5. 接管后的写入速率实测（旁证：接管确实生效）

| 时刻 (Z) | `.part` 字节 | 占比 |
|---|---|---|
| 09:36:57（旧 transport 最后一写） | 502,092,286 | 73.998% |
| 09:37:35（新脚本已写） | 510,480,894 | 75.234% |

38 秒 +8,388,608 B ⇒ **≈221 KB/s ≈ 13 MB/min**，是旧 transport（1 MiB/min）的约 13 倍。剩余 168 MB 按此速率约 13 分钟。

分片暂存同步在滚动（`.range-510480894-512578045` 786,432 / `.range-512578046-514675197` 2,097,152），说明 Range 续传在按块推进而不是重头拉。

## 6. 我这边待办（等人回执后）

1. 只读确认 `weights/model.safetensors` 存在、大小 678,522,728（sha 由人工回执给出，我不重算 650 MB）；
2. 跑 `python -X utf8 -u after_download.py`（**CPU-only**，已源码亲核全程不碰 GPU）；
3. 产出 `health-real.json` + `cpu-smoke-real.json`，回铃 `/pathlm`。

在此之前不写、不跑、不重开传输。

> 本文所有结论均为**模型侧只读观测与源码核对**，不是真人验收。
