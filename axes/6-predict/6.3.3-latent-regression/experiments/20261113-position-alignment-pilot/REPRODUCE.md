# 本轮结果的来源与复现边界

人话摘要：模型十份契约源码及真实绑定在读数之前单独提交；实际运行的小支持脚本只有事前hash记录，现于运行后作原字节证据快照。快照不是安装包，也不假设移动后可直接执行。当前本地teacher/head保存在忽略的.tmp资产；不在仓库中分发权重、raw语料、venv或wheel。

## 读数和身份

[evidence/source-index.json](evidence/source-index.json)逐一列出30份原始小文件的运行来源、只读快照与SHA256；原始来源仍是本轮恢复目录的实际运行路径，没有覆盖原产物。完整自由生成token、逐位置配对CE/命中、采样offset、资源账和退出状态均在快照内。独立复算及逐prompt结果见[pilot-summary.json](pilot-summary.json)。

[evidence/execution-support/sources.json](evidence/execution-support/sources.json)列出四个实际用过的支持脚本，并将每个快照hash与运行前的环境冻结记录、执行准备记录或真实launch-request连接。它们是**后运行源码固化**，没有被说成已在事前模型提交中。该目录同时保存实际approval、当时后端manifest和运行环境证据，历史approval只作本次来源证据，不能当作未来新运行的自动许可。

## 快照恢复位置

仅在新的受控复现工作区中，先按下列映射恢复原仓内相对位置；不要覆盖本工作区当前历史证据。脚本使用原相对位置推导ROOT和venv，不应直接在快照目录运行。

| 快照文件 | 原仓内位置 |
|---|---|
| evidence/execution-support/gpu_lock.py | .scratch/2026-11-13-gpu-resume/environment/gpu_lock.py |
| evidence/execution-support/pilot_driver.py | .scratch/2026-11-13-gpu-resume/prediction/pilot_driver.py |
| evidence/execution-support/tensor_test_entry.py | .scratch/2026-11-13-gpu-resume/prediction/tensor_test_entry.py |
| evidence/execution-support/persistent_pilot.py | .scratch/2026-11-13-gpu-resume/prediction/persistent_pilot.py |

具体复制形态为（相对实验目录与仓库根分别执行，目标目录须在新工作区先建好）：

```powershell
Copy-Item -LiteralPath 'evidence/execution-support/gpu_lock.py' -Destination '<新仓库根>/.scratch/2026-11-13-gpu-resume/environment/gpu_lock.py'
Copy-Item -LiteralPath 'evidence/execution-support/pilot_driver.py' -Destination '<新仓库根>/.scratch/2026-11-13-gpu-resume/prediction/pilot_driver.py'
Copy-Item -LiteralPath 'evidence/execution-support/tensor_test_entry.py' -Destination '<新仓库根>/.scratch/2026-11-13-gpu-resume/prediction/tensor_test_entry.py'
Copy-Item -LiteralPath 'evidence/execution-support/persistent_pilot.py' -Destination '<新仓库根>/.scratch/2026-11-13-gpu-resume/prediction/persistent_pilot.py'
```

实际环境版本、Python、设备、官方wheel哈希见[evidence/execution-support/FINAL-EVIDENCE.json](evidence/execution-support/FINAL-EVIDENCE.json)；按该身份另备解释器和语料，不从本快照假定venv或权重存在。模型原始输入为byte256，raw文件需核本轮summary登记的SHA；分割、种子、有限窗口及训练上限在原绑定config与BACKEND中。新的资产run-id、真实approval与运行输出目录必须另建，不能重用本次已存在日志或重置旧ledger。

复现时使用恢复后的tensor_test_entry与pilot_driver命令，真实原始argv在[evidence/raw/smoke-s0.launch.json](evidence/raw/smoke-s0.launch.json)及其余阶段launch记录；驱动默认只计划，实际执行需明确--execute。支持脚本写死本轮run位置的部分只作精确来源证据；跨机器/新身份要改驱动位置时属于新的操作脚本版本，不能声称仍逐字节重放了本轮启动器。原模型绑定源码不能静默改。

本轮结果是单teacher/单头种子有限pilot，GPU同机浮点也未证明跨环境逐位可复现。完整复现还依赖新环境建立和数据可用；本说明不安装、下载、跑模型或宣称clean clone已经一键跑通。
