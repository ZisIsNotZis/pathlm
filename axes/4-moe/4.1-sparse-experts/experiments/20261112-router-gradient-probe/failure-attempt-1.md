# 首次CPU微测执行失败记录

> 历史失败记录：下文“无结果”仅指第一次失败当时；当前后续成功记录见 `analysis.md` / `results.json`。旧失败与数字不改。

## 观察

2026-11-12在Manager授权、契约独立提交及绑定后，仅执行一次CPU微测。退出码1，wall_seconds=7.2683908。未修改契约、未自动重跑、无GPU调用。运行后只读检查确认本目录无results.json；run.py SHA256仍为绑定的 `4fd129e9831070096fa126fae2612b91acf60d06f98cfb16f10efbd14ae8bebc`。

命令（仓库根，由PowerShell切换工作目录并计时）：

```text
D:/vibe/pathlm/.scratch/2026-11-12-runtime/venv310/Scripts/python.exe -X utf8 axes/4-moe/4.1-sparse-experts/experiments/20261112-router-gradient-probe/run.py --run
```

原始stdout/trace与wall输出权威位置：
`research/moe/.agents/identities/researcher/process/powershell/2026-11-12T09-43-13.792027.txt`

## 精确异常与调用位置

```text
RuntimeError: index_add_(): self (Float) and source (BFloat16) must have the same scalar type
```

入口run.py:155的one_case → run.py:116调用evaluate → run.py:59执行旧类 → 原始 `../2611-moe-topk-vs-dense-same-active-macs-13m/run.py:116`：

```python
out = torch.zeros_like(flat).index_add(0, token_of, val_s * y)
```

CPU bf16 autocast下，旧类前向在此发生目标Float与来源BFloat16冲突。原始类未作任何修改。此前可选bf16预检只测线性内核，并未覆盖完整旧类前向/反传，故没有在进入矩阵前发现这项不支持路径。

stdout还含NumPy缺失初始化警告及requires_grad张量转标量警告；本次终止的直接异常是上列index_add类型错误，不是这两条warning。完整原始输出保留在Process证据中。

## 不得由失败推断的事

- fp64/fp32子条件在异常前可能已于内存执行，但没有持久化结果；它们不作为可采信研究读数、不作数值结论。
- CPU autocast行为不等于旧CUDA环境，不据此判旧训练失败。
- 本记录不是数值results，不补填或恢复内存结果；当前无results.json。

## 建议的窄guard（待审查，尚未实施）

可选CPU bf16能力预检应实例化同一AST抽取旧类，跑完整forward和backward。仅当dtype为cpu_bfloat16_autocast、异常类型为RuntimeError且str(exc)严格等于 `index_add_(): self (Float) and source (BFloat16) must have the same scalar type` 时登记为unsupported（同时保留完整异常文本/源行），不得泛捕获任何RuntimeError。其它异常继续失败；fp64/fp32不能跳过。不修改旧类、不插入自动cast、不把CPU bf16替换成另一实现。若完整反传发现其它新错误，另报而不扩充guard自行放行。

原契约独立提交：`7c0fdcb92da0c61bdd6475f113598534882763c8`。完整输出副本见 `failure-attempt-1.txt`。此记录先于修订持久化；后续最小修订须重新审查/绑定/提交/授权后才可重跑。
