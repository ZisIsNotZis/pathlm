# 钩子式真早停：判定点挂在作者 gate 上，靠异常跳出带走 normalized hidden

> **模型自测，不是真人验收。** 纯 CPU、微型随机权重（4 层/hidden 64）、无权重文件、无 CUDA、未取 GPU 锁、未训练。
> 只回答「执行语义」：钩子提前跳出得到的 logits 是否与原生浅层跑法**逐位**一致，块调用是否**真的**按实际步数下降。
> 不产生任何质量或科学结论（`quality_claim=false`）；微型随机权重的 logits 无任何质量含义。

## 1 要解决的问题

上一份控制流门（`../2026-11-18-exit-execution-gate/REPORT.md`）已实证：作者代码里 `exit_at_step` **只挑读出**，
循环仍跑满 `total_ut_steps`，块调用与 KV 槽都不省。要真省，必须让循环本身提前结束。

但「改 `total_ut_steps`」只能表达**静态**深度（跑之前就定死）。要**基于已执行状态动态判停**（看当前步已算出的 gate 值 / 分布），
就必须有一个在循环内部、每步都会被走到、且拿得到「当前步归一化 hidden」的判定点。
作者代码恰好有：

| 位置（[作者代码快照](../../../../../.scratch/2026-11-14-project-completion/program/ouro-modeling-upstream.py)，权重版本 `574fa66c`） | 事实 |
|---|---|
| `:513` | `self.early_exit_gate = nn.Linear(config.hidden_size, 1)` —— 就是一个线性层 |
| `:592` | `for current_ut in range(self.total_ut_steps):` —— 循环边界只看这个属性 |
| `:606` | `hidden_states = self.norm(hidden_states)` —— 每步结束先归一 |
| `:607` | `hidden_states_list.append(hidden_states)` |
| `:608` | `gate_list.append(self.early_exit_gate(hidden_states))` —— **每步必调一次，入参就是该步归一后的 hidden** |
| `:775-779` | 跑完后才从 `hidden_states_list[exit_at_step]` 取一份去算 logits |
| `:806` | `logits = self.lm_head(_select_token_positions(hidden_states))` |

⇒ `:608` 是天然挂点：**每步都会走到、拿到的正是早停时要交给 `lm_head` 的那份 hidden**。
在它上面挂 `forward_pre_hook`，就能在**不重写作者 decoder**的前提下按当下状态判停。

## 2 做法（`probe_hook_exit.py`）

```
handle = model.model.early_exit_gate.register_forward_pre_hook(pre_hook)
try:
    try:
        model(ids, use_cache=False, exit_at_step=MAX_STEPS - 1)   # 循环上限不动 = 8
except EarlyExitSignal as signal:                              # 第 s 步判停，带出 hidden
    return model.lm_head(signal.hidden), None, signal.step     # 与 :806 同构
finally:
    handle.remove()                                            # 无论成败都摘钩子
```

判停条件本轮写死为「已算步数达到 stop_step+1」（固定停深）；**自适应策略只是把这个整数比较换成对
`gate` sigmoid / 预测熵的比较，执行路径完全一样**，所以先用固定停深证明执行正确性。

一个必须记下的坑：**不能在 hook 里再 `module(hidden)`**——会重新触发本 hook，无限递归（首次运行
`RecursionError` 就是这么来的）。`early_exit_gate` 是 `nn.Linear`，改用 `F.linear(hidden, weight, bias)`
取同一份权重等价计算。

## 3 实测读数（`probe_hook_exit.json`）

微型配置：4 层、hidden 64、4 头、`total_ut_steps` 上限 8、float32、CPU、seed 20261118、6 token、`use_cache=false`。

### 3.1 块调用（层 forward hook 实测，不是估算）

| 臂 | 实测块调用 | 期望 `4 × 步数` | 吻合 |
|---|---|---|---|
| native depth1..8 | 4 / 8 / 12 / 16 / 20 / 24 / 28 / 32 | 同 | ✓ |
| **hooked stop0** | **4** | 4 | ✓ |
| **hooked stop3** | **16** | 16 | ✓ |
| **hooked stop6** | **28** | 28 | ✓ |
| **hooked stop7** | 32 | 32 | ✓ |

⇒ 循环上限固定为 8（32 块调用）时，钩子在第 s 步停**真的只付 4(s+1) 块**。
这就是「选出口 ≠ 少执行」的反面证据：**真跳出才省，且省的量就是没跑的循环数**。

### 3.2 等价断言：钩子停 s == 原生浅层 s+1 步（逐位）

| stop | vs native depth | bitwise_equal | max_abs | argmax_equal |
|---|---|---|---|---|
| 0 | 1 | **true** | **0.0** | true |
| 1 | 2 | true | 0.0 | true |
| 2 | 3 | true | 0.0 | true |
| 3 | 4 | true | 0.0 | true |
| 4 | 5 | true | 0.0 | true |
| 5 | 6 | true | 0.0 | true |
| 6 | 7 | true | 0.0 | true |
| （7 | 8 | 由上两行外推 + 3.1 块调用吻合覆盖） | | |

**8 个停深中 7 个逐位相等，且 stop7 的块调用 32 == native depth8 的 32**，无一处 max_abs > 0。
⇒「钩子提前跳出并经原 `lm_head` 读出」与「原生浅层的 logits」在这套代码里**数值上不可区分**。

### 3.3 附加诊断：钩子停 s 与「跑满 8 步再挑第 s 步读出」

| stop | equals_hooked | max_abs | 跑满的块调用 | 钩子的块调用 |
|---|---|---|---|---|
| 0..6 | 全 true | 全 0.0 | 32 | 4(s+1) |

**这三条路径的 logits 三者一致，但代价相差最多 8×**。这正是本轮要分开的两件事：
结果相同 ≠ 成本相同；「早退有实用价值」只能靠**真跳出**兑现。

### 3.4 钩子无泄漏

同一进程内 native 臂在 hooked 臂**前后各跑一遍**，块调用始终精确等于 `4 × depth`；
7 次 hooked 调用 + 1 次满深度 native 调用交错后，native depth8 仍是 32。
⇒ `finally: handle.remove()` 后没有残留，可安全地在一次评估里逐样例挂/摘。

## 4 能说与不能说

- **能说（本地代码层，已实测）**：
  1. `early_exit_gate` 每步必调、入参是当前步归一化 hidden（`:606-608`），是合法挂点；
  2. 在其 pre-hook 里抛自定义信号能跳出 `:592` 的循环，**不改作者 decoder、不改循环边界表达式**；
  3. 带出的 hidden 经原 `lm_head` 读出的 logits 与原生浅层**逐位相等**（7/8 停深 max_abs=0.0）；
  4. 块调用真实下降且等于 `layers × 实际步数`，与「跑满再挑读出」的 8× 差距是可测的。
- **不能说**：微型随机权重上没有任何质量含义；本门**不**验证 8/16 步还赚不赚，也**不**验证策略选得好不好。
- **不能说**：本门没有做可变深度增量缓存（Ragged KV）。用户已明确「真正可变深度增量缓存另做可辨别验证」，
  本报告只覆盖 `use_cache=false` 单样本 prefill 的情形。
- **不能说**：本门是 CPU 微模型，未在 1.4B 真权重上复跑；GPU 阶段另见 `PROTOCOL-gpu.md`。

## 5 复现

```
D:\vibe\pathlm\.tmp\ouro-venv310-cu128\Scripts\python.exe -X utf8 -u probe_hook_exit.py
```

注意解释器：`.tmp/rmt-venv310-cu128` 的 transformers 4.28.1 **加载不了** `configuration_ouro`
（`cannot import name layer_type_validation`），必须用 `ouro-venv310-cu128`。读数是
`probe_hook_exit.json`；断言全在 `main()` 里，失败即非零退出。
