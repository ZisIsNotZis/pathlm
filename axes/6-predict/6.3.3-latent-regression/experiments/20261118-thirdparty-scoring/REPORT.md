# 族外第三方独立打分：正式读数（evidence/run-01）

**交付性质：模型自测，不是真人验收。** 本切片只换打分器身份（同族 → 族外 ouro-1.4b），不重训、不重跑生成、不用 GPU、不下载权重、不装包。

## 0 一句话结论

在这一个族外评分族（ouro-1.4b，主指标 per-token NLL）下，四臂的相对位置与同族 per-byte 回打分给出的排序**三对翻转、一对不可分**：`broken_pair` 与 `fixed_triplet` 反超同族锚认为最好的 `native_ar`/`fixed_pair`，而 `fixed_pair` vs `native_ar` 在族外口径下不可分（CI 含 0，**不等于两臂等效**）。这正面支持了 `project.yaml::gaps` 那条「真值锚只用另一主干 node-1 当 scorer，同族偏差未剥离」的怀疑——但**只覆盖** 20261113 的 raw-byte 流，不外推到 13M/2670，也不构成开放语言质量结论。

## 1 门（顺序不可换；任一不过即停，不写判读）

| 门 | 结果 | 实测值 |
|---|---|---|
| G3.1 冻结资产 | **pass** | teacher `c5a3e04c…67db7`；heads `a5782ad4…be578d`；heads 绑定同一 teacher hash；跑完前后不变 |
| G3.2 输入形状 | **pass** | 16 stream × 4 臂 × 192 byte = **12288** token，逐条 `len(tokens)==192` |
| G0 通道门 | **pass** | `utf8_replace_count` 全 0；tokenizer 往返精确（64/64）；密度 spread **1.9855x**，`incomparable_pairs=[]` |
| G3.3 复现 | **pass** | 同进程再跑一遍打分，per-token NLL 逐位相等，`mismatches=0`，`first_mismatch=[]` |
| G1 主判 | 见 §3 | 只在以上都过后计算 |

**G0 门槛余量必须如实说：没有余量。** 协议 PROTOCOL:64 定的门槛是「臂间 tokens/byte 差 > 2 倍则单列不可比」，实测最大比 **1.9855**（`fixed_triplet` 0.53646 tok/byte vs `native_ar` 0.27018 tok/byte）。它**贴线通过**，差 0.7% 就会有一个配对被打成 `density_comparable=false`。不得写成「有约束余量」。

## 2 四臂（族外 per-token 口径）

| 臂 | mean per-token NLL（nats，低为好） | mean tokens/byte | mean 族外 token 数 |
|---|---|---|---|
| `broken_pair` | **0.9404** | 0.5221 | 100.25 |
| `fixed_triplet` | 1.1017 | 0.5365 | 103.00 |
| `fixed_pair` | 1.4142 | 0.4398 | 84.44 |
| `native_ar` | 1.5268 | 0.2702 | 51.88 |

同一 192 byte 下 `native_ar` 被族外 tokenizer 切成 51.9 个 token、`fixed_triplet` 切成 103.0 个——这正是 G0 要挡的密度差（1.99x）。

## 3 主判：per-token NLL 配对 bootstrap

统计单位 = **prompt**（n=16），先算每 prompt 的配对差，再对 16 个 prompt 做 2000 次 bootstrap（seed 20261118）。Δ 方向 = 前者减后者，**负 = 前者更好**。

| 配对 | point Δ | 95% CI | 判词 |
|---|---|---|---|
| `broken_pair − fixed_pair` | −0.4738 | [−0.6534, −0.2935] | `excludes_zero`：broken_pair per-token 更低 |
| `fixed_pair − fixed_triplet` | +0.3124 | [+0.1701, +0.4599] | `excludes_zero`：fixed_triplet 更低 |
| `broken_pair − native_ar` | −0.5864 | [−1.0480, −0.2006] | `excludes_zero`：broken_pair 更低 |
| `fixed_pair − native_ar` | −0.1126 | [−0.5380, +0.2530] | `includes_zero`：**不可分** |

**`includes_zero` 不得写成「两臂等效」**（`project.yaml::falsification`）。`fixed_pair` vs `native_ar` 只能说「在这 16 个 prompt 上分不开」，CI 宽 0.79 nats/token，样本量不足以判。四对均 `degenerate_all_equal=false`（区间不是因所有差相同而宽度为 0）。

## 4 per-byte 陷阱：已显式避开，并留了反证

G0 的实证依据在 `results.json::contrasts_per_byte_SECONDARY_NOT_PRIMARY`，**这些数字不参与主判**，只为证明「换成 per-byte 会出错」：

| 配对 | per-token 判词 | per-byte 判词 | 换成 per-byte 会怎样 |
|---|---|---|---|
| `broken_pair − fixed_pair` | excludes_zero（−0.4738） | excludes_zero（−0.1222） | 同向，但幅度缩到 1/4 |
| `fixed_pair − fixed_triplet` | **excludes_zero**（+0.3124） | **includes_zero**（+0.0532） | 显著 → 不可分 |
| `broken_pair − native_ar` | **excludes_zero**（−0.5864） | **includes_zero**（+0.0785） | 显著 → 不可分，且 point 号翻转 |
| `fixed_pair − native_ar` | **includes_zero**（−0.1126） | **excludes_zero**（+0.2007） | 不可分 → 显著，且方向相反 |

⇒ 若把 per-byte 当主指标，四条结论里**三条会变**（两条丢显著、一条凭空显著且反向）。机制就是 G0 钉住的：退化越重的流被分词成越少 token（`native_ar` 51.9 vs `fixed_triplet` 103.0），per-byte 会把重复文本判成更好。本切片主指标固定为 per-token NLL，per-byte 仅作 `not_a_primary_metric` 伴随/反证材料。

## 5 与同族排序的关系（G1 三类判定）

同族侧唯一可用的**开放续写**打分是 pilot 的 per-byte 回打分 bpc（`experiments/20261113-position-alignment-pilot/analysis.md:30-35`：broken 3.8540 / fixed 3.1180 / native 2.0815 / triplet 4.3016，低为好）。

**必须先声明这个对照的弱点**：同族那一列本身是 per-byte 口径，受同一密度混杂（`native_ar` 重复 ⇒ 少 token ⇒ 低 bpc）。所以下面只能读作「两套仪器的**排序**是否一致」，**不是量纲相同的数值比较**，也不能反过来说族外那套更干净——族外 per-token 只是避开了密度混杂这一点。

| 配对 | 同族 per-byte 谁更优 | 族外 per-token 谁更优 | G1 三类 |
|---|---|---|---|
| `broken_pair` / `fixed_pair` | fixed（3.118 < 3.854） | **broken** | **翻转** |
| `fixed_pair` / `fixed_triplet` | fixed（3.118 < 4.302） | **triplet** | **翻转** |
| `broken_pair` / `native_ar` | native（2.082 < 3.854） | **broken** | **翻转** |
| `fixed_pair` / `native_ar` | native | 不可分 | 不可分 |

三对显著的全部与同族排序**反号**，一对不可分。这不能说「族外证明 broken_pair 更好」——它说的是**同族锚给出的排序在另一族打分下不稳**，而这恰好是 `project.yaml::gaps` 第 2 条怀疑的那件事。

## 6 G2 已知偏离（不作判据，但必须报）

族外模型评的是**开放续写**的自身 per-token 惊异度；pilot 的 `true_continuation_match_rate` 评的是**对唯一一条真值的逐位置匹配**（broken_pair 9.51%、fixed_pair 7.52%）。两者不是同一问题（`project.yaml::failure_analysis` 已记）。**本切片不得据此宣称「开放生成质量改善/变差」**，只能说「在族外评分族下的相对位置」。特别地：本切片 `broken_pair` 在族外 per-token 最好，但它在 pilot 里 native 回打分 bpc 最差之一（3.854），且真实续写匹配最高——三个仪器三个说法，这本身是「单仪器不足以定质量」的证据，不是质量结论。

## 7 成本（实测，非外推）

| 项 | 实测 | 协议预估 | 偏差 |
|---|---|---|---|
| 族外前向次数 | **128**（64 条流 × 2 遍 G3.3） | 64 | 2.0× |
| 打分秒 | **478.875** | 88.5 | 5.4× |
| 总墙钟 | **965.984 s** | < 300 s | 3.2× |
| 模型加载 | **4.781 s** | 1.0 s | 4.8× |

**这是成本预估失败，如实记录**：G3.3 要求同进程再跑一遍 ⇒ 前向次数必然翻倍，协议 §4 的 64 次没算这一遍；且单条流实测远高于探针外推。它不影响判读（墙钟不进判据字段，沿用 2660 §5），但任何复用本预算的人必须用实测值。

本切片**没有**接受率/τ/1+γ，不是投机解码路径 ⇒ 不报 τ、不报 tokens-per-forward、**不得**写进 `cost_rows`（量纲不同）。

## 8 边界（写死，不许事后扩）

- 适用于：0.9M pilot teacher + 131k 两头的 20261113 四臂流 + 16 prompt × 192 byte + **这一个**族外模型（ouro-1.4b `574fa66c…`，1,434,652,673 参数，vocab 49152）。
- **不外推**到 13M/53M 主干、不外推到别的族外模型、不外推到 2670 的 char 流（`data/enwik8_full.npz` 不存在 ⇒ 206 词表流不可解码，保持未验）。
- 不宣称：开放语言质量通过/不通过、latent 机制成立、长期记忆。
- 未改 `20261113-position-alignment-pilot/`、`20261114-native-decoding-control/`、`2660`、`2670` 任何已接受文件；本切片产出只在 `20261118-thirdparty-scoring/`。

## 9 给上级的两段精确文本（**本文件不改 `project.yaml`**）

### 9.1 `gaps` 第 2 条（第 39 行）

**旧**：
```
  - "真值锚只用「另一主干 node-1」当 scorer（同族偏差未剥离）：未用族外第三方模型打分；路径 (i) 只有 13M 一种规模"
```
**建议新**：
```
  - "真值锚已部分剥离：20261113 pilot 的四臂 raw-byte 流（16 prompt × 192 byte = 12288 token）已用族外第三方模型 ouro-1.4b 独立打分，主指标 per-token NLL，四对配对中三对显著且全部与同族 per-byte 排序反号、一对不可分（见 axes/6-predict/6.3.3-latent-regression/experiments/20261118-thirdparty-scoring/REPORT.md）；该读数仅覆盖 20261113 的 raw-byte 流，2670 的 206 词表 char 流因 data/enwik8_full.npz 不存在仍不可解码、保持未验；路径 (i) 仍只有 13M 一种规模"
```

### 9.2 `method` 第 12 行里的「头尾行暴露」（E7：降级不删除）

**保留原句**「…不能单独排除native更强、预测跨度、**头尾行暴露**及生成分布偏移。」**之后追加**：
```
（族外补充读数把「头尾行暴露」降级、未关闭：r=125..127 上两个未训练尾行的 CE 无可测退化——head0@r127−r124 +0.00386 CI[−0.00506,+0.01198] 含 0、head1@r127 +0.00668 CI[−0.00012,+0.01310] 含 0，有退化的是 native 自身 +0.02757 CI[+0.01972,+0.03613] 不含 0 且幅度只有无上下文端 r0−r124（+0.16…+0.22）的 1/8…1/6；但该探针只覆盖位置维度，位置与可见历史长度在因果模型下共线，故只降级、不足以单独关闭该解释。）
```

## 10 复核入口

- 读数：`evidence/run-01/results.json`（30114 B，本文件所有数字的唯一来源）。
- 契约：`README.md` / `config.json` / `score.py` / `run.py` / `test_gates.py` / `.gitattributes` + `prereg_binding.json`（契约提交 `49bd9234`，早于本读数）。
- 门测试：`python -m unittest test_gates -v`（无 pytest）：**Ran 9 tests, OK (skipped=1)**——8 ok + 1 skipped（`test_tokenizer_density_spread` 需 transformers，在该复算解释器里 skip；密度门由 `results.json::gates` 的实测 spread 1.9855x 与 `incomparable_pairs=[]` 直接覆盖，不靠这条单测）。不得写成「9/9 PASS」。
- 复核者须自己从 `results.json` 复算至少一对 bootstrap，不得只读本文件。
