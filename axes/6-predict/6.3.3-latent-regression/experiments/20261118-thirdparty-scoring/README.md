# 族外第三方独立打分：四臂开放续写的族外相对排序

人话摘要：20261113 pilot 的四臂开放续写目前只被同族仪器打过分数（pilot 自己的 teacher/头，以及 `project.yaml` 记的另一主干 node-1）。同族打分有偏差，所以 `conclusion` 里「开放生成质量不下结论」的理由恰好就是这一条。本实验只换打分器：把 20261113 已落盘的 64 条 192-byte 流原封不动地交给一个族外模型（ouro-1.4b，已在本机），用它的 per-token 交叉熵重新排一次序。不重训、不重跑生成、不下载权重、不用 GPU。

**它回答什么**：在这一个族外评分族下，四臂的相对位置；与同族排序同向、翻转还是不可分。
**它不回答什么**：开放语言质量是否通过（族外打分不是真值）、latent 机制是否成立、长期记忆、以及 13M/2670 那批（它们的词表流因 `data/enwik8_full.npz` 缺失不可解码）。

## 唯一干预与父输入

唯一自变量 = **打分器身份**（同族 → 族外 ouro-1.4b）。其余全部固定，且以内容 hash 冻结在 `config.json::frozen`：

- 输入流：父实验 `20261113-position-alignment-pilot/evidence/raw/evaluate-s0/results.json` 的 `streams[*].arms[arm].tokens`，16 prompt × 4 臂 × 192 byte = 12288 token；文件 hash `0c9a0d43…df48`。
- 词表/解码：`raw_byte_id`，token id 即原始 byte，`bytes(tokens)` 直得原文。
- teacher 快照内容 hash `c5a3e04c…67db7`，heads 快照内容 hash `a5782ad4…be578d`，且 heads 绑定同一 teacher hash。三者在本实验中**只读复算**，用来证明冻结资产没被换；它们不参与打分。
- 族外模型 `.tmp/ouro-1.4b/574fa66c…`，1,434,652,673 参数，vocab 49152，自身 tokenizer。

不加载未来头、不改路径、不定温度网格、不做采样。本实验只调 `model(ids[:-1])` 一次前向取 logits。

## 预定观测与统计单位

**主指标 = per-token NLL（nats/token）**，配对口径逐 prompt 计算。
必须用 per-token 的理由已被实测钉住（G0，见下）：同一 192 byte 下退化越重的流被分词成**越少** token（native_ar 49 tok vs fixed_triplet 115 tok），所以「总 bits / 192 byte」会把重复文本判成显著更好。`results.json` 里 per-byte 数字只存在 `contrasts_per_byte_SECONDARY_NOT_PRIMARY`，仅为 G0 的反证材料存留。

统计单位是 **prompt**（n=16），不是 64 条流：先算每 prompt 的配对差，再对 16 个 prompt 做 2000 次 bootstrap（seed 20261118）。逐 prompt 差值全部保留在 `per_prompt_diffs`。

**判定三类，照抄进 analysis**：`excludes_zero`（区间不含 0）/ `includes_zero`（含 0）/ `degenerate_all_equal`（所有配对差完全相等 ⇒ 区间宽为 0，不得据此判显著）。**CI 含 0 不得写成「两臂等效」**（`project.yaml::falsification`）。不借用 0.014 bpc 带（量纲不同，`project.yaml::objective_criteria`）。

**已知偏离必须报**：族外模型评开放续写，pilot 的 `true_continuation_match_rate` 评对唯一真值的逐位置匹配，两者不是同一问题（`project.yaml::failure_analysis`）。本实验不得据此宣称「质量改善/变差」。

## 运行门、预算与失败

顺序不可换，任一不过即 `SystemExit` 停，不写判读：

| 门 | 内容 |
|---|---|
| G3.1 | teacher/heads 内容 hash 与 heads 绑定 teacher hash 均等于 `config.json::frozen`，否则停（冻结资产被换） |
| G3.2 | 16 stream × 4 臂，逐条 `len(tokens)==192`，总数 12288 |
| G0 | `utf8_replace_count` 全 0；tokenizer 往返精确；报分词密度及其臂间比（> 2 倍的配对单列 `density_comparable=false`） |
| G3.3 | 同进程再跑一遍打分，per-token NLL 逐位相等（族外前向无采样）；不等即停 |
| G1 | 只在以上都过后才算 4 个配对的 bootstrap 与三类判定 |

**预算**：纯 CPU，**不取 GPU 锁、不占 GPU 排队位次**。实测成本进 `results.json::cost`（族外前向次数、打分秒、总墙钟、加载秒），外推值不进结果。墙钟只进 `run_log`，不进判据字段（沿用 2660 §5 纪律）。

**失败处理**：任何门失败保留已落盘证据与原异常，不删 prompt、不改规则宣布完成。

## 预登记与产物

绑定文件（本目录，全部 LF）：`README.md`、`config.json`、`score.py`、`run.py`、`test_gates.py`、`.gitattributes`。本阶段前尚未生成 `prereg_binding.json`，由 root 在真实时间绑定时产出并单独本地提交；本目录代码提交须早于 `evidence/run-01/results.json` 提交。

本阶段前`evidence/run-01/results.json` 尚未生成，运行后由 `run.py --out evidence/run-01` 产出，另一次 commit。`analysis.md` 非本阶段产物。

数据与权重不复制入库；权重 hash 记在 `config.json::thirdparty` 与本文件。

## 边界（写死，不许事后扩）

- 不改 `20261113-position-alignment-pilot/`、`20261114-native-decoding-control/`、`2660`、`2670` 任何已接受文件。
- 不重训、不重跑生成、不下载大模型、不装包、不 publish。
- 结论只适用：0.9M pilot teacher + 131k 两头 + 16 prompt × 192 byte + 该族外模型。不外推到 13M/53M，不外推到别的族外模型。
- 本交付是**模型自测，不是真人验收**。
