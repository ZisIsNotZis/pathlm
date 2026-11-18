"""从事实源重建逐项决策；本文件以UTF-8落盘，不经PowerShell文本stdin传递中文。"""
from pathlib import Path
import hashlib
import json
import re
import shutil

import yaml

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

# 逐项重新阅读目的、gap、结论及四族程序后填写；不尝试解码损坏问号。
# id | 能力族 | 处理建议 | 独立价值或并入理由 | 最小判别或收口边界
ROWS = """
1.1.1|memory|保留为窗口基线|固定窗口是滚动记忆的受限强对照，旧窗口读数不能代表持续承接|在信息右移实验中按真实字节配对窗口与成熟记忆；保留固定full参照不是多种子独立基线的限制
1.1.2|resources|保留已有局部结论，暂缓新训练|当前对数距离偏置不是ALiBi长度外推，已有单点不能证明普遍改善|仅在代表系统需要长度外推时对齐训练长度与位置编码后单改偏置；当前不补无关偏置训练
1.1.3|memory|建议并入窗口与内容选择的预算契约|键数是约束而非独立算子，归入1.1.1和1.2.3的固定预算比较|在对应选法内固定真实字节和候选查找成本，不另设重复的预算处理臂；保留原证据路径
1.1.4.1|memory|核心保留|短片段carry来源敏感度没有回答跨调用状态承接、真删前缀与长期错误风险|选择一个已核成熟载体，按固定字节连续处理多段，比较full和窗口并测更新冲突、毁源及不可答
1.1.4.2|memory|保留为滚动记忆的替代载体|旧删除可见性探针不是压缩器；压缩槽相对窗口的信息保留仍有独立问题|在1.1.4.1共享任务中只选一个成熟压缩器，与同真实字节窗口比较，不能用删除低损伤验收压缩成功
1.1.4.3|memory|建议并入滚动记忆的在线选择控制|旧全窗未来query统计不可部署，归入1.1.4.1的因果驱逐对照|只用当时可见前缀产生排序，与位置规则比较；回顾性oracle另列且不得驱动在线臂
1.1.4.4|memory|保留外部检索参照，暂缓独立新训|增长外存与固定内部状态是不同承诺，检索先例不能直接算作信息右移|复用成熟检索作为记忆参照并计总外存、写入和查询成本；先核版本撤回与未来信息隔离
1.1.4.5|memory|建议并入持续信息右移的对照组|隐式传播与显式写入的差异归1.1.4.1；旧不同参数与dtype比较不等预算|在同一滚动流固定总状态字节和可达性比较，分直接可见、多跳可达与感受野外；不另训重复家族
1.2.1|resources|保留已有布局结论，暂缓新训练|固定与分层空洞质量有局部证据，稠密mask没有兑现稀疏执行|仅当代表系统需要稀疏布局时核相同可见图的成熟稀疏执行；不把旧长序列负点推广为全类失败
1.2.2|resources|保留成熟组件参照|固定起始键、完整全局语义和线性核是不同机制，不能互相否证|组件实际被选用时核因果缓存、训练健康和真实调用；当前不为补格另训线性模型
1.2.3|resources|有明确瓶颈时保留|同k下内容相对随机与位置选择的净增量仍未隔离，全QK筛选不是省计算|固定k比较最近、因果随机及内容候选，计候选生成和实际PV成本；不将窗口差全部定因为内容信号
1.2.4|resources|与层级分辨率联合去重后保留候选|内容自适应边界相对固定Hourglass才是差异，和2.3.2共享恢复接口|先核成熟因果下采样与恢复，再只改合并边界；逐原位置输出不得使用未来块摘要
2.1.1|workspace|核心保留|真正在线停止是否优于同实际预算最强固定循环仍未回答|Ouro固定次数曲线健康后，比较在线停止与开发集选定固定深度；计决策开销且测试集冻结
2.1.2|workspace|核心保留|用户跳层稳定性未由旧全算后mask建立，任意无伤仍是待检验推论|预定一个子块跳过干预，以hook证明少调用，配对测事实保留和任务风险；单配置失败不否定所有路径
2.1.3|workspace|核心保留|成熟已训循环模型可直接回答测试时多算价值，旧小模型固定训练点不能终判精化|冻结Ouro权重作1、2、4实际循环曲线，分报均值与逐题改善恶化、完整成本；Huginn作机制对照
2.2.1|workspace|条件保留为稳定性约束|受限残差可能缓解干预风险，但旧单seed终点不能识别尺度或端到端浅层效用|先由冻结路径干预找真实风险，再单改一个更新约束并匹配继续训练基线，不预先堆叠多种约束
2.2.2|workspace|保留局部判读，移出当前新训|两种跨层注意实现未获收益，活性与资源混杂仍在；不是核心代表系统必要组件|保留原有限数据和活性限制；只有提出区别于旧实现的新任务目标才重开，不机械补种子
2.2.3|workspace|保留DenseFormer机制参照|已有本地混合结果且原论文差异已核，不能把再造跨层加权和当独立贡献|若循环系统确需聚合，先对齐成熟DWA混合位置与最终读出，再说明新的风险目标；当前不重训
2.2.4|resources|保留已有质量结论，按部署需求再测|并行子层的理论依赖图不等于硬件吞吐，成熟机制本身无需重证|若实际部署选择并行组件，再在同机计资源争用和延迟；保留旧质量差不外推吞吐翻倍
2.2.5|workspace|建议并入2.1.3共享策略|共享粒度尚未建立相对循环研究的独立目标，独立补臂会重复|并入循环协议的共享参数说明，只有粒度改变能回答新问题时才立单因素对照；原身份与证据保留
2.3.1|resources|建议与3.1.4统一资源分配解释|本项只改FFN按层容量，与FFN隐藏比分配同类，未改残差宽度|以3.1.4为统一比较入口保留两组原结果，不将FFN局部判读外推成所有深度容量分配无效
2.3.2|resources|建议并入1.2.4层级分辨率候选|Hourglass已有固定缩放，尚无与动态合并分开的独立增量|在1.2.4比较固定和内容边界时统一因果移位及恢复输出；不为目录空白另训一套
3.1.1|resources|保留已有弹性宽度结论|已有部分档位而独立窄模型对照未全齐，不能把缺档判成失败|部署确需弹性宽度时才补同实际预算独立窄模型；当前保留有限覆盖，不称最优宽度已定
3.1.2|resources|建议移出当前执行，保留差异待核|尚无相对既有残差宽度研究的已核独立增量；block内部变宽不等于逐层残差变宽|由树管理核来源后并入资源机制索引；若新因果接口差异成立再开对照，不凭小尺度自动立项
3.1.3|resources|建议移出当前执行，保留问题边界|位置宽度只有锚探针，相对CoLT5内容路由的独立收益未确立|先明确位置而非内容的可识别理由；没有该差异则并入资源路由索引，不把缺处理臂当负结果
3.1.4|resources|保留已有局部结论并统一资源入口|两seed有限FFN分配已测，与2.3.1统一解释更清楚，带内不证明等效|保留配置和参数守恒限制；代表系统无对应瓶颈时不为显著性机械增加种子
3.1.5|resources|部署瓶颈出现时保留|旧全尺寸矩阵后mask不省执行，通道选择质量与真实稀疏收益必须分开|若核心模型需宽度路由，先实现矩阵切片和相同输出路径计数，再谈完整成本收益
3.2.1|workspace|保留为原生读出支持|读出重参数化有局部收益，不能证明同语义或将收益唯一归于容量|循环曲线先用同一原生头；确需适配器时另配参数与训练对照，不由hidden可读性替代任务风险
3.2.2|workspace|建议并入2.1.1退出对照|绝对浅层质量与相对末层一致率不同，属于退出验收而非另一套能力目标|在退出曲线同时报NLL、任务准确率和最终预测一致性；一种WIDE放法不能排除所有资源配置
3.2.3|resources|建议移出当前执行，保留缺臂事实|绑定与解绑是成熟问题，本地新增臂为空且没有已核独立差异|采用所选开放模型的原生读出并记录tied差异；无新目标不补U和PR空臂，也不编解绑效果
4.1|resources|保留局部结果及前提反例|归一top1任务路由梯度前提有缺陷，旧终点不是MoE整类价值判决|保留已接受梯度与曝光边界；核心目标不需新专家机制时不重训，未来必须先证有效路由
4.2|resources|建议并入4.1专家组件说明|均衡有成熟先例，池化近均匀不排除逐层坍缩，本地无均衡对照|并入专家前提与逐层曝光检查；仅有效任务路由且有独立均衡问题时另立试验，不机械补四臂
4.3|resources|建议移出当前执行并保留成熟先例|DeepSeekMoE已有粒度与共享比例消融，本地小尺度本身不构成增量|按已核原文保留机制参照；只有新目标区别于已有消融时再开，不称所有粒度问题已穷尽
5.1|resources|保留为真实存储验证|假量化往返不是持续打包KV，滚动记忆的同字节比较必须绑定实际dtype|当16GB缓存成为实测瓶颈，选成熟打包KV并在同路径测质量、常驻字节与峰值，不以标称位宽验收
5.2|resources|保留成熟部署组件，暂缓机制训练|朴素浮点重建不是成熟校准或低位部署，当前先建立bf16原生基线|仅装载成为实测瓶颈才选一个成熟校准量化器，固定校准样本与位宽，不把量化混入循环干预
5.3|resources|保留已有数值容忍度结论|解析输入流量不是峰值，旧A4失败仅属该规则与样本覆盖|当前不为核心首门加入激活量化；若带宽确为瓶颈再核真实低位算子，不把硬件未执行低位称范式失败
5.4|memory|保留替代缓存载体参照|低秩状态不自动等于语义压缩，展开重建与吸收投影有不同成本|同字节记忆比较需要此载体时，核实际潜缓存、位置编码及重建执行图；旧带内不证无损
5.5|resources|建议并入5.1格式与标尺说明|标尺摊薄属KV存储账，跨head维来自不同checkpoint不能作同权重因果旋钮|在5.1同checkpoint格式比较中保留标尺公式，不另开跨权重头维试验来声称免费收益
5.6|resources|历史组合留档，不补齐组合清单|部分窗口量化已有结果，pending检索与窗口档位不构成继续组合授权|保留已测与未测身份；只有单项核心能力成立且新组合有明确增量才另立契约，不为凑完整补臂
6.2|next|核心保留|多步head、条件链和共享树需要同流承诺及真实完整成本，已有多头不能当新发明|先复用成熟投机路线；仅对额外跨度或条件组装差异训练头，验证token流与采样分布承诺分开
6.3.1|next|核心非AR代表保留|旧25%条件CE没有回答全mask生成，成熟MDLM可提供有效已训起点|先原采样器复现，再两个预定K预算比较同任务生成质量与实际成本；不同信息集不作范式输赢
6.3.2|next|建议并入6.3.1条件生成分支|一次填空是特定输出承诺，和多步去噪共享条件信息与位置布局问题|同信息集的连续后缀与随机填空分别测，K等于1可作分支，不另训泛化的填空家族凑格
6.3.3|next|核心保留，局部接线问题已答|新两槽接线改善同前缀预测，原生与候选生成仍退化，不能终判latent能力|先完成限额原生解码诊断，随后用健康开放teacher匹配尾行暴露；直接生成与验证草稿分开验收
6.4|workspace|保留为动态路径和反馈接口|异构退出KV缺层与跨token反馈载体是不同问题，旧提交结果未验收完整连续回路|动态停止先对齐缓存和位置；latent、logits、softmax及离散反馈各自明确映射与训练暴露，不混作同臂
9.1|workspace|核心保留|正确概率不是多算边际收益，固定候选代理包络不是实际调度优胜|只用决策前可见信号并计词表与门成本，同平均实际预算比较最强固定循环；校准好不自动验收收益
9.2|workspace|建议并入2.1.3精化与6.4反馈接口|同token重复和跨token回送分别归循环及反馈接口，旧局部重建负点不能否证一般推断|同token先复用成熟core，跨token分别定义四种载体；一次只改一个接口并匹配暴露训练，保留原负结果边界
"""


def main():
    target = OUT / "coverage.json"
    bad = OUT / "coverage-corrupt-before-repair.json"
    if not bad.exists():
        shutil.copyfile(target, bad)
    decisions = {}
    for line in ROWS.strip().splitlines():
        fields = line.split("|")
        assert len(fields) == 5, fields
        assert fields[0] not in decisions, fields[0]
        decisions[fields[0]] = fields[1:]
    items = []
    for source in sorted((ROOT / "axes").glob("**/project.yaml")):
        raw = source.read_bytes()
        doc = yaml.safe_load(raw.decode("utf-8"))
        family, disposition, reason, minimum = decisions.pop(doc["id"])
        # 必须真正读取现行字段，不从问号残片猜回内容。
        assert all(k in doc for k in ("purpose", "gap", "conclusion", "status")), source
        items.append({
            "id": doc["id"], "source": source.relative_to(ROOT).as_posix(),
            "source_sha256_at_analysis": hashlib.sha256(raw).hexdigest(),
            "capability_family": family,
            "proposed_disposition": disposition,
            "independent_value_or_merge_reason": reason,
            "smallest_discriminator_or_closure": minimum,
            "decision_status": "研究级建议；树管理尚未执行，未把建议当实测结论",
        })
    assert not decisions, decisions
    data = {"scope": "截至2026-11-14的逐项研究程序建议；不替代project.yaml当前事实与状态",
            "model_run": False, "items": items, "count": len(items)}
    target.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    reread = json.loads(target.read_bytes().decode("utf-8"))
    columns = ("proposed_disposition", "independent_value_or_merge_reason",
               "smallest_discriminator_or_closure", "decision_status")
    failures = []
    for item in reread["items"]:
        for column in columns:
            value = item[column]
            if not re.search(r"[\u3400-\u9fff]", value) or "?" in value or "\ufffd" in value:
                failures.append([item["id"], column])
    assert not failures, failures
    assert len(items) == len({i["id"] for i in items}) == 46
    # 同类扫描只读三份atlas与本切片文本，不把正常问号全当错误。
    scan = {}
    for name in ("atlas/design.md", "atlas/research-map.md", "atlas/triage.md"):
        raw = (ROOT / name).read_bytes()
        text = raw.decode("utf-8", errors="strict")
        scan[name] = {"han_chars": len(re.findall(r"[\u3400-\u9fff]", text)),
                      "question_runs": len(re.findall(r"\?{3,}", text)),
                      "replacement_chars": text.count("\ufffd"),
                      "sha256": hashlib.sha256(raw).hexdigest()}
    assert all(v["question_runs"] == v["replacement_chars"] == 0 for v in scan.values()), scan
    verification = {
        "source_count": 46, "unique_ids": 46,
        "source_id_set_equal": True, "decision_columns": list(columns),
        "han_rows_per_column": {k: 46 for k in columns},
        "damaged_or_placeholder_decision_fields": failures,
        "distinct_reasons": len({i["independent_value_or_merge_reason"] for i in items}),
        "distinct_minimums": len({i["smallest_discriminator_or_closure"] for i in items}),
        "scope_has_han": bool(re.search(r"[\u3400-\u9fff]", reread["scope"])),
        "bad_preimage_sha256": hashlib.sha256(bad.read_bytes()).hexdigest(),
        "coverage_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "atlas_encoding_scan": scan, "model_run": False,
        "independent_review": "待新的fresh复核；此文件仅记录执行自检",
    }
    (OUT / "repair-verification.json").write_bytes(
        (json.dumps(verification, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"items": len(items), "bad_fields": failures,
                      "distinct_reasons": verification["distinct_reasons"],
                      "atlas_bad_runs": sum(v["question_runs"] for v in scan.values())}))


if __name__ == "__main__":
    main()
