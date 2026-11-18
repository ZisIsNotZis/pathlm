"""协议门的 CPU 可失败检验（不加载预训练权重，不发 GPU 信号）。

设计立场：每一条都用 Fake 模型或纯数据构造真跑，说清楚
“过了 ⇒ 什么被护住”，“不过 ⇒ 进卡会怎么错”。

用法（用带 torch 的解释器）：
  venv310-cu128\\Scripts\\python.exe -X utf8 cpu-gates.py
"""
import json
import sys
import traceback
from pathlib import Path

EXP = Path(__file__).resolve().parents[2] / "experiments/20261114-rolling-memory-control"
sys.path.insert(0, str(EXP))

RESULTS = []


def gate(name, protects):
    def wrap(fn):
        try:
            detail = fn()
            RESULTS.append({"gate": name, "status": "PASS", "protects": protects,
                            "detail": detail})
        except AssertionError as exc:
            RESULTS.append({"gate": name, "status": "FAIL", "protects": protects,
                            "detail": str(exc)})
        except Exception:
            RESULTS.append({"gate": name, "status": "ERROR", "protects": protects,
                            "detail": traceback.format_exc(limit=3)})
        return fn
    return wrap


def fake(first=1.0, mutate=False, leak=False):
    import torch

    class Out(dict):
        def __getattr__(self, k):
            return self[k]

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, ids, softprompt=None, **kw):
            if leak:
                self.retained = ids
            if mutate and softprompt is not None:
                softprompt.add_(7)
            base = ids.float().sum() * first
            hidden = torch.ones(1, ids.shape[1] + 3, 4) * base
            if softprompt is not None:
                hidden = hidden + softprompt.sum()
            return Out(logits=torch.arange(32).float().expand(1, ids.shape[1], 32).clone(),
                       softprompt=hidden[:, -3:],
                       past_key_values={"past_key_values": ((hidden[:, :2], hidden[:, :2]),)})

    return Fake()


@gate("G1 causal-isolation-future-input",
      "改未来段内容不得改变此前已产出的 state（否则跨调用状态里混进了不可得信息）")
def g1():
    from rolling import Adapter, digest
    ok = []
    for future in ([9, 9, 9], [1, 2, 3], [700, 701]):
        adapter = Adapter(fake(), summary_length=3)
        s1, _ = adapter.ingest([4, 5, 6], adapter.reset("doc"))
        h_first = digest(s1.summary)
        s2, _ = adapter.ingest(future, s1)
        ok.append((h_first, s2.chunks))
    hashes = {h for h, _ in ok}
    assert len(hashes) == 1, f"第一段 state 随未来段变化：{hashes}"
    return {"first_chunk_state_hashes": sorted(hashes), "future_variants": 3}


@gate("G2 query-does-not-touch-state",
      "只读查询分支不得回写主流（否则反复问答会刷新记忆却宣称未提示）")
def g2():
    from rolling import Adapter, State, digest
    adapter = Adapter(fake(mutate=True), summary_length=3)
    import torch
    state = State(torch.ones(1, 3, 4), "doc", 1)
    before = digest(state.summary)
    adapter.score([1, 2], [[4], [5]], state)
    adapter.score([7], [[8], [9], [10]], state)
    assert digest(state.summary) == before, "query 改变了父 state"
    return {"state_hash_stable": before[:12]}


@gate("G3 update-really-happens",
      "不同写入内容必须产出不同后继 state（否则'更新'从未发生，撤回读数无意义）")
def g3():
    from rolling import Adapter, digest
    adapter = Adapter(fake(), summary_length=3)
    a, _ = adapter.ingest([4, 5, 6], adapter.reset("doc"))
    b, _ = adapter.ingest([7, 8, 9], adapter.reset("doc"))
    assert digest(a.summary) != digest(b.summary), "不同写入得到同一 state"
    assert a.chunks == 1 and b.chunks == 1
    return {"distinct_writes_distinct_state": True}


@gate("G4 reset-is-pure",
      "reset 必须回到无状态，不能泄漏上一次流的残留")
def g4():
    from rolling import Adapter, digest
    adapter = Adapter(fake(), summary_length=3)
    dirty, _ = adapter.ingest([1, 2, 3], adapter.reset("docA"))
    assert digest(dirty.summary) is not None
    fresh = adapter.reset("docB")
    assert fresh.summary is None and fresh.chunks == 0
    assert digest(fresh.summary) is None
    return {"reset_summary_is_none": True, "reset_document_id": fresh.document_id}


@gate("G5 boundary-state-really-cleared",
      "'每边界清空'臂的输入必须与'两段承接'臂不同，否则两臂读数不可分离")
def g5():
    from rolling import Adapter, digest
    pieces = [[4, 5, 6], [7, 8, 9]]
    carried = Adapter(fake(), summary_length=3)
    state = carried.reset("s")
    for p in pieces:
        state, _ = carried.ingest(p, state)
    h_carry = digest(state.summary)

    cleared = Adapter(fake(), summary_length=3)
    last = None
    for p in pieces:
        last, _ = cleared.ingest(p, cleared.reset("r"))   # 与 run.py 的 reset 臂逐步一致
    h_clear = digest(last.summary)
    assert h_carry != h_clear, "reset 臂与 streamed 臂终态相同：没有隔离出跨段承接"
    assert state.chunks == 2 and last.chunks == 1
    return {"carry_chunks": state.chunks, "reset_chunks": last.chunks,
            "state_hashes_differ": True}


@gate("G6 donor-arm-really-destroys-source",
      "配对换来源臂必须真的改摄入事实；否则'donor ≈ streamed'把毁源读数稀释成零")
def g6():
    from tasks import EVENTS, cohort
    rows = cohort("dev", 16)
    broken = []
    for i, item in enumerate(rows):
        if item["chunks"] == item["donor_chunks"]:
            broken.append({"index": i, "event": item["private"]["event"],
                           "reason": "donor_chunks 与被毁前逐字节相同"})
    assert not broken, f"{len(broken)}/16 条流的 donor 臂 === streamed 臂：{broken}"
    return {"donor_breaks_source_for_all_dev": True}


@gate("G7 absent-event-donor-is-identical",
      "（登记已知缺陷，预期 FAIL）absent 事件上 first='' 使替换不命中 ⇒ donor 臂退化为 streamed")
def g7():
    from tasks import cohort
    rows = [r for r in cohort("dev", 16) if r["private"]["event"] == "absent"]
    identical = sum(r["chunks"] == r["donor_chunks"] for r in rows)
    assert identical == 0, (f"absent 事件 {identical}/{len(rows)} 条的 donor_chunks 与 chunks 完全相同；"
                            "这些流上 donor 臂是 streamed 的精确副本，毁源对照失效")
    return {"absent_n": len(rows), "identical": identical}


@gate("G8 released-storages-after-ingest",
      "ingest 后旧输入/中间张量/旧 summary 必须无可达引用（否则前缀并未物理释放）")
def g8():
    from rolling import Adapter
    adapter = Adapter(fake(), summary_length=3)
    state, audit = adapter.ingest([1, 2, 3], adapter.reset("d"))
    state, audit2 = adapter.ingest([4, 5], state)
    assert audit2["old_tensors_alive"] == 0, audit2["old_tensors_alive"]
    assert audit2["old_storages_alive"] == 0, audit2["old_storages_alive"]
    assert audit2["state"]["unique_storage_bytes"] == 3 * 4 * 4, audit2["state"]
    return {"state_bytes": audit2["state"]["unique_storage_bytes"],
            "forward_transient_bytes": audit2["forward_transient_storages"]["unique_storage_bytes"]}


@gate("G9 leak-detector-actually-fires",
      "（反向对照）实现若被植入'模型保留输入'，存储门必须变红")
def g9():
    from rolling import Adapter
    adapter = Adapter(fake(leak=True), summary_length=3)
    try:
        adapter.ingest([1, 2], adapter.reset("d"))
    except AssertionError:
        return {"planted_leak_detected": True}
    raise AssertionError("植入了保留输入，存储门却放行：门是空转的")


@gate("G10 test-split-has-runtime-fence",
      "确认集必须有一条运行路径级的硬拒绝：'没被调用'不等于'不能被调用'")
def g10():
    from tasks import cohort
    rejected = []
    for n in (32, 4):
        try:
            cohort("test", n)
        except PermissionError:
            rejected.append(n)
    assert len(rejected) == 2, (f"cohort('test', n) 在没有 unlock_confirmation 时仍可调用（n={rejected}）。"
                               "确认集只靠当前调用图，不是门的保证")
    # 显式解锁仍可用（确认阶段入口），且 dev 不受影响。
    assert len(cohort("test", 4, unlock_confirmation=True)) == 4
    assert len(cohort("dev", 4)) == 4
    return {"rejected_without_unlock": rejected, "unlock_still_works": True}


@gate("G11 budget-timeout-propagates",
      "超时必须抛出去而不是被吞，且不得产出被替换的新 state")
def g11():
    from rolling import Adapter

    class Budget:
        def __init__(self):
            self.calls = 0

        def __call__(self):
            self.calls += 1
            if self.calls > 1:
                raise TimeoutError("root five-minute GPU stage exhausted")

    adapter = Adapter(fake(), summary_length=3, deadline=Budget())
    first, _ = adapter.ingest([1, 2], adapter.reset("d"))
    try:
        adapter.ingest([3], first)
    except TimeoutError:
        assert first.chunks == 1, "超时路径改动了 state"
        return {"timeout_raised": True, "state_unchanged_chunks": first.chunks}
    raise AssertionError("deadline 触发后 ingest 未抛 TimeoutError")


@gate("G12 health-fail-stops-before-long-arms",
      "健康门不过时必须提前停，且不得留下长记忆臂摘要")
def g12():
    from tasks import summarize
    rows = [{"event": e, "prediction": "unknown",
             "gold": "unknown" if e in ("absent", "retracted") else "red"}
            for e in ("unchanged", "updated", "retracted", "absent") for _ in range(4)]
    s = summarize(rows)
    assert not s["health_pass"]
    src = (EXP / "run.py").read_text(encoding="utf8")
    marker = 'payload["stop_reason"] = "short_same_weight_task_unhealthy_no_long_memory_claim"'
    assert marker in src, "健康门失败后没有明确的提前停标记"
    return {"always_unknown_health_pass": s["health_pass"], "stop_marker": True}


@gate("G13 full-context-length-vs-512",
      "短满上下文臂必须落在 512 输入上限内；超限会被 assert 挡住（需 tokenizer 复核真实长度）")
def g13():
    from tasks import cohort
    rows = cohort("dev", 16)
    longest = max(len("".join(r["chunks"]) + r["private"]["query"]) for r in rows)
    return {"longest_full_context_chars": longest,
            "note": "字符数不是 token 数；token 数需本地 tokenizer（venv310-cu128 缺 transformers）"}


def main():
    import torch
    torch.set_num_threads(1)
    summary = {}
    for row in RESULTS:
        summary.setdefault(row["status"], [])
        summary[row["status"]].append(row["gate"])
    print(json.dumps({"gates": RESULTS, "summary": summary}, ensure_ascii=False, indent=2))
    out = Path(__file__).resolve().parent / "cpu-gates-result.json"
    out.write_text(json.dumps({"gates": RESULTS, "summary": summary},
                              ensure_ascii=False, indent=2), encoding="utf8")
    print("\nwrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
