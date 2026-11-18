"""只接当前片段/显式状态；不保存输入、模型输出或查询历史。"""
from dataclasses import dataclass
import gc
import hashlib
import math
import weakref


def tensor_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensor_tree(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from tensor_tree(item)


def storage_inventory(tensors):
    unique = {}
    for tensor in tensors:
        s = tensor.untyped_storage()
        key = (str(tensor.device), s._cdata)
        unique[key] = {"device": str(tensor.device), "storage_id": s._cdata,
                       "bytes": s.nbytes()}
    return {"unique_storage_bytes": sum(x["bytes"] for x in unique.values()),
            "storages": list(unique.values())}


def digest(tensor):
    if tensor is None:
        return None
    # dtype无关的逐字节指纹；BF16不经numpy dtype转换。
    import torch
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class State:
    summary: object
    document_id: str
    chunks: int


class Adapter:
    def __init__(self, model, *, summary_length=50, deadline=lambda: None):
        self.model = model
        self.summary_length = summary_length
        self.deadline = deadline

    def reset(self, document_id):
        return State(None, document_id, 0)

    def ingest(self, token_ids, state):
        import torch
        from torch.multiprocessing.reductions import StorageWeakRef
        self.deadline()
        device = next(self.model.parameters()).device
        ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        prior = None if state.summary is None else state.summary.detach().clone().contiguous()
        tensors = [ids] + ([] if prior is None else [prior])
        with torch.inference_mode():
            out = self.model(ids, softprompt=prior, output_softprompt=True,
                             use_cache=False, output_hidden_states=False,
                             output_attentions=False, return_dict=True)
            tensors.extend(tensor_tree(dict(out)))
            summary = out.softprompt.detach().clone().contiguous()
            assert summary.shape[:2] == (1, self.summary_length)
            own_bytes = summary.numel() * summary.element_size()
            assert summary.storage_offset() == 0
            assert summary.untyped_storage().nbytes() == own_bytes
            # inference_mode下._base可能为空，仍必须核storage身份。
            assert summary.untyped_storage()._cdata != out.softprompt.untyped_storage()._cdata
            allowed = set() if state.summary is None else {state.summary.untyped_storage()._cdata}
            refs = [weakref.ref(t) for t in tensors
                    if t.untyped_storage()._cdata not in allowed]
            storages = {t.untyped_storage()._cdata: StorageWeakRef(t.untyped_storage())
                        for t in tensors if t.untyped_storage()._cdata not in allowed}
            transient = storage_inventory(tensors)
            output_hash = digest(out.softprompt)
        del out, ids, tensors, prior
        gc.collect()
        alive_tensors = sum(r() is not None for r in refs)
        alive_storages = sum(not r.expired() for r in storages.values())
        assert alive_tensors == 0 and alive_storages == 0, (alive_tensors, alive_storages)
        assert digest(summary) == output_hash
        result = State(summary, state.document_id, state.chunks + 1)
        return result, {"state": storage_inventory([summary]),
                        "shape": list(summary.shape), "dtype": str(summary.dtype),
                        "state_sha256": output_hash,
                        "forward_transient_storages": transient,
                        "old_tensors_alive": alive_tensors,
                        "old_storages_alive": alive_storages}

    def score(self, prefix_ids, candidate_ids, state):
        """固定token边界的完整候选串条件log概率；不修改摄入state。"""
        import torch
        from torch.multiprocessing.reductions import StorageWeakRef
        if not prefix_ids or not candidate_ids or any(not x for x in candidate_ids):
            raise ValueError("nonempty prefix/candidates required")
        if len({len(x) for x in candidate_ids}) != 1:
            raise ValueError("candidate token lengths differ; no implicit normalization")
        before = digest(state.summary)
        scores = []
        device = next(self.model.parameters()).device
        for answer in candidate_ids:
            self.deadline()
            # 每候选重新clone；即便模型错误地原位写，主state也不受污染。
            branch = None if state.summary is None else state.summary.detach().clone().contiguous()
            ids = torch.tensor([prefix_ids + answer], dtype=torch.long, device=device)
            with torch.inference_mode():
                out = self.model(ids, softprompt=branch, output_softprompt=False,
                                 use_cache=False, output_hidden_states=False,
                                 output_attentions=False, return_dict=True)
                start = len(prefix_ids) - 1
                logits = out.logits[0, start:start + len(answer)].float()
                logp = torch.log_softmax(logits, dim=-1)
                target = torch.tensor(answer, dtype=torch.long, device=device)
                score = logp.gather(1, target[:, None]).sum().item()
                assert math.isfinite(score)
                scores.append(score)
                transient = [ids, logits, logp, target] + list(tensor_tree(dict(out)))
                if branch is not None:
                    transient.append(branch)
                refs = [weakref.ref(t) for t in transient]
                stores = {t.untyped_storage()._cdata: StorageWeakRef(t.untyped_storage()) for t in transient}
                del transient
            del out, logits, logp, target, ids, branch
            gc.collect()
            assert all(r() is None for r in refs), "query tensor retained"
            assert all(r.expired() for r in stores.values()), "query storage retained"
        assert digest(state.summary) == before, "query contaminated ingest state"
        maximum = max(scores)
        weights = [math.exp(s - maximum) for s in scores]
        total = sum(weights)
        return {"log_scores": scores, "closed_probabilities": [w / total for w in weights],
                "state_sha256_before": before, "state_sha256_after": digest(state.summary),
                "query_old_storages_alive": 0}
