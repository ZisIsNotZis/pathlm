"""后端无关的明确位置接口；本模块不导入torch或旧实验。"""
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class Prediction:
    token: int
    source_row: int
    target_position: int
    readout: str


def target_rows(i: int, j: int, sequence_length: int) -> dict:
    if i < 0 or j < 0 or i + j + 2 >= sequence_length:
        raise ValueError("future target outside sequence")
    q = i + j + 2
    return {"source_row": i, "z_row": i, "ce_position": q,
            "teacher_row": q, "teacher_visible_through": q,
            "deployment_visible_through": i, "readout": "bare_E_self"}


def emission_names(arm: str) -> tuple[str, ...]:
    return {"broken_pair": ("head0", "head1"),
            "fixed_pair": ("native", "head0"),
            "native_ar": ("native",),
            "fixed_triplet": ("native", "head0", "head1")}[arm]


def generate(prefix: Sequence[int], n_new: int,
             predict_pool: Callable[[tuple[int, ...]], dict[str, Prediction]],
             arm: str, *, allow_misaligned_diagnostic: bool = False):
    """callback仅收到当前前缀，不接收teacher/未来标签。每轮只调用一次pool。"""
    if not prefix or n_new < 0:
        raise ValueError("nonempty prefix and nonnegative length required")
    if arm == "broken_pair" and not allow_misaligned_diagnostic:
        raise ValueError("broken interface requires explicit diagnostic opt-in")
    tokens = list(prefix)
    initial_length = len(tokens)
    trace = []
    while len(tokens) - initial_length < n_new:
        source_row = len(tokens) - 1
        pool = predict_pool(tuple(tokens))
        # 断言预测池本身也按训练接口标记，不信任后端任意声明。
        for name, offset in (("native", 1), ("head0", 2), ("head1", 3)):
            p = pool[name]
            if p.source_row != source_row or p.target_position != source_row + offset:
                raise ValueError("prediction pool violates trained position interface")
        remaining = n_new - (len(tokens) - initial_length)
        emitted = []
        for slot, name in enumerate(emission_names(arm)[:remaining]):
            p = pool[name]
            actual = source_row + slot + 1
            aligned = p.target_position == actual
            if not aligned and not allow_misaligned_diagnostic:
                raise ValueError("predicted target differs from append position")
            emitted.append(p.token)
            trace.append({"round_source": source_row, "source": name,
                          "prediction_target": p.target_position,
                          "append_position": actual, "aligned": aligned})
        tokens.extend(emitted)
    return tokens[initial_length:], trace


def position_oracle(prefix: tuple[int, ...]) -> dict[str, Prediction]:
    """符号oracle：token值编码其绝对目标位置，不是学习模型。"""
    i = len(prefix) - 1
    return {name: Prediction(i + offset, i, i + offset, readout)
            for name, offset, readout in (("native", 1, "T1_E_next"),
                                        ("head0", 2, "bare_E_self"),
                                        ("head1", 3, "bare_E_self"))}
