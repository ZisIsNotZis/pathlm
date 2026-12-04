"""从本实验卡目录运行：python -I -B -X utf8 check_ledger_boundary.py

这是标准库合成回归，不读取或改写历史账本、不启动模型。每次前向
平均至少发出一个 token，最多发出草稿位数加一；舍入前应拒绝越界。

此前隔离对照中，两套合法合成账本各 275 行均不变。固定父提交
f37c90b571e8b68a9ac95cf11dfbec3ec10f34e1 的一份旧账本有 16 行，
与四份已入库父输入逐行对应，均值均合法。这里只检查原有 float 转换
之后的输入；上游舍入或转换已经抹掉的越界不在范围内。不检验真实吞吐
或模型质量，也不改变直接调用算力公式的行为。
"""

import json
from pathlib import Path
import runpy
import tempfile


def main() -> None:
    rows_from = runpy.run_path(str(Path(__file__).with_name("compute_ledger.py")))["rows_from"]
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "synthetic.json"
        source.write_text(json.dumps({"checkpoint": "synthetic",
                                      "boundary_k2": {"tokens_per_forward": 3.00001}}),
                          encoding="ascii")
        try:
            rows_from(str(source.resolve()))
        except ValueError as exc:
            if str(exc) != "boundary_k2: tokens_per_forward=3.00001 outside [1, 3]":
                raise
        else:
            raise SystemExit("FAIL: out-of-range mean accepted before rounding")
    print("PASS: out-of-range mean rejected before rounding")


if __name__ == "__main__":
    main()
