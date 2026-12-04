"""在本卡目录运行：python -I -B -X utf8 check_band_coverage.py

只需本脚本及同目录的 run.py、win_arms.py 和 Python 标准库。
回放真实汇总代码和合成逐窗口读数；不启动模型、不读写历史归档。
完全缺臂对照只验证汇总行为，不主张正常运行或历史曾进入该状态。
"""

import ast
from pathlib import Path
import runpy
from types import SimpleNamespace


PAIRS = (("full", "win32"), ("win32", "win32_int8"), ("full", "win32_int8"))


def require(ok, detail):
    if not ok:
        raise SystemExit(f"FAIL: {detail}")


def load_ranking(card):
    """抽取主流程中不依赖模型或写盘的五条汇总语句。"""
    source = card / "run.py"
    tree = ast.parse(source.read_bytes(), filename=str(source))
    bodies = [node.body for node in ast.walk(tree)
              if isinstance(node, ast.If) and ast.unparse(node.test) == "do_band and (not args.smoke)"]
    require(len(bodies) == 1, "ranking branch not unique")
    body = bodies[0]
    starts = [i for i, node in enumerate(body) if isinstance(node, ast.Assign)
              and [ast.unparse(target) for target in node.targets] == ["pairs"]]
    require(len(starts) == 1, "pair plan not unique")
    block = body[starts[0]:starts[0] + 5]
    targets = [[ast.unparse(target) for target in n.targets] for n in block
               if isinstance(n, ast.Assign)]
    require(targets == [["pairs"], ["paired"], ["single"], ["std_met"], ["res['ranking_band']"]],
            "ranking assignments changed")
    require(tuple(ast.literal_eval(block[0].value)) == PAIRS, "pair plan changed")
    code = compile(ast.Module(body=block, type_ignores=[]), str(source), "exec")
    helpers = runpy.run_path(str(card / "win_arms.py"))
    wa = SimpleNamespace(paired_band=helpers["paired_band"], single_arm_band=helpers["single_arm_band"])

    def ranking(cfg, bpc_by_seed):
        ev = cfg["eval"]
        seeds = [ev["window_seed"], *ev["band_extra_seeds"]]
        scope = dict(cfg=cfg, seeds=seeds, bb={"bpc_by_seed": bpc_by_seed}, wa=wa, res={})
        exec(code, scope)
        return scope["res"]["ranking_band"]

    return ranking


def main():
    rank = load_ranking(Path(__file__).resolve().parent)
    cfg = {"eval": {"window_seed": 1, "band_extra_seeds": [2, 3, 4, 5], "band_n_batches": 1}}
    values = {arm: {str(seed): 1 + offset * seed / 128 for seed in range(1, 6)}
              for offset, arm in enumerate(("full", "win32", "win32_int8"), start=1)}
    for n, counts, met in ((5, (5, 5, 5), True), (4, (5, 4, 4), False), (0, (5, 0, 0), False)):
        payload = {**values, "win32_int8": dict(list(values["win32_int8"].items())[:n])}
        got = rank(cfg, payload)
        rows = [(row["pair"], row["n_windows"]) for row in got["paired"]]
        expected_rows = [(f"{b} - {a}", count) for (a, b), count in zip(PAIRS, counts) if count]
        require(rows == expected_rows, f"{counts}: pair rows {rows}")
        require(got["standard_met"] is met, f"{counts}: whole table standard_met={got['standard_met']}")
        require(got["in_force"].startswith("配对带" if met else "单臂跨窗口极差"),
                f"{counts}: wrong uncertainty band")
        print(f"PASS: {counts} -> standard_met={met}")


if __name__ == "__main__":
    main()
