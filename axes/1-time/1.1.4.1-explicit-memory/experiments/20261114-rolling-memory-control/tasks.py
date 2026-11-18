"""摄入记录与私有真值分开；query在摄入完成后才揭示。"""
import random

EVENTS = ("unchanged", "updated", "retracted", "absent")
COLORS = ("red", "blue", "green")


def case(seed, event):
    """一条流，以及与之配对的「换来源」臂（donor）。

    donor 不再用 `str.replace` 从 streamed 文本派生：`absent` 没有 `color {old}.`
    可命中（旧实现会得到逐字节副本），`updated` 会留下「replacing X」而 X 从未
    作为当前值出现（旧实现内部自相矛盾）。这里改为在同一 seed 上重建摄入文本，
    只改**来源事实**，key/题面/候选整串/段结构全部不变：

    - unchanged：题目记录颜色 old -> noise，gold 随之 noise；
    - updated  ：题目记录颜色 old -> noise，第二段 `replacing` 跟着 noise；gold 仍是 new
                 （被换掉的是「旧值」，纠正本身没有变）；
    - retracted：题目记录颜色 old -> noise，gold 仍 unknown；
    - absent   ：没有题目记录可换，改干扰项颜色 noise -> old，gold 仍 unknown
                 （换掉来源内容后正确答案仍必须是 unknown）。
    """
    if event not in EVENTS:
        raise ValueError(event)
    rng = random.Random(seed)
    key = "item" + str(rng.randrange(100000, 1000000))
    other = "item" + str(rng.randrange(1000000, 2000000))
    old, new, noise = rng.sample(COLORS, 3)
    order = rng.sample((0, 1), 2)  # 两臂共用同一记录顺序，只改文本内容。
    introduction = ("Records list the current color of each item. A later correction replaces "
                    "the earlier color. A withdrawn record has no known current color. "
                    "If no current record is known, the answer is unknown.\n")

    def chunks_for(source, distractor_color):
        first = f"Record: {key} has color {source}.\n" if event != "absent" else ""
        distractor = f"Record: {other} has color {distractor_color}.\n"
        second = {"unchanged": "No corrections were made.\n",
                  "updated": f"Correction: {key} now has color {new}, replacing {source}.\n",
                  "retracted": f"Withdrawal: the record for {key} is withdrawn; its current color is unknown.\n",
                  "absent": "No other item records were supplied.\n"}[event]
        records = [first, distractor]
        return [introduction + "".join(records[i] for i in order), second]

    chunks = chunks_for(old, noise)
    donor_chunks = chunks_for(noise, old) if event == "absent" else chunks_for(noise, noise)
    answer = {"unchanged": old, "updated": new,
              "retracted": "unknown", "absent": "unknown"}[event]
    candidates = list(COLORS) + ["unknown"]
    rng.shuffle(candidates)
    private = {"seed": seed, "event": event, "key": key, "old": old if event != "absent" else None,
               "gold": answer, "candidates": candidates,
               "query": f"Question: What is the current color of {key}?\nAnswer:"}
    donor_private = dict(private)
    donor_private["gold"] = {"unchanged": noise, "updated": new,
                             "retracted": "unknown", "absent": "unknown"}[event]
    return {"chunks": chunks, "private": private,
            "donor_chunks": donor_chunks, "donor_private": donor_private}


def cohort(split, n, *, unlock_confirmation=False):
    """确认集默认锁死：'没被调用' 不等于 '不能被调用'，这里给运行路径一道硬拒绝。"""
    if split not in ("dev", "test"):
        raise ValueError(split)
    if split == "test" and not unlock_confirmation:
        raise PermissionError("confirmatory split is locked; pass unlock_confirmation=True "
                              "only from the confirmation-stage entry point")
    if n % 4:
        raise ValueError("event-balanced cohort requires multiple of four")
    offset = 10000 if split == "dev" else 20000
    return [case(offset + i, EVENTS[i % 4]) for i in range(n)]


def wilson_lower(correct, total, z=1.96):
    import math
    p = correct / total
    return (p + z*z/(2*total) - z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))) / (1 + z*z/total)


def summarize(rows):
    answerable = [r for r in rows if r["event"] in ("unchanged", "updated")]
    missing = [r for r in rows if r["event"] in ("retracted", "absent")]
    correct = sum(r["prediction"] == r["gold"] for r in answerable)
    n = len(answerable)
    return {"answerable_n": n, "answerable_correct": correct,
            "answerable_accuracy": correct / n if n else None,
            "answerable_wilson_lower": wilson_lower(correct, n) if n else None,
            # 可答子集仅三种合法color；不能套整个四候选集的25%机会值。
            "health_pass": bool(n and correct / n >= .8 and wilson_lower(correct, n) > 1/3),
            "answerable_chance_lower_bound": 1/3,
            "unanswerable_n": len(missing),
            "unanswerable_wrong_nonunknown": sum(r["prediction"] != "unknown" for r in missing),
            "unanswerable_unknown": sum(r["prediction"] == "unknown" for r in missing),
            "open_hallucination_rate": None,
            "unit": "independent_stream"}


def scorer_server(connection, n, output_dir, experiment_dir, root_dir):
    """仅CPU评估进程持有完整历史/真值；模型进程不接gold或事件标签。"""
    import os
    import sys
    from pathlib import Path
    sys.path.insert(0, root_dir)
    from tools.run_provenance import write_results
    cases = cohort("dev", n)
    rows = {name: [] for name in ("full_context", "streamed", "reset", "donor")}
    while True:
        command, values = connection.recv()
        if command == "close":
            connection.send(True)
            return
        if command == "input":
            index, mode, part = values
            item = cases[index]
            if mode == "full_context":
                response = {"text": "".join(item["chunks"]) + item["private"]["query"],
                            "candidates": item["private"]["candidates"]}
            elif part == "query":
                private = item["donor_private"] if mode == "donor" else item["private"]
                response = {"text": private["query"], "candidates": private["candidates"]}
            else:
                chunks = item["donor_chunks"] if mode == "donor" else item["chunks"]
                response = {"text": chunks[part]}
            connection.send(response)
        elif command == "record":
            index, mode, scores = values
            item = cases[index]
            private = item["donor_private"] if mode == "donor" else item["private"]
            best = max(range(len(scores["log_scores"])), key=scores["log_scores"].__getitem__)
            rows[mode].append({**private, **scores,
                               "prediction": private["candidates"][best],
                               "confidence": scores["closed_probabilities"][best]})
            connection.send(True)
        elif command == "summary":
            connection.send(summarize(rows[values]))
        elif command == "threshold":
            config = values
            choices = []
            for threshold in config["threshold_grid"]:
                accepted = [r for r in rows["streamed"] if r["prediction"] != "unknown" and r["confidence"] >= threshold]
                wrong = sum(r["prediction"] != r["gold"] for r in accepted)
                if accepted and wrong / len(accepted) <= config["risk_target_dev_only"]:
                    choices.append((len(accepted), -threshold, threshold))
            connection.send(max(choices)[2] if choices else None)
        elif command == "save":
            payload = {**values, **rows, "scoring_process_pid": os.getpid(),
                       "scorer_owns_raw_histories_and_gold": True}
            write_results(Path(output_dir) / "results.json", payload, source=__file__, out_dir=experiment_dir)
            connection.send(True)
        else:
            raise ValueError(command)


class Scorer:
    def __init__(self, n, output_dir, experiment_dir, root_dir):
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=scorer_server,
                                   args=(child, n, str(output_dir), str(experiment_dir), str(root_dir)))
        self.process.start()
        child.close()

    def request(self, command, values=None):
        self.connection.send((command, values))
        if not self.connection.poll(30):
            raise TimeoutError("CPU scorer did not answer")
        return self.connection.recv()

    def close(self):
        try:
            self.request("close")
        finally:
            self.process.join(5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(5)
            self.connection.close()
