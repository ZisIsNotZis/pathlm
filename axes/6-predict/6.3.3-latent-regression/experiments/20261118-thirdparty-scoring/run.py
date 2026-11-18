"""族外第三方独立打分：正式读数入口（纯 CPU，不取 GPU 锁）。

用法：
    python run.py --out evidence/run-01

门槛顺序不可换（任一不过即停，不写判读字段）：
    G3.1 冻结资产 hash  ->  G3.2 输入口径 (16x4x192)  ->  G0 通道门前提  ->  G3.3 复现门  ->  G1 主判

本脚本不写 analysis：人工判读在 analysis.md，且必须照抄 RESULTS 里的 verdict 分类。
"""
import argparse
import json
import time
from pathlib import Path

import score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True, help='输出目录，如 evidence/run-01')
    p.add_argument('--resamples', type=int, default=None, help='默认取 config')
    p.add_argument('--seed', type=int, default=None, help='默认取 config')
    p.add_argument('--skip-determinism', action='store_true',
                   help='只用于调试；正式读数不得带此旗（G3.3 必须跑）')
    a = p.parse_args()

    cfg = score.load_config()
    resamples = a.resamples if a.resamples is not None else cfg['stats']['resamples']
    seed = a.seed if a.seed is not None else cfg['stats']['bootstrap_seed']
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    log = []

    def rec(msg):
        line = f'[{time.monotonic() - t_start:7.1f}s] {msg}'
        log.append(line)
        print(line, flush=True)

    # ---- G3.1 冻结资产 -------------------------------------------------
    frozen = score.verify_frozen()
    rec(f"G3.1 PASS teacher={frozen['teacher_content_sha256'][:12]} "
        f"heads={frozen['heads_content_sha256'][:12]}")

    # ---- G3.2 输入口径 -------------------------------------------------
    streams = score.load_streams()
    n_prompts = cfg['input']['prompts']
    if len(streams) != n_prompts:
        raise SystemExit(f'G3.2 FAIL: {len(streams)} streams != {n_prompts}')
    per_arm = {arm: score.extract(streams, arm) for arm in score.ARMS}
    total = sum(len(v) for rows in per_arm.values() for v in rows)
    if total != n_prompts * len(score.ARMS) * cfg['input']['bytes_per_stream']:
        raise SystemExit(f'G3.2 FAIL: total tokens {total}')
    rec(f'G3.2 PASS {n_prompts} prompts x {len(score.ARMS)} arms x '
        f"{cfg['input']['bytes_per_stream']} bytes = {total}")

    # ---- 族外打分（每臂每 prompt 一次；第二遍只为 G3.3）----------------
    t_load = time.monotonic()
    tok, model = score.load_thirdparty()
    load_seconds = time.monotonic() - t_load
    rec(f'thirdparty loaded in {load_seconds:.2f}s')

    readings = {arm: [] for arm in score.ARMS}
    t_score = time.monotonic()
    for pi in range(n_prompts):
        for arm in score.ARMS:
            raw = bytes(per_arm[arm][pi])
            readings[arm].append(score.arm_nll(tok, model, raw))
        rec(f'prompt {pi} scored')
    score_seconds = time.monotonic() - t_score

    # ---- G0 通道门前提 -------------------------------------------------
    density = {arm: [r['tokens_per_byte'] for r in readings[arm]] for arm in score.ARMS}
    mean_density = {arm: sum(v) / len(v) for arm, v in density.items()}
    replace_total = {arm: sum(r['utf8_replace_count'] for r in readings[arm]) for arm in score.ARMS}
    roundtrip_all = {arm: all(r['tokenizer_roundtrip_exact'] for r in readings[arm])
                     for arm in score.ARMS}
    if any(v > 0 for v in replace_total.values()):
        raise SystemExit(f'G0 FAIL: utf8 replacement chars present {replace_total}')
    if not all(roundtrip_all.values()):
        raise SystemExit(f'G0 FAIL: tokenizer roundtrip not exact {roundtrip_all}')
    spread = max(mean_density.values()) / min(mean_density.values())
    incomparable = []
    for arm_a, arm_b in score.PAIRS:
        ratio = max(mean_density[arm_a], mean_density[arm_b]) / min(mean_density[arm_a], mean_density[arm_b])
        if ratio > cfg['gates']['density_max_ratio']:
            incomparable.append({'pair': [arm_a, arm_b], 'density_ratio': ratio})
    rec(f'G0 density spread {spread:.2f}x; incomparable pairs {len(incomparable)}')

    # ---- G3.3 复现门（同一进程再跑一遍，逐位相等）-------------------
    determinism = {'performed': not a.skip_determinism}
    if not a.skip_determinism:
        nll2 = {}
        for pi in range(n_prompts):
            for arm in score.ARMS:
                r = score.arm_nll(tok, model, bytes(per_arm[arm][pi]))
                nll2[(arm, pi)] = r['nll_per_token']
        mism = [(arm, pi) for pi in range(n_prompts) for arm in score.ARMS
                if nll2[(arm, pi)] != readings[arm][pi]['nll_per_token']]
        determinism.update({'mismatches': len(mism), 'first_mismatch': mism[:5]})
        if mism:
            raise SystemExit(f'G3.3 FAIL: non-deterministic nll at {mism[:5]}')
        rec('G3.3 PASS (two passes bitwise equal)')

    # ---- 主判 -----------------------------------------------------------
    contrasts = {}
    for arm_a, arm_b in score.PAIRS:
        diffs_tok = [readings[arm_a][pi]['nll_per_token'] - readings[arm_b][pi]['nll_per_token']
                     for pi in range(n_prompts)]
        contrasts[f'{arm_a}-{arm_b}'] = {
            'metric': 'nll_per_token',
            'bootstrap': score.paired_bootstrap(diffs_tok, resamples, seed),
            'per_prompt_diffs': diffs_tok,
            'density_comparable': not any(c['pair'] == [arm_a, arm_b] for c in incomparable),
        }
        rec(f"{arm_a}-{arm_b}: {contrasts[f'{arm_a}-{arm_b}']['bootstrap']['verdict']}")

    # per-byte 只作伴随量（G0 反证用）：明确标 not_a_primary_metric
    bytes_diffs = {}
    for arm_a, arm_b in score.PAIRS:
        d = [(readings[arm_a][pi]['nll_sum_nats'] / readings[arm_a][pi]['bytes']
              - readings[arm_b][pi]['nll_sum_nats'] / readings[arm_b][pi]['bytes'])
             for pi in range(n_prompts)]
        bytes_diffs[f'{arm_a}-{arm_b}'] = score.paired_bootstrap(d, resamples, seed)

    elapsed = time.monotonic() - t_start
    results = {
        'kind': 'thirdparty_independent_scoring_formal_reading',
        'gpu_used': False,
        'training_performed': False,
        'new_weights_downloaded': False,
        'self_report_note': '模型自测，不是真人验收',
        'frozen': frozen,
        'input': {'prompts': n_prompts, 'arms': list(score.ARMS),
                  'bytes_per_stream': cfg['input']['bytes_per_stream'],
                  'total_tokens': total,
                  'source': str(score.STREAMS_JSON.relative_to(score.ROOT))},
        'thirdparty': {'path': cfg['thirdparty']['path'],
                       'vocab_size': cfg['thirdparty']['vocab_size'],
                       'params': cfg['thirdparty']['params'],
                       'load_seconds': load_seconds},
        'gates': {
            'G3.1_frozen_assets': 'pass',
            'G3.2_input_shape': 'pass',
            'G0_no_replacement_and_roundtrip': 'pass',
            'G0_density_spread': spread,
            'G0_density_max_ratio': cfg['gates']['density_max_ratio'],
            'G0_incomparable_pairs': incomparable,
            'G3.3_determinism': determinism,
        },
        'per_stream': {arm: readings[arm] for arm in score.ARMS},
        'arm_summary': {arm: {
            'mean_nll_per_token': sum(r['nll_per_token'] for r in readings[arm]) / n_prompts,
            'mean_tokens_per_byte': mean_density[arm],
            'mean_thirdparty_tokens': sum(r['thirdparty_tokens'] for r in readings[arm]) / n_prompts,
        } for arm in score.ARMS},
        'contrasts_per_token_PRIMARY': contrasts,
        'contrasts_per_byte_SECONDARY_NOT_PRIMARY': bytes_diffs,
        'stats': {'resamples': resamples, 'bootstrap_seed': seed,
                  'cluster_unit': 'prompt', 'n_clusters': n_prompts,
                  'note': 'degenerate_all_equal 时区间宽度必为0，不得判显著'},
        'cost': {'thirdparty_forward_passes': 2 * n_prompts * len(score.ARMS),
                 'scoring_seconds_measured': score_seconds,
                 'wall_seconds_total': elapsed},
        'boundaries': cfg['boundaries'],
        'run_log': log,
    }
    # 模型加载时间单独从 thirdparty 记录（score.load_thirdparty 内部不计时，改为反推）
    (out_dir / 'results.json').write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    rec(f'wrote {out_dir / "results.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
