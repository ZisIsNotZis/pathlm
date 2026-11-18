

def direction(a, b):
    """CI 不含 0 时返回符号方向，否则 None。CI 含 0 不得写成等效。"""
    if a['verdict'] != 'excludes_zero':
        return None
    return 'higher' if a['point'] > b['point'] else 'lower'
"""族外第三方独立打分的打分/统计核心（纯函数，便于门测试与复核者复算）。

本模块不做研究判读，只提供三件事：
1. 冻结输入的载入与 hash 校验（G3.1）。
2. 一臂一条流的 per-token NLL（G0：主指标就是它，per-byte 只作伴随量）。
3. 按 prompt 聚类的配对 bootstrap（G1）。

刻意不依赖 transformers：只有 `load_thirdparty()` 才 import，门测试在无 transformers
的环境下也能跑除分词密度以外的断言。
"""
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
AXES = HERE.parents[1]                       # axes/6-predict/6.3.3-latent-regression
ROOT = HERE.parents[4]                       # D:/vibe/pathlm
PILOT = AXES / 'experiments/20261113-position-alignment-pilot'
ASSETS = ROOT / '.tmp/pathlm-assets/pilot-20261113-01'
OURO = ROOT / '.tmp/ouro-1.4b/574fa66cb8bf5abdc979642d01cf2b79b16bfab1'
STREAMS_JSON = PILOT / 'evidence/raw/evaluate-s0/results.json'
CONFIG = HERE / 'config.json'

ARMS = ('broken_pair', 'fixed_pair', 'native_ar', 'fixed_triplet')
# 主判只对这些配对做，顺序无关（配对对称），单列出来是为了不被事后扩表。
PAIRS = (('broken_pair', 'fixed_pair'),
         ('fixed_pair', 'fixed_triplet'),
         ('broken_pair', 'native_ar'),
         ('fixed_pair', 'native_ar'))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_config():
    return json.loads(CONFIG.read_text(encoding='utf8'))


def load_streams():
    return json.loads(STREAMS_JSON.read_text(encoding='utf8'))['streams']


def extract(streams, arm):
    """按 config 的唯一提取口径取每 prompt 的 token 列表；缺臂/越界立刻报错。"""
    n_bytes = load_config()['input']['bytes_per_stream']
    out = []
    for rec in streams:
        if arm not in rec['arms']:
            raise KeyError(f"missing arm {arm} in prompt {rec['prompt_index']}")
        toks = rec['arms'][arm]['tokens']
        if len(toks) != n_bytes:
            raise ValueError(f"prompt {rec['prompt_index']} arm {arm}: {len(toks)} != {n_bytes}")
        out.append(toks)
    return out


def verify_frozen():
    """G3.1：冻结资产必须是 config 里那几个内容 hash，否则整个读数作废。"""
    import sys
    import torch

    if str(PILOT) not in sys.path:
        sys.path.insert(0, str(PILOT))
    import backend as B                                    # noqa: N813

    cfg = load_config()
    pilot_cfg = json.loads((PILOT / 'config.json').read_text(encoding='utf8'))
    torch.set_num_threads(1)

    model = B.make_teacher(pilot_cfg, 'cpu')
    saved = torch.load(ASSETS / 'teacher.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state_dict'])
    teacher_sha = B.state_sha(model)

    heads = B.make_heads(model, 0)
    hs = torch.load(ASSETS / 'heads-s0.pt', map_location='cpu', weights_only=True)
    heads.load_state_dict(hs['state_dict'])
    heads_sha = B.state_sha(heads)

    got = {'teacher_content_sha256': teacher_sha,
           'heads_content_sha256': heads_sha,
           'heads_teacher_binding_sha256': hs['teacher_sha256'],
           'streams_file_sha256': file_sha256(STREAMS_JSON)}
    for key, want in cfg['frozen'].items():
        if key in got and got[key] != want:
            raise RuntimeError(f'frozen asset mismatch {key}: {got[key]} != {want}')
    return got


def load_thirdparty():
    """族外打分器 + 分词器。整机唯一 torch+transformers 同存的环境才能跑。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(OURO, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        OURO, trust_remote_code=True, local_files_only=True,
        dtype=torch.float32, low_cpu_mem_usage=True)
    model.eval()
    return tok, model


def _ids(tok, text):
    ids = tok(text)['input_ids']
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def arm_nll(tok, model, raw):
    """一臂一条 192-byte 流的族外打分。

    G0：主指标是 per-token NLL（nats/token），tokens/byte 只是伴随描述量。
    分词密度臂间差超过 config 的 2 倍时，该对照在 analysis 里单列不可比。
    """
    import torch

    text = raw.decode('utf8', 'replace')
    ids = _ids(tok, text)
    if len(ids) < 2:
        raise ValueError(f'stream too short after tokenization: {len(ids)} tokens')
    with torch.no_grad():
        logits = model(torch.tensor([ids[:-1]])).logits.float()
        nll_sum = float(torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), torch.tensor(ids[1:]), reduction='sum'))
    scored = len(ids) - 1
    return {'thirdparty_tokens': len(ids),
            'scored_tokens': scored,
            'nll_sum_nats': nll_sum,
            'nll_per_token': nll_sum / scored,
            'bytes': len(raw),
            'tokens_per_byte': len(ids) / len(raw),
            'utf8_replace_count': text.count('\ufffd'),
            'tokenizer_roundtrip_exact': tok.decode(ids) == text}


def paired_bootstrap(diffs, resamples, seed):
    """按 prompt 聚类的配对 bootstrap。diffs 是逐 prompt 的配对差。

    degenerate：所有配对差完全相等时区间宽度必为 0，那会让「CI 不含 0」变成
    假显著。这种情况显式标出，判据里不得据此判显著。
    """
    n = len(diffs)
    point = sum(diffs) / n
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    lo = draws[int(.025 * (resamples - 1))]
    hi = draws[int(.975 * (resamples - 1))]
    degenerate = all(d == diffs[0] for d in diffs)
    if degenerate:
        verdict = 'degenerate_all_equal'
    elif lo > 0 or hi < 0:
        verdict = 'excludes_zero'
    else:
        verdict = 'includes_zero'
    return {'point': point, 'ci95': [lo, hi], 'clusters': n, 'unit': 'prompt',
            'resamples': resamples, 'seed': seed,
            'degenerate_all_equal': degenerate, 'verdict': verdict}
