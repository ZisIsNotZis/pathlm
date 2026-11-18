"""回顾性同step训练曲线分析；仅标准库，无模型执行。"""
import hashlib
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EXPS = ['2691-repeating-vs-dense-13m', '2692-repeating-vs-dense-seed1-13m']
ARMS = ['dense6', 'dense12', 'repeat2x', 'repeat2x-tail']
manifest = {}
def read(path, lines=False):
    b = path.read_bytes()
    manifest[str(path.relative_to(ROOT)).replace(chr(92), '/')] = hashlib.sha256(b).hexdigest()
    return [json.loads(x) for x in b.decode().splitlines()] if lines else json.loads(b)

def slope(rows):
    xs = [r['step']/1000 for r in rows]
    ys = [r['gap_train_bits'] for r in rows]
    xm, ym = st.mean(xs), st.mean(ys)
    return sum((x-xm)*(y-ym) for x,y in zip(xs,ys))/sum((x-xm)**2 for x in xs)

out = {'kind':'retrospective_exploratory', 'unit':'training CE / ln(2); not held-out bpc', 'seeds':{}}
for seed, name in enumerate(EXPS):
    exp = HERE.parent/name
    cfg = read(exp/'config.json')
    final = read(exp/'results.json')
    logs, runs = {}, {}
    for arm in ARMS:
        run = exp/'runs'/f'{arm}-12k-s{seed}'
        logs[arm] = read(run/'train_log.jsonl', True)
        runs[arm] = read(run/'results.json')
        assert runs[arm]['train'] == runs['dense6']['train']
        assert runs[arm]['config']['seq_len'] == 256
        assert runs[arm]['config']['dropout'] == 0
        assert runs[arm]['train_tokens'] == 98304000
        assert len(logs[arm]) == 61
        assert len({r['step'] for r in logs[arm]}) == 61
        for row, base in zip(logs[arm], logs['dense6']):
            assert row['step'] == base['step'] and row['lr'] == base['lr']
            assert row['loss'] == row['depth_ce'][0] and len(row['depth_ce']) == 1
    pairs = {}
    for arm in ['repeat2x', 'repeat2x-tail', 'dense6']:
        rows = [{'step':r['step'], 'gap_train_bits':(r['loss']-d['loss'])/math.log(2)}
                for r,d in zip(logs[arm],logs['dense12'])]
        bins = []
        for lo in range(0,12000,2000):
            selected = [r for r in rows if lo <= r['step'] < lo+2000]
            bins.append({'step_range':[lo,lo+2000], 'n_logged_batches':len(selected),
                         'mean_gap_bits':st.mean(r['gap_train_bits'] for r in selected),
                         'min_gap_bits':min(r['gap_train_bits'] for r in selected),
                         'max_gap_bits':max(r['gap_train_bits'] for r in selected)})
        pairs[arm] = {'per_step':rows, 'all_bins':bins,
          'late_slopes_bits_per_1k_steps':{str(c):slope([r for r in rows if r['step']>=c]) for c in [4000,6000,8000]},
          'final_heldout_gap':final['arms'][arm]['eval']['clean_bpc']-final['arms']['dense12']['eval']['clean_bpc']}
    out['seeds'][str(seed)] = {'train':runs['dense6']['train'], 'pairs_vs_dense12':pairs}
for rel in ['train_depth_ar.py','pathlm/data.py']:
    path = ROOT/rel
    manifest[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
out['input_sha256'] = manifest
out['analysis_code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(HERE/'audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
for seed, data in out['seeds'].items():
    print('seed',seed)
    for arm,pair in data['pairs_vs_dense12'].items():
        print(arm,'bins',[round(x['mean_gap_bits'],6) for x in pair['all_bins']],
              'slopes',pair['late_slopes_bits_per_1k_steps'],'heldout',pair['final_heldout_gap'])
print('input files', len(manifest))
