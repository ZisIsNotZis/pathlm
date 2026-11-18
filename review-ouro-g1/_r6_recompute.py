import json, hashlib, os, math
from collections import Counter
from itertools import combinations

EXPD = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu'
SCR = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit'

rec = json.loads(open(os.path.join(SCR,'gate-calibrated-20261118.json'),'rb').read().decode('utf-8'))
print('TOP KEYS', sorted(rec.keys()))
print()
for name, panel in rec['panels'].items():
    rows = panel['rows']
    print('### panel', name, 'n=', len(rows))
    print('  row keys', sorted(rows[0].keys()))
    sd = Counter(r['strategy_depth'] for r in rows)
    fd = Counter(r['fixed_depth'] for r in rows)
    print('  strategy_depth dist', dict(sorted(sd.items())))
    print('  fixed_depth    dist', dict(sorted(fd.items())))
    sc = sum(r['strategy_block_calls'] for r in rows)
    fc = sum(r['fixed_block_calls'] for r in rows)
    print('  block sum strategy=%d fixed=%d  (24*depth check: %s)' % (
        sc, fc, all(r['strategy_block_calls']==24*r['strategy_depth'] and r['fixed_block_calls']==24*r['fixed_depth'] for r in rows)))
    print('  declared strategy/fixed blocks', panel['strategy_block_calls'], panel['fixed_block_calls'])
    deltas = [r['strategy_nll'] - r['fixed_nll'] for r in rows]
    print('  naive mean = sum(d)/n =', repr(sum(deltas)/len(deltas)))
    print('  summary.mean          =', repr(panel['summary']['mean']))
    print('  identical repr:', repr(sum(deltas)/len(deltas))==repr(panel['summary']['mean']))
    print('  ci95 declared', panel['summary']['ci95'], 'verdict', panel['summary']['verdict'],
          'tie', panel['summary']['tie_fraction'])
    print('  nonzero deltas:')
    for r in rows:
        d = r['strategy_nll'] - r['fixed_nll']
        if d != 0.0:
            print('    %-10s sd=%d fd=%d delta=%r' % (r['id'], r['strategy_depth'], r['fixed_depth'], d))
    print()

print('='*70)
print('SEC 5 IDENTITY, recomputed independently')
rows = rec['panels']['supported_facts']['rows']
pen = {}
for r in rows:
    s,f,nl_s,nl_f = r['strategy_depth'], r['fixed_depth'], r['strategy_nll'], r['fixed_nll']
    if s==f: continue
    if s==3 and f==4: pen[r['id']] = nl_s - nl_f
    elif s==4 and f==3: pen[r['id']] = nl_f - nl_s
    else: raise SystemExit('odd pair')
print('penalties (d3 minus d4 nll, >0 means d3 worse):')
for k,v in pen.items(): print('   %-10s %r' % (k,v))
print('all penalties positive:', all(v>0 for v in pen.values()))
strat_ids = [r['id'] for r in rows if r['strategy_depth']==3]
ctrl_ids  = [r['id'] for r in rows if r['fixed_depth']==3]
print('strategy used d3 on', strat_ids, ' control used d3 on', ctrl_ids)
A = sum(pen[i] for i in ctrl_ids)
B = sum(pen[i] for i in strat_ids)
print('sum penalty where CONTROL used d3  =', repr(A))
print('sum penalty where STRATEGY used d3 =', repr(B))
print('A - B =', repr(A-B))
print('(A-B)/16 =', repr((A-B)/16))
print('summary.mean =', repr(rec['panels']['supported_facts']['summary']['mean']))
print('repr equal:', repr((A-B)/16) == repr(rec['panels']['supported_facts']['summary']['mean']))
print()
print('literal transcription check of doc numbers:')
for lit,(k2,v) in zip(['dev-001','dev-008','dev-002','dev-003'], pen.items()):
    print('   %s pen=%r' % (k2, v))
print(' 2.2297443747520446 == A ?', 2.2297443747520446 == A)
print(' 1.5981436967849731 == B ?', 1.5981436967849731 == B)
print(' 0.6316006779670715 == A-B ?', 0.6316006779670715 == A-B)
print(' literal -0.03947504237294197 == (A-B)/16 ?', -0.03947504237294197 == (A-B)/16)

print()
print('is the identity algebraic (holds for ANY data)? reasoning demo with shuffled assignment:')
allp = list(pen.values())
for combo in combinations(allp, 2):
    rest = [p for p in allp if not any(p is q for q in combo)]
    pass
sums = []
for combo in combinations(pen.keys(), 2):
    sums.append((sum(pen[c] for c in combo), combo))
sums.sort()
print(' all 6 placements of the 2 depth-3 slots (penalty sum, ids):')
for s,c in sums: print('   %r  %s' % (s, list(c)))
print(' gate placed on', strat_ids, 'sum', repr(sum(pen[i] for i in strat_ids)))
print(' is gate placement the MINIMUM?', abs(min(sums)[0] - sum(pen[i] for i in strat_ids)) < 1e-15)
print(' second best =', repr(sums[1][0]), 'gap =', repr(sums[1][0]-sums[0][0]))

print()
print('='*70)
print('SEC 6.1 control-arm partition')
import importlib.util, sys
sys.path[:0] = [EXPD]
spec = importlib.util.spec_from_file_location('sg_min', os.path.join(EXPD,'study_gpu.py'))
# avoid importing (writes pycache); implement the documented rule inline instead
n = len(rows); total = sum(r['strategy_depth'] for r in rows)
low, high = total//n, total//n+1
k = total - low*n
indexorder = [high if i < k else low for i in range(n)]
actual = [r['fixed_depth'] for r in rows]
print(' total steps', total, 'n', n, 'low', low, 'high', high, 'k(high slots)', k)
print(' index-order rule gives', indexorder)
print(' actual fixed_depth   ', actual)
print(' equal:', indexorder == actual)
print(' d3 in actual at indices', [i for i,v in enumerate(actual) if v==3], '-> ids', [rows[i]['id'] for i,v in enumerate(actual) if v==3])
print(' d3 under index-order at indices', [i for i,v in enumerate(indexorder) if v==3], '-> ids', [rows[i]['id'] for i,v in enumerate(indexorder) if v==3])
d_idx = [r['strategy_depth'] for r in rows]
print(' strategy_depth vector  ', d_idx)
print(' strategy d3 at indices', [i for i,v in enumerate(d_idx) if v==3], '-> ids', [rows[i]['id'] for i,v in enumerate(d_idx) if v==3])

print()
print('='*70)
print('SEC 6 preregistration + separability timing')
grid = json.loads(open(os.path.join(EXPD,'thresholds-g1.json'),'rb').read().decode('utf-8'))
print(' thresholds', grid['thresholds'])
print(' selected', rec['panels']['supported_facts']['selected_threshold'])
print(' expected_depth_counts[str(t)]', grid['expected_depth_counts'].get(str(rec['panels']['supported_facts']['selected_threshold'])))
obs = Counter(r['strategy_depth'] for r in rows)
print(' observed', dict(sorted(obs.items())), 'mean_steps', sum(d_idx)/len(d_idx))
for slot in ('iterations','methods','notes','selection','rule'):
    if slot in grid: print(' grid.%s =' % slot, json.dumps(grid[slot], ensure_ascii=False)[:400])
print(' grid top keys', sorted(grid.keys()))
sep = os.path.join(SCR,'separability-cpu-20261118.json')
print(' mtime separability %.0f | gate json %.0f | binding %.0f' % (
    os.path.getmtime(sep), os.path.getmtime(os.path.join(SCR,'gate-calibrated-20261118.json')),
    os.path.getmtime(os.path.join(SCR,'gate-calibrated-20261118-binding.json'))))
bind = json.loads(open(os.path.join(SCR,'gate-calibrated-20261118-binding.json'),'rb').read().decode('utf-8'))
print(' binding', json.dumps(bind, indent=1, ensure_ascii=False)[:1500])
print(' "earlier than gate output":', os.path.getmtime(sep) < os.path.getmtime(os.path.join(SCR,'gate-calibrated-20261118.json')))

print()
print('='*70)
print('SEC 7 dev-only ids / test evidence')
allids = [r['id'] for p in rec['panels'].values() for r in p['rows']]
print(' n', len(allids), 'not dev-:', [i for i in allids if not i.startswith('dev-')])
print(' any id containing "test":', [i for i in allids if 'test' in i.lower()])
raw = open(os.path.join(SCR,'gate-calibrated-20261118.json'),'rb').read().decode('utf-8')
print(' raw record mentions "test-":', raw.count('test-'), ' "held_out_test_accessed":', raw.count('held_out_test_accessed'))
print(' raw occurrences of substring "test":', raw.lower().count('test'))
import re
for m in re.finditer(r'.{60}test.{60}', raw, re.I):
    print('   ...', m.group().replace('\n',' '))

print()
print('='*70)
print('SEC 9 placement power arithmetic (independent)')
for m_ in (4,5,6,7,8,14,15,16):
    print('  m=%2d C(m,2)=%4d 1/C=%r  <=0.05? %s  <=0.01? %s' % (
        m_, math.comb(m_,2), 1/math.comb(m_,2), 1/math.comb(m_,2)<=0.05, 1/math.comb(m_,2)<=0.01))
m_need05 = min(m_ for m_ in range(2,200) if 1/math.comb(m_,2)<=0.05)
m_need01 = min(m_ for m_ in range(2,200) if 1/math.comb(m_,2)<=0.01)
print('  min m for alpha=0.05:', m_need05, ' min m for alpha=0.01:', m_need01)
print('  C(16,2)=', math.comb(16,2), ' 1/C=', 1/math.comb(16,2))
print('  at m=4 best possible one-sided p = 1/6 =', 1/6, '> 0.05:', 1/6 > 0.05)
