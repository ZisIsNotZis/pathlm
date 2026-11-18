import io
import json
import os

NL = chr(10)
BASE = r'D:\vibe\pathlm\axes\2-depth\2.1.3-repeating\experiments\20261118-wide-depth-4v8'
out = io.StringIO()
W = out.write
R = json.load(open(os.path.join(BASE, 'results.json'), encoding='utf-8'))


def deltas(rows):
    return [(r['arms']['8']['target_absolute_nll'] - r['arms']['4']['target_absolute_nll']) for r in rows]


for split in ['dev', 'test']:
    rows = R['facts'][split]
    sup = [r for r in rows if r['supported']]
    mis = [r for r in rows if not r['supported']]
    W('=== facts/%s ===' % split + NL)
    W('n_all=%d n_sup=%d n_miss=%d' % (len(rows), len(sup), len(mis)) + NL)
    for name, sub in [('all', rows), ('supported', sup), ('missing', mis)]:
        d = deltas(sub)
        mean = sum(d) / len(d)
        improved = sum(1 for x in d if x < 0)
        harmed = sum(1 for x in d if x > 0)
        tie = sum(1 for x in d if x == 0)
        W('  %-10s n=%2d mean=%+.10f  improved(goes down)=%d harmed=%d tie=%d' % (
            name, len(d), mean, improved, harmed, tie) + NL)
    # weighted identity check
    n_a, n_s, n_m = len(rows), len(sup), len(mis)
    ma = sum(deltas(rows)) / n_a
    ms = sum(deltas(sup)) / n_s
    mm = sum(deltas(mis)) / n_m
    lhs = n_a * ma
    rhs = n_s * ms + n_m * mm
    W('  identity n_a*mean_all=%.12f  n_s*mean_sup+n_m*mean_miss=%.12f  resid=%.3e' % (lhs, rhs, lhs - rhs) + NL)
    W(NL)

# accuracy / refusal checks
for split in ['dev', 'test']:
    rows = R['facts'][split]
    W('=== accuracy/%s ===' % split + NL)
    for arm in ['4', '8']:
        for grp, sub in [('supported', [r for r in rows if r['supported']]),
                         ('missing', [r for r in rows if not r['supported']])]:
            if arm == '4' or True:
                correct = sum(1 for r in sub if r['arms'][arm]['correct'])
                W('  arm%s %-9s %d/%d' % (arm, grp, correct, len(sub)) + NL)
    W(NL)

# text panel harmed fraction
W('=== text harmed fraction ===' + NL)
for split in ['dev', 'test']:
    rows = R['text'][split]
    d = [(r['arms'] if 'arms' in r else r) for r in rows]
    W('%s keys: %s' % (split, json.dumps(sorted(rows[0].keys()), ensure_ascii=False)) + NL)

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_rc2.out')
open(_p, 'w', encoding='utf-8', newline='').write(out.getvalue())
print('WROTE', _p)
