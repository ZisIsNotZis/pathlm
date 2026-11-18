import json, os, hashlib, math
from decimal import Decimal
from fractions import Fraction

EXPD = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu'
SCR = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit'
ROOT = r'D:/vibe/pathlm'

rec = json.loads(open(os.path.join(SCR,'gate-calibrated-20261118.json'),'rb').read().decode('utf-8'))
rows = rec['panels']['supported_facts']['rows']
byid = {r['id']: r for r in rows}

p1 = byid['dev-001']['strategy_nll'] - byid['dev-001']['fixed_nll']
p2 = byid['dev-002']['fixed_nll'] - byid['dev-002']['strategy_nll']
p3 = byid['dev-003']['fixed_nll'] - byid['dev-003']['strategy_nll']
p8 = byid['dev-008']['strategy_nll'] - byid['dev-008']['fixed_nll']
print('penalties raw:'); 
for k,v in [('dev-001',p1),('dev-002',p2),('dev-003',p3),('dev-008',p8)]:
    print('  %-8s %r  exact=%s' % (k, v, Fraction(v)))

A_f = p2 + p3
B_f = p1 + p8
print('\nfloat  A = p2+p3 =', repr(A_f))
print('float  B = p1+p8 =', repr(B_f))
print('float  A-B      =', repr(A_f - B_f))
print('float (A-B)/16   =', repr((A_f - B_f)/16))

# exact rational
A_r = Fraction(p2) + Fraction(p3)
B_r = Fraction(p1) + Fraction(p8)
print('\nEXACT rational A =', A_r, '=', float(A_r), repr(float(A_r)))
print('EXACT rational B =', B_r, '=', repr(float(B_r)))
print('EXACT A-B =', A_r - B_r, '-> float', repr(float(A_r-B_r)))
print('EXACT (A-B)/16 =', (A_r-B_r)/16, '-> float', repr(float((A_r-B_r)/16)))

# doc literals
docA = 2.2297443747520446
docB = 1.5981436967849731
docD = 0.6316006779670715
docMean = -0.03947504237294197
print('\nDOC literals:')
print('  docA %r == float(A_exact)? %s' % (docA, docA == float(A_r)))
print('  docA %r == float(p2+p3)?  %s' % (docA, docA == A_f))
print('  docA - docB =', repr(docA - docB), '== docD?', (docA-docB) == docD)
print('  docD/16 =', repr(docD/16), ' negated == docMean?', -(docD/16) == docMean)
print('  float(A_f-B_f)/16 =', repr((A_f-B_f)/16), ' negated == docMean?', -((A_f-B_f)/16) == docMean)
print('  docD == float(A_f-B_f)?', docD == (A_f-B_f))
print('  Ulp distance docA vs float(Aexact):',
      abs(Decimal(docA) - Decimal(float(A_r))) if False else '')
import struct
def ulp_diff(a,b):
    ia = struct.unpack('<q', struct.pack('<d', a))[0]
    ib = struct.unpack('<q', struct.pack('<d', b))[0]
    return abs(ia-ib)
print('  ULP(docA, float(A_exact)) =', ulp_diff(docA, float(A_r)))
print('  ULP(docA, A_f)            =', ulp_diff(docA, A_f))
print('  ULP(docD, A_f-B_f)        =', ulp_diff(docD, A_f-B_f))

# how does summary.mean get computed: naive sum / n
mean_naive = sum(r['strategy_nll']-r['fixed_nll'] for r in rows)/len(rows)
print('\nnaive sum(deltas)/n =', repr(mean_naive), '== summary?', repr(mean_naive)==repr(rec['panels']['supported_facts']['summary']['mean']))
print('summary.mean repr   =', repr(rec['panels']['supported_facts']['summary']['mean']))

# test robustness: if the control had used index-order slots (dev-014/dev-015), what would mean be?
# NOT computable — those cases are tied at d4 in both arms, so penalty unknown. Show that.
print('\nindex-order control would put d3 on dev-014/dev-015; their recorded rows:')
for i in ('dev-014','dev-015'):
    r = byid[i]
    print('  %s sd=%d fd=%d s_nll=%r f_nll=%r' % (i, r['strategy_depth'], r['fixed_depth'], r['strategy_nll'], r['fixed_nll']))

print('\n' + '='*70)
print('BINDING inputs sha verification (all 8)')
bind = json.loads(open(os.path.join(SCR,'gate-calibrated-20261118-binding.json'),'rb').read().decode('utf-8'))
for rel, exp in bind['inputs'].items():
    p = os.path.join(ROOT, rel.replace('/', os.sep))
    got = hashlib.sha256(open(p,'rb').read()).hexdigest() if os.path.exists(p) else 'MISSING'
    print('  %-5s %s\n        %s' % ('OK' if got==exp else 'FAIL', rel, got))
print('binding top keys', sorted(bind.keys()))

print('\n' + '='*70)
print('LOG content')
print(open(os.path.join(SCR,'gate-calibrated-20261118.log'),encoding='utf-8').read())

print('='*70)
print('thresholds-g1.json metadata')
grid = json.loads(open(os.path.join(EXPD,'thresholds-g1.json'),'rb').read().decode('utf-8'))
for k in grid:
    if k=='thresholds': continue
    print('  %s = %s' % (k, json.dumps(grid[k], ensure_ascii=False)[:600]))
