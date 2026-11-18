import hashlib, json, re

t = open('REPORT.md', encoding='utf-8').read()
for s in ['九项全', '九项全 PASS', '九项全 PASS', '全部 PASS', 'PASS']:
    print(repr(s), t.count(s))
print('---九项 context---')
for m in re.finditer('九项', t):
    print(repr(t[max(0, m.start()-40):m.start()+60]))

print('=== recompute four nonzero from artifact ===')
p = 'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit/gate-registered-control-20261118.json'
b = open(p, 'rb').read()
print('artifact', len(b), hashlib.sha256(b).hexdigest())
d = json.loads(b.decode('utf-8'))
print('top keys', sorted(d.keys()))
rows = d['panels']['supported_facts']['rows']
print('n rows', len(rows), 'row keys', sorted(rows[0].keys()))
for r in rows:
    sd, fd = r['strategy_depth'], r['fixed_depth']
    if sd == fd:
        continue
    d43 = (r['strategy_nll'] - r['fixed_nll']) if sd == 4 else (r['fixed_nll'] - r['strategy_nll'])
    print(r['id'], 'sd', sd, 'fd', fd, 'stored %+.6f' % (r['strategy_nll']-r['fixed_nll']), 'NLL(d4)-NLL(d3) %+.6f' % d43)
print('registered_control', d.get('registered_control'), '| calibration', d.get('calibration'))
