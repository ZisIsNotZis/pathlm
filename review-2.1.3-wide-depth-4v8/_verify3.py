# -*- coding: utf-8 -*-
import hashlib, json, os, re, sys

BASE = r'D:\vibe\pathlm\axes\2-depth\2.1.3-repeating\experiments\20261118-wide-depth-4v8'
REPORT = os.path.join(BASE, 'REPORT.md')

def sha(p):
    try:
        return hashlib.sha256(open(p, 'rb').read()).hexdigest()
    except FileNotFoundError:
        return None

b = open(REPORT, 'rb').read()
t = b.decode('utf-8')
print('=== REPORT.md ===')
print('bytes', len(b))
print('sha256', hashlib.sha256(b).hexdigest())
print('fffd', t.count(chr(0xFFFD)), 'crlf', t.count(chr(13)+chr(10)), 'LF', t.count(chr(10)))
print('mtime', __import__('datetime').datetime.fromtimestamp(os.path.getmtime(REPORT)).strftime('%Y-%m-%d %H:%M:%S'))

lines = t.split(chr(10))
print('--- numbered lines ---')
for i, l in enumerate(lines):
    print('%4d| %s' % (i+1, l))

print()
print('=== targeted greps in REPORT ===')
pats = {
  'section12': r'§\s*12',
  'supported': r'supported',
  'unsupported': r'unsupported',
  '45': r'\b45\b',
  '36': r'\b36\b',
  '87.5': r'87\.5',
  '13/16': r'13/16',
  '0.9063': r'0\.9063',
  '0.9738': r'0\.9738',
  '0.2046': r'0\.2046',
  '0.1073': r'0\.1073',
  '0.1462': r'0\.1462',
  '0.3259': r'0\.3259',
  'reconcile_zh': r'对账',
}
for k, p in pats.items():
    hits = [(i+1, l.strip()[:160]) for i, l in enumerate(lines) if re.search(p, l)]
    print('%-14s %d hits' % (k, len(hits)))
    for ln, txt in hits[:8]:
        print('      %4d| %s' % (ln, txt))

print()
print('=== peer artifacts (must be untouched) ===')
for name in ['prereg_binding.json', 'results.json', 'check_ready.py', 'study.py']:
    p = os.path.join(BASE, name)
    if os.path.exists(p):
        st = os.stat(p)
        print('%-22s %9d B  mtime=%s  sha16=%s' % (name, st.st_size,
              __import__('datetime').datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
              (sha(p) or '')[:16]))
    else:
        print('%-22s MISSING' % name)

print()
print('=== contract shas from prereg_binding.json, verified on disk ===')
try:
    d = json.load(open(os.path.join(BASE, 'prereg_binding.json'), encoding='utf-8'))
    cs = d.get('contract_sha256', {})
    if isinstance(cs, dict):
        for rel, want in sorted(cs.items()):
            cand = [os.path.join(BASE, rel), os.path.join(r'D:\vibe\pathlm', rel)]
            got, path_used = None, None
            for c in cand:
                if os.path.exists(c):
                    got, path_used = sha(c), c
                    break
            verdict = 'N/A'
            if got is not None:
                verdict = 'OK' if got == want else 'MISMATCH'
            print('%-45s want=%s got=%s %s' % (rel, want[:16], (got or '')[:16], verdict))
    else:
        print('contract_sha256 not a dict:', type(cs))
except Exception as e:
    print('ERR', e)
