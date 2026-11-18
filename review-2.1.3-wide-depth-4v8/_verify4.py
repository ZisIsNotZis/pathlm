# -*- coding: utf-8 -*-
import hashlib, io, json, os, re, datetime

BASE = r'D:\vibe\pathlm\axes\2-depth\2.1.3-repeating\experiments\20261118-wide-depth-4v8'
REPORT = os.path.join(BASE, 'REPORT.md')
out = io.StringIO()
W = out.write

def sha(p):
    try:
        return hashlib.sha256(open(p, 'rb').read()).hexdigest()
    except FileNotFoundError:
        return None

def mt(p):
    return datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime('%Y-%m-%d %H:%M:%S')

b = open(REPORT, 'rb').read()
t = b.decode('utf-8')
lines = t.split(chr(10))
W('=== REPORT.md NOW ===\n')
W('bytes %d  sha256 %s\n' % (len(b), hashlib.sha256(b).hexdigest()))
W('lines(LF) %d  fffd %d  crlf %d  boms %d\n' % (t.count(chr(10)), t.count(chr(0xFFFD)), t.count(chr(13)+chr(10)), b.count(b'\xef\xbb\xbf')))
W('mtime %s\n\n' % mt(REPORT))

W('=== SECTION 12 BLOCK (lines 30-40) ===\n')
for i in range(29, min(40, len(lines))):
    W('%4d| %s\n' % (i+1, lines[i]))

W('\n=== KEY FACT CHECKS ===\n')
checks = {
  'has_section12_TOC': r'对账（SCHEMA §12',
  '36_still_present': r'36 项',
  '45_present': r'45 项',
  '87.5_present': r'87\.5',
  '13/16_present': r'13/16',
  '0.9063': r'0\.9063', '0.9738': r'0\.9738',
  '0.2046': r'0\.2046', '0.1073': r'0\.1073',
  '0.1462': r'0\.1462', '0\.3259': r'0\.3259',
  'supported_only_header': r'supported',
}
for k, p in checks.items():
    hits = [(i+1, lines[i].strip()[:170]) for i in range(len(lines)) if re.search(p, lines[i])]
    W('%-24s %d hits\n' % (k, len(hits)))
    for ln, txt in hits[:6]:
        W('      %4d| %s\n' % (ln, txt))

W('\n=== PEER ARTIFACTS (must be unchanged vs my earlier reads) ===\n')
for name in ['prereg_binding.json', 'results.json', 'check_ready.py', 'ready-check.json', 'study.py', 'test_study.py', 'PROTOCOL.md', 'run.py', 'config.json', 'README.md', '.gitattributes']:
    p = os.path.join(BASE, name)
    if os.path.exists(p):
        W('%-22s %9d B  mtime=%s  sha16=%s\n' % (name, os.path.getsize(p), mt(p), (sha(p) or '')[:16]))
    else:
        W('%-22s MISSING\n' % name)

W('\n=== CONTRACT SHA VERIFY ===\n')
try:
    d = json.load(open(os.path.join(BASE, 'prereg_binding.json'), encoding='utf-8'))
    W('bound_at %s\nsource_commit %s\n' % (d.get('bound_at'), d.get('source_commit')))
    cs = d.get('contract_sha256', {})
    allok = True
    for rel, want in sorted(cs.items()):
        cand = [os.path.join(BASE, rel), os.path.join(r'D:\vibe\pathlm', rel)]
        got = None
        for c in cand:
            if os.path.exists(c):
                got = sha(c); break
        verdict = 'OK' if got == want else 'MISMATCH'
        if got != want: allok = False
        W('%-40s want=%s got=%s %s\n' % (rel, want[:16], (got or 'NONE')[:16], verdict))
    W('ALL_CONTRACT_OK=%s  (n=%d)\n' % (allok, len(cs)))
    rb = d.get('readings_existing_at_bind')
    W('readings_existing_at_bind=%s\n' % json.dumps(rb, ensure_ascii=False))
except Exception as e:
    W('ERR %r\n' % (e,))

open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_v4.out'), 'w', encoding='utf-8', newline='').write(out.getvalue())
print('WROTE _v4.out')
