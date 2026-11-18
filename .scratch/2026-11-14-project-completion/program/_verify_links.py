import os, re, sys
ROOT = 'D:/vibe/pathlm'
targets = [
    'docs/plan.md',
    '.scratch/2026-11-14-project-completion/program/CURRENT-DECISION-20261118.md',
]
link_re = re.compile(r'\[[^\]]*\]\(([^)]+)\)')
bad = []
ok = 0
for rel in targets:
    p = os.path.join(ROOT, rel)
    base = os.path.dirname(p)
    t = open(p, encoding='utf-8').read()
    for m in link_re.finditer(t):
        u = m.group(1).strip()
        if u.startswith(('http://', 'https://', '#', 'mailto:')):
            continue
        u2 = u.split('#')[0]
        if not u2:
            continue
        if u2.startswith('/'):
            cand = u2.lstrip('/')
        else:
            cand = os.path.normpath(os.path.join(base, u2)).replace('\\', '/')
        if not os.path.exists(cand):
            bad.append((rel, u))
        else:
            ok += 1
print('links ok', ok, 'bad', len(bad))
for b in bad:
    print('BAD', b[0], '->', b[1])

# which link-bearing files does plan.md / decision point into?
# confirm the 27 check_docs violations do not implicate either of these files
import subprocess
r = subprocess.run([sys.executable, '-X', 'utf8', 'tools/check_docs.py', '--check'],
                   cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
out = (r.stdout or '') + (r.stderr or '')
print('check_docs rc', r.returncode)
import re as _re
mine = [l for l in out.split('\n') if l.strip().startswith(('docs/plan.md', '.scratch/2026-11-14-project-completion/program/'))]
print('violations mentioning my two files:', len(mine))
for l in mine:
    print('MINE', l[:200])
