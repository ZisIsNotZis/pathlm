import os, re, subprocess, sys, time
ROOT = 'D:/vibe/pathlm'

# 1) bare backticked paths introduced in plan.md / decision file: do they resolve?
path_re = re.compile(r'`([^`\s]+\.(?:md|json|py|yaml|txt))`')
files = ['docs/plan.md',
         '.scratch/2026-11-14-project-completion/program/CURRENT-DECISION-20261118.md']
for rel in files:
    p = os.path.join(ROOT, rel)
    base = os.path.dirname(p)
    t = open(p, encoding='utf-8').read()
    seen = set()
    bad = []
    for m in path_re.finditer(t):
        u = m.group(1)
        if u in seen:
            continue
        seen.add(u)
        if u.startswith('/') or ':' in u or u.startswith('axes/') or '/' not in u:
            # repo-root-relative or bare filename: try both root and local
            cands = [os.path.join(ROOT, u), os.path.join(base, u)]
        else:
            cands = [os.path.normpath(os.path.join(base, u))]
        if not any(os.path.exists(c.replace('\\', '/')) for c in cands):
            bad.append(u)
    print('==', rel, 'distinct backticked paths', len(seen), 'unresolved', len(bad))
    for u in bad:
        print('   UNRESOLVED', u)

# 2) are the 27 check_docs violations historical? check git status + mtime of each
r = subprocess.run([sys.executable, '-X', 'utf8', 'tools/check_docs.py', '--check'],
                   cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
out = (r.stdout or '') + (r.stderr or '')
vfiles = set()
for line in out.split('\n'):
    m = re.match(r'^([^\s:]+\.[a-z]+):\d+ →', line.strip())
    if m:
        vfiles.add(m.group(1))
print('\nviolating files', len(vfiles))
st = subprocess.run(['git', '-C', ROOT, 'status', '--porcelain'], capture_output=True, text=True, encoding='utf-8', errors='replace').stdout
status_map = {}
for line in st.split('\n'):
    if not line.strip():
        continue
    code, path = line[:2], line[3:].strip()
    status_map[path] = code
for f in sorted(vfiles):
    fp = os.path.join(ROOT, f)
    mt = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(fp).st_mtime)) if os.path.exists(fp) else 'MISSING'
    print('%-95s %s  mtime=%s' % (f, status_map.get(f, 'clean'), mt))
