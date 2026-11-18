import os, re, glob as globmod
ROOT = 'D:/vibe/pathlm'
path_re = re.compile(r'`([^`\s]+\.(?:md|json|py|yaml|txt))`')
files = ['docs/plan.md',
         '.scratch/2026-11-14-project-completion/program/CURRENT-DECISION-20261118.md']
for rel in files:
    p = os.path.join(ROOT, rel)
    base = os.path.dirname(p)
    t = open(p, encoding='utf-8').read()
    seen = []
    for m in path_re.finditer(t):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    bad, wild = [], []
    for u in seen:
        if '*' in u:
            wild.append(u)
            continue
        cands = [os.path.join(base, u), os.path.join(ROOT, u)]
        if not any(os.path.exists(os.path.normpath(c)) for c in cands):
            bad.append(u)
    print('==', rel)
    print('   distinct', len(seen), '| resolved', len(seen) - len(bad) - len(wild),
          '| wildcard', len(wild), '| UNRESOLVED', len(bad))
    for u in wild:
        print('   wildcard:', u, '->', len(globmod.glob(os.path.join(ROOT, u))) or len(globmod.glob(os.path.join(base, u))), 'matches')
    for u in bad:
        print('   UNRESOLVED:', u)
