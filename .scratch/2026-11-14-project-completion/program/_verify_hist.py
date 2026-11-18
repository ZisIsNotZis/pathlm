import os, re, subprocess, sys
ROOT = 'D:/vibe/pathlm'
r = subprocess.run([sys.executable, '-X', 'utf8', 'tools/check_docs.py', '--check'],
                   cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
out = (r.stdout or '') + (r.stderr or '')
viol = []
for line in out.split('\n'):
    m = re.match(r'^([^\s:]+\.md):(\d+) → (.+)$', line.strip())
    if m:
        viol.append((m.group(1), int(m.group(2)), m.group(3)))
print('parsed violations', len(viol))

status = {}
for line in subprocess.run(['git', '-C', ROOT, 'status', '--porcelain'], capture_output=True,
                           text=True, encoding='utf-8', errors='replace').stdout.split('\n'):
    if line.strip():
        status[line[3:].strip()] = line[:2]

for f, ln, tgt in viol:
    st = status.get(f, 'clean')
    verdict = 'HISTORICAL (file unmodified vs HEAD)' if st == 'clean' else 'CHECK-DIFF'
    print('%-6s %-58s L%-4d %-45s %s' % (st, f, ln, tgt[:45], verdict))

# for the 2 modified files, is the violating line inside an added hunk?
import difflib
for f in sorted({v[0] for v in viol}):
    if status.get(f, 'clean') == 'clean':
        continue
    print('\n=== DIFF ANALYSIS', f, status.get(f))
    old = subprocess.run(['git', '-C', ROOT, 'show', 'HEAD:' + f], capture_output=True).stdout.decode('utf-8', 'replace').split('\n')
    new = open(os.path.join(ROOT, f), encoding='utf-8').read().split('\n')
    added = set()
    sm = difflib.SequenceMatcher(None, old, new)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ('insert', 'replace'):
            for j in range(j1, j2):
                added.add(j + 1)
    for vf, ln, tgt in viol:
        if vf != f:
            continue
        print('  L%-4d %-45s -> %s' % (ln, tgt[:45], 'ADDED THIS ROUND' if ln in added else 'pre-existing line'))
