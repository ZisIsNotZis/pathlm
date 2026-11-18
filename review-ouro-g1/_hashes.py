import hashlib, os, sys

EXPD = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu'
SCR  = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit'
SLICE = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating'

files = [
    ('CALIBRATED-DEV-RESULT.md', os.path.join(EXPD,'CALIBRATED-DEV-RESULT.md')),
    ('PLACEMENT-POWER-20261118.md', os.path.join(EXPD,'PLACEMENT-POWER-20261118.md')),
    ('_verify_calibrated.py', os.path.join(EXPD,'_verify_calibrated.py')),
    ('_placement_power.py', os.path.join(EXPD,'_placement_power.py')),
    ('config.json', os.path.join(EXPD,'config.json')),
    ('thresholds-g1.json', os.path.join(EXPD,'thresholds-g1.json')),
    ('study_gpu.py', os.path.join(EXPD,'study_gpu.py')),
    ('adaptive.py', os.path.join(EXPD,'adaptive.py')),
    ('PROTOCOL-gpu.md', os.path.join(EXPD,'PROTOCOL-gpu.md')),
    ('gate-calibrated-20261118.json', os.path.join(SCR,'gate-calibrated-20261118.json')),
    ('gate-calibrated-20261118-binding.json', os.path.join(SCR,'gate-calibrated-20261118-binding.json')),
    ('gate-calibrated-20261118.log', os.path.join(SCR,'gate-calibrated-20261118.log')),
    ('separability-cpu-20261118.json', os.path.join(SCR,'separability-cpu-20261118.json')),
    ('gate_calibrated.py', os.path.join(SCR,'gate_calibrated.py')),
    ('gate_frozen.py', os.path.join(SCR,'gate_frozen.py')),
    ('gate_policy_dev.py', os.path.join(SCR,'gate_policy_dev.py')),
    ('probe_hook_exit.py', os.path.join(SCR,'probe_hook_exit.py')),
    ('RESEARCH.md', os.path.join(SLICE,'RESEARCH.md')),
]
for name, p in files:
    if not os.path.exists(p):
        print('MISSING\t%s' % name); continue
    b = open(p,'rb').read()
    print('%-42s %8d  %s  mtime=%.0f' % (name, len(b), hashlib.sha256(b).hexdigest(), os.path.getmtime(p)))

# also list the experiments dir and .scratch dir to see what else exists
def ls(d, tag):
    print('\n== %s : %s' % (tag, d))
    if not os.path.isdir(d):
        print('  (not a dir)'); return
    for n in sorted(os.listdir(d)):
        q = os.path.join(d,n)
        try: sz = os.path.getsize(q) if os.path.isfile(q) else -1
        except Exception: sz = -2
        print('  %10d  %s%s' % (sz, n, '/' if os.path.isdir(q) else ''))

ls(EXPD, 'experiments/20261118-hook-exit-gpu')
ls(SCR, '.scratch/2026-11-18-hook-exit')

# RESEARCH.md section 6 span: find it by content
p = os.path.join(SLICE,'RESEARCH.md')
b = open(p,'rb').read()
print('\nRESEARCH.md total bytes', len(b))
# locate occurrences of '## 6' style headers
import re
for m in re.finditer(rb'(?m)^##+ .*$', b):
    print('  hdr at', m.start(), m.group()[:60])
