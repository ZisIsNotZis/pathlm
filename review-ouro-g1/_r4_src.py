import os, json, hashlib
EXPD = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu'
SCR = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit'

print('== __pycache__ in EXPD')
pc = os.path.join(EXPD,'__pycache__')
for n in sorted(os.listdir(pc)):
    q=os.path.join(pc,n); print('  %10d %.0f %s' % (os.path.getsize(q), os.path.getmtime(q), n))
print('== __pycache__ in SCR')
pc2 = os.path.join(SCR,'__pycache__')
for n in sorted(os.listdir(pc2)):
    q=os.path.join(pc2,n); print('  %10d %.0f %s' % (os.path.getsize(q), os.path.getmtime(q), n))

print('\n===== study_gpu.py =====')
print(open(os.path.join(EXPD,'study_gpu.py'),encoding='utf-8').read())
