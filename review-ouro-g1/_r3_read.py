import os
EXPD = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu'
for n in ['_verify_calibrated.py','_placement_power.py']:
    p = os.path.join(EXPD,n)
    print('='*30, n, len(open(p,'rb').read()))
    print(open(p,encoding='utf-8').read())
