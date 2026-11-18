import os, json
EXPD = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu'
SCR = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit'
SIB = r'D:/vibe/pathlm/axes/2-depth/20261118-wide-depth-4v8'
out = {}
for tag, d in (('EXPD',EXPD),('SCR',SCR),('SIB',SIB)):
    pc = os.path.join(d,'__pycache__')
    files = {}
    if os.path.isdir(pc):
        for n in sorted(os.listdir(pc)):
            q=os.path.join(pc,n); files[n]=[os.path.getsize(q), round(os.path.getmtime(q))]
    # also record top-level file mtimes/sizes of the slice root of SIB src
    out[tag]=files
print(json.dumps(out, indent=1, ensure_ascii=False))
# record the whole experiments dir listing with mtimes as a before/after guard
def lst(d):
    r={}
    for n in sorted(os.listdir(d)):
        q=os.path.join(d,n)
        if os.path.isfile(q): r[n]=[os.path.getsize(q), round(os.path.getmtime(q))]
    return r
print('EXPD files', json.dumps(lst(EXPD), ensure_ascii=False))
print('SCR  files', json.dumps(lst(SCR), ensure_ascii=False))
