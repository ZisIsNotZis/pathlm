import os
EXPD = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu'
SCR = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/.scratch/2026-11-18-hook-exit'
SIB = r'D:/vibe/pathlm/axes/2-depth/20261118-wide-depth-4v8'
p = os.path.join(SIB,'study.py')
print('sibling study.py exists', os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else '')
s = open(p,encoding='utf-8').read()
import re
i = s.find('def paired_summary')
print('=== paired_summary region ===')
print(s[i-200:i+2500])
j = s.find('def classify_saturation')
print('=== classify_saturation ===')
print(s[j:j+1500])
print('=== bootstrap_seed / marginal refs in config.json ===')
import json
cfg = json.loads(open(os.path.join(EXPD,'config.json'),'rb').read().decode('utf-8'))
print(json.dumps(cfg, indent=1, ensure_ascii=False))
