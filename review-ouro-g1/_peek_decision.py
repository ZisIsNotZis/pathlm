import os

p = 'D:/vibe/pathlm/.scratch/2026-11-14-project-completion/program/CURRENT-DECISION-20261118.md'
try:
    b = open(p, 'rb').read()
    t = b.decode('utf-8')
except OSError as e:
    print('OSError', e)
    raise SystemExit(0)
print('size', len(b))
for i, l in enumerate(t.split('\n'), 1):
    if any(k in l for k in ['更浅更差', '推翻', '一正一负', '两正两负', '2.1.3', '双深度']):
        print(i, '|', l[:600])
