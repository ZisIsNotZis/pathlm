import hashlib, os
SLICE = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating'
p = os.path.join(SLICE,'RESEARCH.md')
b = open(p,'rb').read()
start = b.find(b'## 6 ')
span = b[start:]
print('start_byte', start, 'span_len', len(span))
print('span_sha', hashlib.sha256(span).hexdigest())
print('expect    579a07c7c4f8e33e9459804587feb4b213d82bafb5b41d69a52ef301373e9188')
# line number of start
print('start_line_1based', b[:start].count(b'\n')+1)

EXPD = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/experiments/20261118-hook-exit-gpu'
t = open(os.path.join(EXPD,'CALIBRATED-DEV-RESULT.md'),'r',encoding='utf-8').read()
print('\n===== CALIBRATED-DEV-RESULT.md (%d chars) =====' % len(t))
print(t)
