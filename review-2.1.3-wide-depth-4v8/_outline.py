import io
import os

NL = chr(10)
p = r'D:\vibe\pathlm\review-2.1.3-wide-depth-4v8\REVIEW.md'
t = open(p, encoding='utf-8').read()
lines = t.split(NL)
out = io.StringIO()
W = out.write
W('bytes %d LF %d fffd %d crlf %d' % (len(t.encode('utf-8')), t.count(NL), t.count(chr(0xFFFD)), t.count(chr(13) + NL)) + NL)
W('split lines %d' % len(lines) + NL + NL)
for i, l in enumerate(lines):
    if l.startswith('#') or l.startswith('| ') and ('PASS' in l or 'FAIL' in l or '判' in l):
        W('%4d| %s' % (i + 1, l) + NL)

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ol.out')
open(_p, 'w', encoding='utf-8', newline='').write(out.getvalue())
print('WROTE', _p)
