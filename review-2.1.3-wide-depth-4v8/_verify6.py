import hashlib
import io
import json
import os
import subprocess
import datetime

NL = chr(10)
BASE = r'D:\vibe\pathlm\axes\2-depth\2.1.3-repeating\experiments\20261118-wide-depth-4v8'
ROOT = r'D:\vibe\pathlm'
REPORT = os.path.join(BASE, 'REPORT.md')
out = io.StringIO()
W = out.write


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def git(*a):
    r = subprocess.run(['git', '-C', ROOT] + list(a), capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    return r.stdout.strip() if r.returncode == 0 else 'ERR:' + r.stderr.strip()[:200]


b = open(REPORT, 'rb').read()
t = b.decode('utf-8')
lines = t.split(NL)
W('REPORT bytes %d sha %s LF %d fffd %d crlf %d' % (len(b), hashlib.sha256(b).hexdigest(),
  t.count(NL), t.count(chr(0xFFFD)), t.count(chr(13) + NL)) + NL)
W('mtime %s' % datetime.datetime.fromtimestamp(os.path.getmtime(REPORT)).strftime('%H:%M:%S') + NL)
W('lines total(after split) %d' % len(lines) + NL + NL)

W('=== REPORT 41-72 ===' + NL)
for i in range(40, min(72, len(lines))):
    W('%4d| %s' % (i + 1, lines[i]) + NL)

W(NL + '=== REPORT tail (last 20) ===' + NL)
for i in range(max(0, len(lines) - 20), len(lines)):
    W('%4d| %s' % (i + 1, lines[i]) + NL)

W(NL + '=== prereg_binding.json FULL ===' + NL)
d = json.load(open(os.path.join(BASE, 'prereg_binding.json'), encoding='utf-8'))
W(json.dumps(d, ensure_ascii=False, indent=1) + NL)

W(NL + '=== GIT slice status ===' + NL)
W((git('status', '--porcelain', '--', 'axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8') or '(clean)') + NL)
W('HEAD ' + git('rev-parse', '--short', 'HEAD') + NL)
W('recent log:' + NL + git('log', '--oneline', '-4') + NL)

W(NL + '=== contract files: 869b54f1 vs disk ===' + NL)
C = '869b54f1'
rel = 'axes/2-depth/2.1.3-repeating/experiments/20261118-wide-depth-4v8/'
for f in ['README.md', 'PROTOCOL.md', 'run.py', 'study.py', 'test_study.py', 'config.json', '.gitattributes']:
    db = git('hash-object', os.path.join(BASE, f))
    hb = git('rev-parse', '%s:%s%s' % (C, rel, f))
    W('%-16s disk=%s head=%s %s' % (f, db[:12], hb[:12], 'MATCH' if db == hb and not db.startswith('ERR') else 'DIFF') + NL)

W(NL + '=== REPORT.md git history ===' + NL)
W(git('log', '--oneline', '-3', '--', rel + 'REPORT.md') + NL)
W('REPORT@%s blob=%s' % (C, git('rev-parse', '%s:%sREPORT.md' % (C, rel))[:12]) + NL)
W('REPORT on disk blob=%s' % git('hash-object', REPORT)[:12] + NL)

# independent recompute
W(NL + '=== results.json structure ===' + NL)
R = json.load(open(os.path.join(BASE, 'results.json'), encoding='utf-8'))
W('top keys: ' + json.dumps(list(R.keys()), ensure_ascii=False) + NL)


def shape(o, path='', depth=0):
    if depth > 3:
        return
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (dict, list)):
                W('%s%s/%s -> %s(%d)' % ('  ' * depth, path, k, type(v).__name__, len(v)) + NL)
            shape(v, path + '/' + str(k), depth + 1)

shape(R)

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_v6.out')
open(_p, 'w', encoding='utf-8', newline='').write(out.getvalue())
print('WROTE', _p, len(out.getvalue()), 'chars')
