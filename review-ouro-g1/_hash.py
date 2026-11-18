import hashlib

for p in ['REPORT.md', '_addendum.md']:
    b = open(p, 'rb').read()
    print(p, len(b), hashlib.sha256(b).hexdigest(), 'lines', b.count(b'\n'), 'CRLF', b.count(b'\r\n'))

t = open('REPORT.md', encoding='utf-8').read()
print('九项', t.count('九项'), '不是真人验收', t.count('不是真人验收'), 'PASS串', t.count('PASS'))
print('L16:', t.split('\n')[15][:200])
