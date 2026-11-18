import io
import json
import os

NL = chr(10)
BASE = r'D:\vibe\pathlm\axes\2-depth\2.1.3-repeating\experiments\20261118-wide-depth-4v8'
R = json.load(open(os.path.join(BASE, 'results.json'), encoding='utf-8'))
labels = R['resolved_config']['candidate_labels']
out = io.StringIO()
W = out.write
ok = 0
bad = []
for split in ['dev', 'test']:
    for r in R['facts'][split]:
        for arm in ['4', '8']:
            lg = r['arms'][arm]['candidate_logits']
            idx = max(range(5), key=lambda i: lg[i])
            pred = labels[idx]
            if pred == r['arms'][arm]['prediction']:
                ok += 1
            else:
                bad.append((split, r['id'], arm, pred, r['arms'][arm]['prediction'], r['answer'], r['supported']))
W('argmax(candidate_labels) reproduces prediction: %d / %d' % (ok, ok + len(bad)) + NL)
W('mismatches: ' + json.dumps(bad[:8], ensure_ascii=False) + NL)
W('labels: ' + json.dumps(labels) + NL)

# unknown refusal semantics: is 'unknown' a candidate label?
W(NL + 'unknown is in candidate set: ' + str('unknown' in labels) + NL)
for split in ['dev', 'test']:
    rows = R['facts'][split]
    mis = [r for r in rows if not r['supported']]
    W('%s missing rows sample: ' % split + json.dumps([(r['id'], r['answer'], r['arms']['4']['prediction'], r['arms']['8']['prediction']) for r in mis[:4]], ensure_ascii=False) + NL)

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_am.out')
open(_p, 'w', encoding='utf-8', newline='').write(out.getvalue())
print('WROTE', _p)
