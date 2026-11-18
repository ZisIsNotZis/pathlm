import io
import json
import os

NL = chr(10)
BASE = r'D:\vibe\pathlm\axes\2-depth\2.1.3-repeating\experiments\20261118-wide-depth-4v8'
out = io.StringIO()
W = out.write

R = json.load(open(os.path.join(BASE, 'results.json'), encoding='utf-8'))

W('=== facts dev[0] keys ===' + NL)
facts_dev = R['facts']['dev']
facts_test = R['facts']['test']
W(json.dumps(sorted(facts_dev[0].keys()), ensure_ascii=False) + NL)
W(NL + '=== facts dev[0] full ===' + NL)
W(json.dumps(facts_dev[0], ensure_ascii=False, indent=1) + NL)


def scope_delta(rows, label):
    """rows: list of fact records. Return per-scope delta of target NLL (8 minus 4)."""
    W(NL + '--- %s (n=%d) ---' % (label, len(rows)) + NL)
    if not rows:
        return
    # discover field names holding per-arm target nll
    k = sorted(rows[0].keys())
    W('keys: ' + json.dumps(k, ensure_ascii=False) + NL)


scope_delta(facts_dev, 'dev all')
scope_delta(facts_test, 'test all')

W(NL + '=== summary.facts.dev ===' + NL)
W(json.dumps(R['summary']['facts']['dev'], ensure_ascii=False, indent=1) + NL)
W(NL + '=== summary.facts.test ===' + NL)
W(json.dumps(R['summary']['facts']['test'], ensure_ascii=False, indent=1) + NL)
W(NL + '=== summary.text ===' + NL)
W(json.dumps(R['summary']['text'], ensure_ascii=False, indent=1) + NL)

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_rc.out')
open(_p, 'w', encoding='utf-8', newline='').write(out.getvalue())
print('WROTE', _p, len(out.getvalue()))
