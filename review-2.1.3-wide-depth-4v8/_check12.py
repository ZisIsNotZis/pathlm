import io
import json
import os

NL = chr(10)
BASE = r'D:\vibe\pathlm\axes\2-depth\2.1.3-repeating\experiments\20261118-wide-depth-4v8'
out = io.StringIO()
W = out.write
R = json.load(open(os.path.join(BASE, 'results.json'), encoding='utf-8'))
cfg = R['resolved_config']

W('=== resolved_config ===' + NL)
W(json.dumps(cfg, ensure_ascii=False, indent=1) + NL)

W(NL + '=== claim: five-candidate closed set / argmax ===' + NL)
W('candidate_ids: ' + json.dumps(R['candidate_ids'], ensure_ascii=False) + NL)
W('candidate_labels: ' + json.dumps(cfg.get('candidate_labels'), ensure_ascii=False) + NL)
bad_len = []
argmax_ok = 0
argmax_bad = []
for split in ['dev', 'test']:
    for r in R['facts'][split]:
        for arm in ['4', '8']:
            lg = r['arms'][arm]['candidate_logits']
            if len(lg) != 5:
                bad_len.append((split, r['id'], arm, len(lg)))
            # recompute argmax -> prediction
            idx = max(range(len(lg)), key=lambda i: lg[i])
            pred = R['candidate_ids'][idx]
            if pred == r['arms'][arm]['prediction']:
                argmax_ok += 1
            else:
                argmax_bad.append((split, r['id'], arm, pred, r['arms'][arm]['prediction']))
W('logits length != 5: %d %s' % (len(bad_len), bad_len[:5]) + NL)
W('argmax reproduces prediction: %d / %d' % (argmax_ok, argmax_ok + len(argmax_bad)) + NL)
W('mismatches: %s' % (argmax_bad[:5],) + NL)

W(NL + '=== claim: task reconciliation (same input tokens / positions / targets) ===' + NL)
tok_mismatch = []
for split in ['dev', 'test']:
    for r in R['facts'][split]:
        t4 = r['arms']['4']['input_tokens']
        t8 = r['arms']['8']['input_tokens']
        if t4 != t8:
            tok_mismatch.append((split, r['id'], t4, t8))
W('facts input_tokens mismatch: %d' % len(tok_mismatch) + NL)
W('  samples: %s' % (tok_mismatch[:5],) + NL)

W(NL + '--- text rows keys ---' + NL)
for split in ['dev', 'test']:
    r = R['text'][split][0]
    W('%s: %s' % (split, json.dumps(sorted(r.keys()), ensure_ascii=False)) + NL)
    W('  arms keys: %s' % json.dumps(sorted(r['arms'].keys()), ensure_ascii=False) + NL)
    W('  arm4: %s' % json.dumps({k: v for k, v in r['arms']['4'].items() if k != 'hidden'}, ensure_ascii=False)[:600] + NL)

tok_mismatch_t = []
for split in ['dev', 'test']:
    for r in R['text'][split]:
        a4, a8 = r['arms']['4'], r['arms']['8']
        if a4.get('input_tokens') != a8.get('input_tokens'):
            tok_mismatch_t.append((split, r['id'], a4.get('input_tokens'), a8.get('input_tokens')))
W('text input_tokens mismatch: %d %s' % (len(tok_mismatch_t), tok_mismatch_t[:5]) + NL)

W(NL + '=== claim: caliber (bf16 / eager / use_cache False / block calls) ===' + NL)
uc_bad = []
blocks = set()
for split in ['dev', 'test']:
    for r in R['facts'][split]:
        for arm in ['4', '8']:
            a = r['arms'][arm]
            if a.get('use_cache') is not False:
                uc_bad.append((split, r['id'], arm, a.get('use_cache')))
            blocks.add((arm, a.get('actual_block_calls'), a.get('expected_block_calls')))
for split in ['dev', 'test']:
    for r in R['text'][split]:
        for arm in ['4', '8']:
            a = r['arms'][arm]
            if a.get('use_cache') is not False:
                uc_bad.append((split, r['id'], arm, a.get('use_cache')))
            blocks.add((arm, a.get('actual_block_calls'), a.get('expected_block_calls')))
W('use_cache not False: %d %s' % (len(uc_bad), uc_bad[:5]) + NL)
W('distinct (arm, actual, expected) block calls: ' + json.dumps(sorted(blocks)) + NL)
W('depths: ' + json.dumps(cfg.get('depths')) + NL)
W('trained flag: ' + json.dumps(R.get('trained')) + NL)
W('model_run: ' + json.dumps(R.get('model_run'), ensure_ascii=False)[:800] + NL)
W('code_hashes: ' + json.dumps(R.get('code_hashes'), ensure_ascii=False) + NL)
W('source_commit: ' + json.dumps(R.get('source_commit')) + NL)

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_c12.out')
open(_p, 'w', encoding='utf-8', newline='').write(out.getvalue())
print('WROTE', _p)
