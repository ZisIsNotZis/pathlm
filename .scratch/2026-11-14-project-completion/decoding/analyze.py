"""冻结模型已运行后的纯JSON复算与结果摘要；不导入torch。"""
import hashlib,json,math,random
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[2]
E=R/'axes/6-predict/6.3.3-latent-regression/experiments/20261114-native-decoding-control';O=E/'evidence/run-01'
load=lambda p:json.loads(p.read_text(encoding='utf8'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
result=load(O/'results.json');cfg=result['resolved_config'];ledger=load(E/'evidence/gpu-ledger.json')
parent=load(R/cfg['parent_results'])
assert result['complete'] and result['parent_greedy_gate_complete']
assert len(result['greedy'])==16 and len(result['sampled'])==64
assert result['teacher_content_before']==result['teacher_content_after']==cfg['teacher_content_sha256']
assert result['checkpoint_file_before']==result['checkpoint_file_after']==cfg['teacher_file_sha256']
assert result['all_parameter_gradients_none']
assert ledger['gpu_active_seconds']<=300 and len(ledger['stages'])==1 and ledger['stages'][0]['state']=='settled' and ledger['stages'][0]['complete']
assert not result['cleanup_errors']
def metrics(tokens):
    g4=[tuple(tokens[i:i+4]) for i in range(len(tokens)-3)];g2=[tuple(tokens[i:i+2]) for i in range(len(tokens)-1)]
    longest=run=0;prev=None
    for token in tokens:run=run+1 if token==prev else 1;longest=max(longest,run);prev=token
    return {'repeat4_rate':1-len(set(g4))/len(g4),'distinct2_rate':len(set(g2))/len(g2),'max_identical_run':longest}
rows=[]
for sample in result['greedy']+result['sampled']:
    tokens=sample['tokens'];trace=sample['trace'];assert len(tokens)==len(trace)==192
    assert sample['offset']==90000000+sample['prompt_index']*256
    measured=metrics(tokens)
    for key,v in measured.items():assert abs(v-sample[key])<1e-12,key
    if sample['mode']=='greedy':assert tokens==parent['streams'][sample['prompt_index']]['arms']['native_ar']['tokens']
    else:
        assert sample['seed']==sample['base_seed']+1000*sample['prompt_index'];rng=random.Random(sample['seed'])
    for i,t in enumerate(trace):
        assert t['step']==i and t['selected_token']==tokens[i]
        assert 0<t['selected_probability']<=t['top1_probability']+1e-12<=1+1e-12
        assert abs(math.log(t['selected_probability'])-t['selected_log_probability'])<1e-12
        assert t['top1_probability']<=t['top5_mass']<=1+1e-12
        assert t['entropy_nats']>=-math.log(t['top1_probability'])-1e-12
        if sample['mode']=='greedy':assert t['uniform'] is None and t['selected_token']==t['top1_token']
        else:assert t['uniform']==rng.random()
    assert abs(sample['self_nll_nats']+sum(t['selected_log_probability'] for t in trace))<1e-10
    record={**measured,'prompt_index':sample['prompt_index'],'mode':sample['mode'],'seed':sample['seed'],
            'mean_entropy_nats':sum(t['entropy_nats'] for t in trace)/192,
            'mean_top1_probability':sum(t['top1_probability'] for t in trace)/192,
            'mean_top5_mass':sum(t['top5_mass'] for t in trace)/192,
            'non_argmax_fraction':sum(t['selected_token']!=t['top1_token'] for t in trace)/192,
            'true_continuation_match_rate':sample['true_continuation_hits']/192,
            'self_nll_nats_per_byte':sample['self_nll_nats']/192}
    rows.append(record)
differences=[]
for pi in range(16):
    g=next(row for row in rows if row['prompt_index']==pi and row['mode']=='greedy')
    samples=[row for row in rows if row['prompt_index']==pi and row['mode']=='ancestral_t1'];assert len(samples)==4
    differences.append(sum(s['repeat4_rate'] for s in samples)/4-g['repeat4_rate'])
    anchor=result['greedy'][pi]['trace'][0]['distribution_sha256']
    assert all(row['trace'][0]['distribution_sha256']==anchor for row in result['sampled'] if row['prompt_index']==pi)
rng=random.Random(cfg['bootstrap_seed']);B=cfg['bootstrap_resamples']
draws=sorted(sum(rng.choices(differences,k=16))/16 for _ in range(B))
paired={'delta':sum(differences)/16,'ci95':[draws[int(.025*(B-1))],draws[int(.975*(B-1))]],'prompt_differences':differences,
        'unit':'prompt','clusters':16,'resamples':B,'direction':'ancestral_minus_greedy'}
assert paired==result['paired_repeat4']
keys=[k for k in rows[0] if k not in ['prompt_index','mode','seed']]
means={mode:{k:sum(row[k] for row in rows if row['mode']==mode)/sum(row['mode']==mode for row in rows) for k in keys}
       for mode in ['greedy','ancestral_t1']}
for rel,h in result['used_code_sha256'].items():assert sha(R/rel)==h,rel
assert sha(R/cfg['teacher_checkpoint'])==cfg['teacher_file_sha256']
state=load(P/'run-01/supervisor-state.json');assert state['phase']=='complete' and state['child_exit']==0 and state['final_gpu_lock_exists'] is False
support=E/'evidence/execution-support';support.mkdir(exist_ok=True)
launcher=P/'persistent_decode.py';launch=load(P/'run-01/launch-request.json');assert sha(launcher)==launch['source_sha256']
lock=R/'.scratch/2026-11-13-gpu-resume/environment/gpu_lock.py';assert sha(lock)==cfg['readonly_source_sha256'][lock.relative_to(R).as_posix()]
snap=[]
for path in [launcher,lock]:
    target=support/path.name;target.write_bytes(path.read_bytes());assert sha(target)==sha(path)
    snap.append({'original':path.relative_to(R).as_posix(),'snapshot':target.relative_to(E).as_posix(),'sha256':sha(path),'post_run_snapshot':True})
for path in [P/'EXECUTION-APPROVAL.json',P/'manifest.json',P/'run-01/launch-request.json',P/'run-01/supervisor-state.json',P/'run-01/stdout.txt',P/'run-01/stderr.txt']:
    (support/path.name).write_bytes(path.read_bytes())
summary={'scope':'单冻结teacher、byte256、16固定prompt、4采样seed；只变选择规则，不是新语言生成方法',
    'parent_greedy_exact_match_streams':16,'parent_greedy_exact_match_tokens':16*192,'sampling_streams':64,'generated_tokens_per_stream':192,
    'paired_repeat4':paired,'mode_means':means,'per_stream_metrics':rows,'teacher_content_sha256':result['teacher_content_after'],
    'teacher_checkpoint_file_sha256':result['checkpoint_file_after'],'all_gradients_none':True,'gpu_seconds':ledger['gpu_active_seconds'],
    'actual_git_head':result['git_head'],'git_dirty':result['git_dirty'],'own_job_final_lock_released':True,
    'no_claim_about_later_gpu_owners':True,'resources':load(O/'resources.json'),'raw_result_sha256':sha(O/'results.json'),
    'complete_blinded_samples':(O/'complete-samples.raw.txt').relative_to(E).as_posix(),
    'blind_key':(O/'samples-key.json').relative_to(E).as_posix(),'independent_full_sample_reading':'pending fresh reviewer',
    'execution_support_snapshots':snap,'language_quality_passed':False,'latent_mechanism_verdict':None,'model_rerun_for_analysis':False}
(E/'summary.json').write_bytes((json.dumps(summary,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
(support/'sources.json').write_bytes((json.dumps(snap,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
print(json.dumps({'means':means,'paired':paired,'gpu_seconds':summary['gpu_seconds'],'teacher_sha':summary['teacher_content_sha256']},ensure_ascii=False,indent=2))
