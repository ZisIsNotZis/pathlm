"""新原生解码控制。无训练；需root当前审批、实时绑定及同进程GPU锁。"""
import argparse,datetime,hashlib,json,os,random,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[4]
REQUIRED=['README.md','config.json','native_decoding.py','run.py','test_native_decoding.py','.gitattributes']
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import native_decoding as N


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--approval',required=True);parser.add_argument('--out',required=True);a=parser.parse_args()
    out=Path(a.out).resolve()
    if not out.is_relative_to(HERE/'evidence'):raise RuntimeError('output must be new evidence within this experiment')
    if (out/'results.json').exists() or (out/'failure.json').exists():raise FileExistsError('never overwrite or automatically retry')
    approval=json.loads(Path(a.approval).read_text(encoding='utf8'));cfg=json.loads((HERE/'config.json').read_text(encoding='utf8'))
    if approval.get('experiment')!=HERE.relative_to(ROOT).as_posix() or approval.get('gpu_wall_budget_minutes')!=5:raise RuntimeError('wrong experiment/budget approval')
    for flag in ['protocol_accepted','backend_accepted','environment_accepted']:
        if approval.get(flag) is not True:raise RuntimeError('missing accepted execution signal: '+flag)
    binding=json.loads((HERE/'prereg_binding.json').read_text(encoding='utf8'))
    bound=datetime.datetime.fromisoformat(binding['bound_at'])
    if bound.tzinfo is None or bound>=datetime.datetime.now(datetime.timezone.utc):raise RuntimeError('invalid actual preregistration time')
    for name in REQUIRED:
        h=file_sha(HERE/name)
        if approval['code_sha256'].get(name)!=h or binding['contract_files'].get(name)!=h:raise RuntimeError('approval/binding source mismatch: '+name)
    for rel,h in cfg['readonly_source_sha256'].items():
        if file_sha(ROOT/rel)!=h:raise RuntimeError('read-only dependency changed: '+rel)
    lock=Path('D:/tmp/pathlm_gpu.lock/holder_pid') if os.name=='nt' else Path('/tmp/pathlm_gpu.lock/holder_pid')
    if not lock.exists() or int(lock.read_text())!=os.getpid():raise RuntimeError('same-process GPU lock required')
    parent=ROOT/cfg['parent_experiment'];sys.path.insert(0,str(parent))
    from stage_lifecycle import StageLifecycle
    ledger=out.parent/'gpu-ledger.json'
    history=json.loads(ledger.read_text(encoding='utf8')) if ledger.exists() else {'gpu_active_seconds':0,'stages':[]}
    payload={'stage':'native_decoding_control','seed':cfg['sampling_base_seeds'][0],'complete':False,'resolved_config':cfg,
             'binding':binding,'execution_approval_sha256':file_sha(a.approval),
             'used_code_sha256':{**cfg['readonly_source_sha256'],**{(HERE/n).relative_to(ROOT).as_posix():file_sha(HERE/n) for n in REQUIRED}}}
    with StageLifecycle(history,ledger,out,payload,limit=300) as stage:
        def budget():
            import time
            if time.monotonic()>=stage.deadline:raise TimeoutError('five-minute GPU budget reached')
        import torch
        import backend as B
        from tools.run_provenance import write_results
        stage.results_writer=lambda p:write_results(out/'results.json',p,source=__file__,out_dir=HERE)
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        stage.add_cleanup('cuda_synchronize',torch.cuda.synchronize)
        stage.add_resource('torch',lambda:torch.__version__);stage.add_resource('device',torch.cuda.get_device_name)
        stage.add_resource('gpu_peak_allocated_bytes',torch.cuda.max_memory_allocated);torch.cuda.reset_peak_memory_stats()
        checkpoint=ROOT/cfg['teacher_checkpoint'];raw=ROOT/cfg['raw_path'];reference=ROOT/cfg['parent_results']
        for path,expected in [(checkpoint,cfg['teacher_file_sha256']),(raw,cfg['raw_sha256']),(reference,cfg['parent_results_sha256'])]:
            budget()
            if file_sha(path)!=expected:raise RuntimeError('parent/data input changed: '+str(path))
        parent_results=json.loads(reference.read_text(encoding='utf8'));parent_cfg=json.loads((parent/'config.json').read_text(encoding='utf8'))
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['config']!=parent_cfg:raise RuntimeError('parent checkpoint/config mismatch')
        model=B.make_teacher(parent_cfg,'cuda');model.load_state_dict(saved['state_dict']);B.freeze_teacher(model)
        before=B.state_sha(model)
        if before!=cfg['teacher_content_sha256']:raise RuntimeError('teacher tensor-content mismatch')
        stage.add_resource('teacher_device',lambda:str(model.embed.weight.device))
        payload.update(teacher_content_before=before,checkpoint_file_before=file_sha(checkpoint),
                       git_head=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip(),
                       git_dirty=bool(subprocess.run(['git','status','--porcelain'],cwd=ROOT,capture_output=True,text=True,check=True).stdout))
        data=B.ByteSource(raw,[90000000,95000000],0);stage.add_cleanup('close_raw',data.close)
        greedy=[];sampled=[];payload.update(greedy=greedy,sampled=sampled,parent_greedy_gate_complete=False)
        def logits_fn(prefix):
            budget()
            if torch.is_grad_enabled():raise RuntimeError('generation must be no-grad')
            x=torch.tensor([prefix],dtype=torch.long,device=model.embed.weight.device)
            h=B.hidden(model,x)[:,-1];logits=model.transforms[0](h)@model.embed.weight.T
            return logits[0].float().cpu().tolist()
        with torch.no_grad():
            # 全部父流保真通过之前绝不开始采样。
            for pi in range(cfg['n_prompts']):
                budget();offset=cfg['validation_start']+pi*cfg['prompt_stride']
                truth=data.at(offset,cfg['prompt_length']+cfg['new_tokens'],'cpu')[0].tolist()
                row=N.generate(truth[:cfg['prompt_length']],cfg['new_tokens'],logits_fn,'greedy',window=128)
                row.update(prompt_index=pi,offset=offset,true_continuation_hits=sum(x==y for x,y in zip(row['tokens'],truth[cfg['prompt_length']:])))
                greedy.append(row)
                N.require_parent_stream(row['tokens'],parent_results['streams'][pi]['arms']['native_ar']['tokens'],pi)
            payload['parent_greedy_gate_complete']=True
            for pi in range(cfg['n_prompts']):
                offset=cfg['validation_start']+pi*cfg['prompt_stride']
                truth=data.at(offset,cfg['prompt_length']+cfg['new_tokens'],'cpu')[0].tolist()
                for base_seed in cfg['sampling_base_seeds']:
                    budget();seed=base_seed+1000*pi
                    row=N.generate(truth[:cfg['prompt_length']],cfg['new_tokens'],logits_fn,'ancestral_t1',seed=seed,window=128)
                    row.update(prompt_index=pi,offset=offset,base_seed=base_seed,true_continuation_hits=sum(x==y for x,y in zip(row['tokens'],truth[cfg['prompt_length']:])))
                    if row['trace'][0]['distribution_sha256']!=greedy[pi]['trace'][0]['distribution_sha256']:raise RuntimeError('common initial conditional distribution changed')
                    sampled.append(row)
        if len(greedy)!=16 or len(sampled)!=64:raise RuntimeError('incomplete protocol output')
        payload['paired_repeat4']=N.summarize(greedy,sampled,cfg['bootstrap_seed'],cfg['bootstrap_resamples'])
        payload['delta_directions']={'paired_repeat4.delta':'arm_minus_comparator'}
        payload['delta_direction_note']='ancestral_t1 mean across four seeds minus greedy, then prompt clustered; lower repeat is not open quality'
        payload.update(teacher_content_after=B.state_sha(model),checkpoint_file_after=file_sha(checkpoint),all_parameter_gradients_none=all(p.grad is None for p in model.parameters()))
        if payload['teacher_content_after']!=before or payload['checkpoint_file_after']!=cfg['teacher_file_sha256'] or not payload['all_parameter_gradients_none']:raise RuntimeError('teacher/checkpoint conservation failed')
        # 全部生成样本可独立阅读；映射单存，不要求用户评分，不复制raw prompt。
        samples=[{'prompt_index':r['prompt_index'],'mode':r['mode'],'seed':r['seed'],'tokens':r['tokens']} for r in greedy+sampled]
        random.Random(cfg['blind_sample_seed']).shuffle(samples);key=[];chunks=[]
        for index,row in enumerate(samples):
            ident=f'S{index:03d}';key.append({'id':ident,'prompt_index':row['prompt_index'],'mode':row['mode'],'seed':row['seed']})
            chunks.append(ident+' prompt_offset='+str(cfg['validation_start']+row['prompt_index']*cfg['prompt_stride'])+'\n'+bytes(row['tokens']).decode('utf8',errors='backslashreplace')+'\n')
        (out/'complete-samples.raw.txt').write_text('\n'.join(chunks),encoding='utf8')
        (out/'samples-key.json').write_text(json.dumps(key,indent=2)+'\n',encoding='utf8')
        payload['complete']=True
    return 0


if __name__=='__main__':raise SystemExit(main())
