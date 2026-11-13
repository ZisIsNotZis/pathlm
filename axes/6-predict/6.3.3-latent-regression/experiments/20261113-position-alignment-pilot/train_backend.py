"""分阶段GPU入口。必须由同进程Windows锁启动器调用；无隐式自动训练。"""
import argparse,collections,datetime,hashlib,json,math,os,random,subprocess,sys,time
from dataclasses import asdict
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[4]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
REQUIRED=['README.md','config.json','BACKEND.md','backend.py','train_backend.py','interface.py','scoring.py','test_backend.py','stage_lifecycle.py','test_lifecycle.py']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def guard(approval):
    a=json.loads(Path(approval).read_text(encoding='utf8'))
    for flag in ['protocol_accepted','backend_accepted','environment_accepted']:
        if a.get(flag) is not True:raise RuntimeError('missing reviewed execution signal: '+flag)
    if a.get('gpu_wall_budget_minutes')!=20:raise RuntimeError('budget mismatch')
    for name in REQUIRED:
        if a['code_sha256'].get(name)!=sha(HERE/name):raise RuntimeError('approval source mismatch: '+name)
    b=json.loads((HERE/'prereg_binding.json').read_text(encoding='utf8'))
    bound=datetime.datetime.fromisoformat(b['bound_at'])
    if bound.tzinfo is None or bound>=datetime.datetime.now(datetime.timezone.utc):raise RuntimeError('invalid live preregistration time')
    for name in REQUIRED:
        if b['contract_files'].get(name)!=sha(HERE/name):raise RuntimeError('unbound contract: '+name)
    lock=Path('D:/tmp/pathlm_gpu.lock') if os.name=='nt' else Path('/tmp/pathlm_gpu.lock')
    if not (lock/'holder_pid').exists() or int((lock/'holder_pid').read_text())!=os.getpid():raise RuntimeError('same-process GPU lock required')
    return a,b


def save_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def bootstrap_mean(values,resamples,seed):
    rng=random.Random(seed);point=sum(values)/len(values)
    draws=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(resamples))
    return {'point':point,'ci95':[draws[int(.025*(resamples-1))],draws[int(.975*(resamples-1))]],'clusters':len(values),'unit':'prompt','resamples':resamples}


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['smoke','teacher','head','evaluate'],required=True)
    p.add_argument('--seed',type=int,choices=[0,1],default=0);p.add_argument('--approval',required=True)
    p.add_argument('--asset-root',required=True);p.add_argument('--out',required=True);p.add_argument('--ledger',required=True)
    args=p.parse_args();approval,binding=guard(args.approval)
    assets=Path(args.asset_root).resolve();out=Path(args.out).resolve();ledger=Path(args.ledger).resolve()
    if not assets.is_relative_to(ROOT/'.tmp'):raise RuntimeError('weights must stay under ignored .tmp assets')
    if not (out.is_relative_to(HERE) or out.is_relative_to(ROOT/'.scratch/2026-11-13-gpu-resume/prediction')):raise RuntimeError('evidence output outside assigned directories')
    if (out/'results.json').exists():raise FileExistsError('choose fresh evidence output')
    cfg=json.loads((HERE/'config.json').read_text(encoding='utf8'))
    code={str((HERE/n).relative_to(ROOT)).replace('\\','/'):sha(HERE/n) for n in REQUIRED}
    for rel in ['pathlm/model.py','pathlm/config.py','tools/run_provenance.py']:code[rel]=sha(ROOT/rel)
    history=json.loads(ledger.read_text(encoding='utf8')) if ledger.exists() else {'gpu_active_seconds':0,'stages':[]}
    if not math.isfinite(history['gpu_active_seconds']) or history['gpu_active_seconds']<0:raise RuntimeError('invalid resource ledger')
    if args.seed==1 and not any(x['stage']=='evaluate' and x['seed']==0 and x['complete'] for x in history['stages']):raise RuntimeError('complete first seed evaluation before second seed')
    if args.stage!='smoke' and not any(x['stage']=='smoke' and x['complete'] for x in history['stages']):raise RuntimeError('successful CUDA smoke required')
    remaining=1200-history['gpu_active_seconds']
    if remaining<=0:raise RuntimeError('GPU budget exhausted')
    from stage_lifecycle import StageLifecycle
    payload={'stage':args.stage,'seed':args.seed,'resolved_config':cfg,'used_code_sha256':code,
             'binding':binding,'execution_approval_sha256':sha(Path(args.approval)),'complete':False}
    with StageLifecycle(history,ledger,out,payload) as stage:
        deadline=stage.deadline
        # Tensor imports happen only after review/lock/binding guards.
        import torch
        import torch.nn.functional as F
        import backend as B
        from tools.run_provenance import write_results
        stage.results_writer=lambda data:write_results(out/'results.json',data,source=__file__,out_dir=assets)
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        stage.add_cleanup('cuda_synchronize',torch.cuda.synchronize)
        stage.add_resource('torch',lambda:torch.__version__)
        stage.add_resource('device',torch.cuda.get_device_name)
        stage.add_resource('gpu_peak_allocated_bytes',torch.cuda.max_memory_allocated)
        torch.manual_seed(0);torch.cuda.reset_peak_memory_stats();assets.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
        raw=ROOT/cfg['data']['raw']
        # 原始数据核对及字节频率只读，不创建旧npz或大特征缓存。
        metadata=assets/'raw-metadata.json'
        if not metadata.exists():
            h=hashlib.sha256();counts=collections.Counter();seen=0
            with raw.open('rb') as f:
                while chunk:=f.read(1<<20):
                    h.update(chunk);take=max(0,min(len(chunk),90000000-seen));counts.update(chunk[:take]);seen+=len(chunk)
            if seen!=100000000:raise RuntimeError('raw corpus length mismatch')
            save_json(metadata,{'raw_sha256':h.hexdigest(),'bytes':seen,'mtime_ns':raw.stat().st_mtime_ns,'train_byte_counts':[counts[i] for i in range(256)],'counted_split':[0,90000000]})
        md=json.loads(metadata.read_text(encoding='utf8'))
        restored=json.loads((ROOT/'.scratch/2026-11-13-deep-audit/data-restoration/result.json').read_text(encoding='utf8'))
        # 记录官方恢复原文；实际SHA单独记录，不猜恢复记录键的形状。
        if raw.stat().st_size!=md['bytes'] or raw.stat().st_mtime_ns!=md['mtime_ns']:raise RuntimeError('raw identity changed')
        model=B.make_teacher(cfg,'cuda');teacher_file=assets/'teacher.pt'
        sampler=B.ByteSource(raw,cfg['data']['train'],cfg['data']['sample_seed'])
        stage.add_cleanup('close_sampler',sampler.close)
        val=B.ByteSource(raw,cfg['data']['validation'],0)
        stage.add_cleanup('close_validation',val.close)
        payload.update({'stage':args.stage,'seed':args.seed,'resolved_config':cfg,'raw_metadata':md,'restoration_record':restored,
                 'actual_model_config':asdict(model.mcfg),'actual_path_config':asdict(model.pcap),
                 'teacher_total_parameters':sum(p.numel() for p in model.parameters()),
                 'optimizer_settings':{'name':'AdamW','betas':[0.9,0.999],'eps':1e-8,'weight_decay':0.01,'grad_clip_norm':1.0},
                 'used_code_sha256':code,'git_head':subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip(),
                 'git_dirty':bool(subprocess.run(['git','status','--porcelain'],cwd=ROOT,capture_output=True,text=True,check=True).stdout),
                 'binding':binding,'execution_approval_sha256':sha(Path(args.approval)),'complete':False})
        def budget(reserve=0):
            if time.monotonic()>=deadline-reserve:raise TimeoutError('bounded GPU budget reached')
        def step(loss,optimizer):
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for g in optimizer.param_groups for p in g['params']):raise FloatingPointError('nonfinite gradient')
            torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']],1.0);optimizer.step()
        if args.stage in ['smoke','teacher']:
            if args.stage=='teacher' and teacher_file.exists():raise FileExistsError('do not overwrite teacher checkpoint')
            opt=torch.optim.AdamW(model.parameters(),lr=cfg['teacher_candidate']['lr'],weight_decay=cfg['teacher_candidate']['weight_decay'],betas=(0.9,0.999),eps=1e-8)
            maximum=20 if args.stage=='smoke' else cfg['teacher_candidate']['steps_max'];steps=0;tokens=0
            with (out/'samples-and-train.jsonl').open('w',encoding='utf8') as log:
                for n in range(maximum):
                    if args.stage=='teacher' and time.monotonic()>=deadline-360:break
                    budget()
                    x,offsets=sampler.batch(cfg['data']['batch_size'],cfg['data']['sequence_length'],'cuda')
                    loss,stats=B.teacher_loss(model,x);step(loss,opt);steps+=1;tokens+=x.numel()
                    log.write(json.dumps({'step':n,'offsets':offsets,**stats})+'\n')
            if not steps:raise TimeoutError('no training step fits remaining budget')
            payload.update(steps=steps,input_tokens=tokens,steps_truncated=steps<maximum,teacher_sha256=B.state_sha(model))
            if args.stage=='teacher':torch.save({'state_dict':model.cpu().state_dict(),'config':cfg,'steps':steps,'input_tokens':tokens,'code_hashes':code},teacher_file)
            else:
                B.freeze_teacher(model);before=B.state_sha(model);heads=B.make_heads(model,0)
                loss,stats=B.head_loss(model,heads,x,1.0);loss.backward()
                if any(p.grad is not None for p in model.parameters()):raise RuntimeError('frozen teacher received gradients')
                if not any(p.grad is not None and p.grad.abs().sum()>0 for p in heads.parameters()):raise RuntimeError('head gradient inactive')
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in heads.parameters()):raise RuntimeError('head gradient nonfinite')
                if B.state_sha(model)!=before:raise RuntimeError('smoke changed frozen teacher')
                payload['frozen_head_gradient_gate']=stats
        else:
            saved=torch.load(teacher_file,map_location='cpu',weights_only=True)
            if saved['config']!=cfg:raise RuntimeError('teacher resolved config mismatch')
            model.load_state_dict(saved['state_dict']);B.freeze_teacher(model);before=B.state_sha(model)
            heads=B.make_heads(model,args.seed);head_file=assets/f'heads-s{args.seed}.pt'
            payload['head_total_parameters']=sum(p.numel() for p in heads.parameters())
            if args.stage=='head':
                if head_file.exists():raise FileExistsError('do not overwrite head checkpoint')
                opt=torch.optim.AdamW(heads.parameters(),lr=cfg['heads_candidate']['lr'],weight_decay=0.01,betas=(0.9,0.999),eps=1e-8)
                sampler.rng=random.Random(cfg['data']['sample_seed']+50)
                stats_total={'valid_source_positions':0,'ce_supervised_tokens':0,'mse_scalar_elements':0};steps=0
                with (out/'samples-and-train.jsonl').open('w',encoding='utf8') as log:
                    for n in range(cfg['heads_candidate']['steps_max_per_seed']):
                        if time.monotonic()>=deadline-180:break
                        budget();x,offsets=sampler.batch(cfg['data']['batch_size'],cfg['data']['sequence_length'],'cuda')
                        loss,stats=B.head_loss(model,heads,x,cfg['heads_candidate']['lambda_mse']);step(loss,opt);steps+=1
                        for key in stats_total:stats_total[key]+=stats[key]
                        log.write(json.dumps({'step':n,'offsets':offsets,**stats})+'\n')
                if not steps:raise TimeoutError('no head training step fits remaining budget')
                torch.save({'state_dict':heads.cpu().state_dict(),'teacher_sha256':before,'config':cfg,'seed':args.seed,'steps':steps,'code_hashes':code},head_file)
                payload.update(steps=steps,steps_truncated=steps<cfg['heads_candidate']['steps_max_per_seed'],supervision=stats_total,heads_sha256=B.state_sha(heads))
            else:
                hs=torch.load(head_file,map_location='cpu',weights_only=True)
                if hs['teacher_sha256']!=before or hs['config']!=cfg:raise RuntimeError('head/teacher mismatch')
                heads.load_state_dict(hs['state_dict']);heads.eval();head_before=B.state_sha(heads)
                forced=[];streams=[];payload.update(forced=forced,streams=streams)
                g=cfg['generation'];freq=[(c+1)/(90000000+256) for c in md['train_byte_counts']]
                freq_nll=0.;native_nll=0.;true_n=0
                for pi in range(g['n_prompts']):
                    budget();offset=90000000+pi*g['prompt_stride'];x=val.at(offset,cfg['data']['sequence_length'],'cuda')
                    row=B.forced_row(model,heads,x);row['offset']=offset;forced.append(row)
                    native_nll+=row['native_true_ce_sum'];true_n+=row['native_true_tokens']
                    freq_nll+=sum(-math.log(freq[t]) for t in x[0,1:].tolist())
                    truth=val.at(offset,g['prompt_length']+g['new_tokens'],'cpu')[0].tolist();prompt=truth[:g['prompt_length']]
                    armrows={};streams.append({'prompt_index':pi,'offset':offset,'arms':armrows})
                    for arm in g['arms']:
                        budget();pool=B.TensorPool(model,heads,check=budget)
                        toks,trace=B.generate(prompt,g['new_tokens'],pool,arm,allow_misaligned_diagnostic=(arm=='broken_pair'))
                        budget();diagnostic=B.score_generated_with_native(model,prompt,toks,check=budget)
                        armrows[arm]={'tokens':toks,'trace':trace,'trunk_calls':pool.calls,'context_lengths':pool.context_lengths,
                                      'full_pool_always_computed':True,'true_continuation_hits':sum(a==b for a,b in zip(toks,truth[g['prompt_length']:])),
                                      **B.degeneration(toks),**diagnostic}
                deltas={key:[sum(r['deltas_fixed_minus_broken'][key] for r in row['target_pair_rows'])/row['source_positions'] for row in forced] for key in ['mean_target_ce_nats','target_hit_rate']}
                payload.update(forced=forced,streams=streams,paired={key:bootstrap_mean(vals,cfg['evaluation']['bootstrap_resamples'],cfg['evaluation']['bootstrap_seed']) for key,vals in deltas.items()},
                               delta_directions={'paired':'arm_minus_comparator'},weak_teacher=native_nll>=freq_nll,
                               native_true_ce=native_nll/true_n,training_frequency_true_ce=freq_nll/true_n,true_scored_tokens=true_n,
                               teacher_sha256=before,head_sha256=head_before)
                if B.state_sha(heads)!=head_before:raise RuntimeError('evaluation changed heads')
            if B.state_sha(model)!=before:raise RuntimeError('frozen teacher changed')
            payload['teacher_frozen_unchanged']=True
        payload['complete']=True
    return 0


if __name__=='__main__':raise SystemExit(main())
