#!/usr/bin/env python3
"""仅在审查绑定后运行的旧MoEFFN CPU梯度探针；不导入旧训练脚本。"""
from __future__ import annotations
import argparse,ast,contextlib,copy,hashlib,json,platform,sys
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
CFG=json.loads((HERE/'config.json').read_text(encoding='utf-8'))

def digest(data):return hashlib.sha256(data).hexdigest()
def source_class():
    path=ROOT/CFG['source'];raw=path.read_bytes()
    if digest(raw)!=CFG['source_sha256']:raise RuntimeError('旧源码哈希不匹配，拒绝启动')
    text=raw.decode('utf-8');tree=ast.parse(text)
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==CFG['class_name']]
    if len(nodes)!=1:raise RuntimeError('类定义不是唯一命中')
    node=nodes[0];segment=ast.get_source_segment(text,node)
    # 原样AST编译；不重写forward/route，不执行文件级训练导入。
    module=ast.Module(body=[node],type_ignores=[])
    ns={'torch':torch,'nn':torch.nn,'__name__':'old_moe_class_probe'}
    exec(compile(module,str(path),'exec'),ns)
    return ns[CFG['class_name']],dict(file_sha256=digest(raw),class_source_sha256=digest(segment.encode()),class_ast_sha256=digest(ast.dump(node,include_attributes=False).encode()),line_start=node.lineno,line_end=node.end_lineno)

def thash(t):
    # 对原始CPU连续张量字节取hash；包含dtype和shape，bf16也可用。
    b=bytes(t.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist())
    return digest(str(t.dtype).encode()+str(tuple(t.shape)).encode()+b)
def ctx(dtype):return torch.autocast('cpu',dtype=torch.bfloat16) if dtype=='cpu_bfloat16_autocast' else contextlib.nullcontext()
def dt(dtype):return torch.float64 if dtype=='float64' else torch.float32

def inputs(seed):
    g=torch.Generator(device='cpu').manual_seed(seed+1000)
    sh=CFG['shape'];shape=(sh['batch'],sh['seq'],sh['d'])
    x=torch.randn(shape,generator=g,dtype=torch.float64)
    targets={n:torch.randn(shape,generator=g,dtype=torch.float64) for n in CFG['targets']}
    return x,targets

def base_state(cls,E,seed):
    torch.manual_seed(seed);sh=CFG['shape']
    m=cls(sh['d'],E,1,sh['expert_hidden'],dropout=0.,renorm=True).double()
    return copy.deepcopy(m.state_dict())

def model_for(cls,E,state,arm,dtype):
    sh=CFG['shape'];m=cls(sh['d'],E,1,sh['expert_hidden'],dropout=0.,renorm=arm in ('renorm','frozen')).to(dt(dtype))
    m.load_state_dict(state);m.eval()
    # 专家保留requires_grad以作任务梯度正对照，但从不放入优化器。
    if arm=='frozen':m.router.weight.requires_grad_(False)
    return m

def calibration(m,x,arm,dtype):
    if arm!='raw_scale_matched':return None
    with torch.no_grad(),ctx(dtype):
        flat=x.reshape(-1,x.shape[-1]);p=m.router(flat).softmax(-1).max(-1).values
        return (1/p).reshape(x.shape[0],x.shape[1],1).detach()

def evaluate(m,x,target,dtype,scale):
    with ctx(dtype):
        y=m(x)
        if scale is not None:y=y*scale
        # fp64保留精度，其它模式的目标/损失在fp32；CPU bf16仅前向autocast。
        y=y.to(target.dtype)
        loss=((y-target)**2).mean()
    return loss,y

def selected(m,x,dtype):
    with torch.no_grad(),ctx(dtype):return m.route(x.reshape(-1,x.shape[-1]))[1].detach().clone()
def grad_summary(m):
    def stats(ps):
        gs=[p.grad.detach().double().reshape(-1) for p in ps if p.grad is not None]
        if not gs:return dict(abs_sum=None,max_abs=None,l2=None,n=0)
        a=torch.cat(gs);return dict(abs_sum=float(a.abs().sum()),max_abs=float(a.abs().max()),l2=float(a.norm()),n=a.numel())
    return dict(router=stats(m.router.parameters()),experts=stats(m.experts.parameters()))

def direction_check(m,x,target,dtype,scale,seed):
    w=m.router.weight
    if not w.requires_grad:return {'skipped':'router冻结'}
    g=w.grad.detach().clone();g64=g.double();gn=float(g64.norm())
    gen=torch.Generator().manual_seed(seed+CFG['finite_difference']['direction_seed_offset'])
    random_d=torch.randn(w.shape,generator=gen,dtype=w.dtype);random_d/=random_d.norm()
    directions={'random':random_d}
    if gn>0:directions['negative_autograd']=(-g64/gn).to(w.dtype)
    initial=w.detach().clone();sel=selected(m,x,dtype);l0=float(evaluate(m,x,target,dtype,scale)[0]);rows=[]
    for name,d in directions.items():
        for eps in CFG['finite_difference']['epsilons']:
            losses=[];flips=[]
            for sign in [1,-1]:
                with torch.no_grad():w.copy_(initial+sign*eps*d)
                with torch.no_grad():losses.append(float(evaluate(m,x,target,dtype,scale)[0]))
                flips.append(int((selected(m,x,dtype)!=sel).sum()))
            with torch.no_grad():w.copy_(initial)
            fd=(losses[0]-losses[1])/(2*eps);ad=float((g64*d.double()).sum())
            rows.append(dict(direction=name,epsilon=eps,finite_difference=fd,autograd_projection=ad,relative_disagreement=abs(fd-ad)/max(abs(fd),abs(ad),CFG['finite_difference']['relative_error_floor']),loss_plus_minus=losses,loss_zero=l0,selection_flips_plus_minus=flips,scope='局部微分只在两侧都未翻转时解释'))
    return dict(rows=rows,scope='float64为主判；float32及CPU bf16的差分可能被量化淹没')

def update_probe(cls,E,state,arm,dtype,x,target,optimizer_name):
    m=model_for(cls,E,state,arm,dtype);scale=calibration(m,x,arm,dtype)
    params=list(m.router.parameters());settings=CFG['optimizers'][optimizer_name]
    opt=(torch.optim.SGD if optimizer_name=='sgd' else torch.optim.AdamW)(params,**settings)
    w0=m.router.weight.detach().clone();initial_experts=[p.detach().clone() for p in m.experts.parameters()]
    sel0=selected(m,x,dtype);records=[]
    for step in range(CFG['update_steps']):
        m.zero_grad(set_to_none=True);loss,_=evaluate(m,x,target,dtype,scale);loss.backward()
        before=m.router.weight.detach().clone();gs=grad_summary(m)
        opt.step();after=m.router.weight.detach().clone();delta=after-before
        # 第一步零梯度AdamW若grad张量存在时的纯衰减基线；冻结(None)整步不更新。
        decay_only=(-settings['lr']*settings['weight_decay']*before) if m.router.weight.grad is not None else torch.zeros_like(before)
        with torch.no_grad():lafter=float(evaluate(m,x,target,dtype,scale)[0])
        records.append(dict(step=step,loss_before=float(loss.detach()),loss_after=lafter,gradients=gs,router_delta_l2=float(delta.double().norm()),router_delta_max=float(delta.abs().max()),delta_minus_decay_only_l2=float((delta-decay_only).double().norm()),choice_flips_vs_initial=int((selected(m,x,dtype)!=sel0).sum())))
    assert all(torch.equal(a,b) for a,b in zip(initial_experts,m.experts.parameters()))
    return dict(optimizer=optimizer_name,settings=settings,steps=records,router_delta_from_initial_l2=float((m.router.weight.detach()-w0).double().norm()),experts_bitwise_unchanged=True)

def one_case(cls,E,seed,dtype,arm,target_name,state):
    x0,ts=inputs(seed);x=x0.to(dt(dtype));target=ts[target_name].to(dt(dtype))
    m=model_for(cls,E,state,arm,dtype);scale=calibration(m,x,arm,dtype)
    l,y=evaluate(m,x,target,dtype,scale);l.backward();gs=grad_summary(m)
    w=m.router.weight;gradient=w.grad.detach().clone() if w.grad is not None else None
    return dict(E=E,seed=seed,dtype=dtype,arm=arm,target=target_name,input_hash=thash(x),target_hash=thash(target),initial_state_hashes={n:thash(t) for n,t in m.state_dict().items()},scale_hash=thash(scale) if scale is not None else None,initial_output_hash=thash(y),initial_output_l2=float(y.detach().double().norm()),initial_loss=float(l.detach()),gradients=gs,router_gradient_hash=thash(gradient) if gradient is not None else None,router_gradient_values=gradient.double().reshape(-1).tolist() if gradient is not None else None,directional=direction_check(m,x,target,dtype,scale,seed),updates=[update_probe(cls,E,state,arm,dtype,x,target,o) for o in CFG['optimizers']])

def self_tests(cls):
    # 在绑定之后执行；不写独立测试文件，以免越过仅三文件写入范围。
    sh=CFG['shape'];state=base_state(cls,4,0);x0,ts=inputs(0);x=x0.double();target=ts['target_a'].double()
    a=model_for(cls,4,state,'renorm','float64');b=model_for(cls,4,state,'raw_scale_matched','float64')
    scale=calibration(b,x,'raw_scale_matched','float64');la,ya=evaluate(a,x,target,'float64',None);lb,yb=evaluate(b,x,target,'float64',scale)
    assert torch.allclose(ya,yb,atol=1e-12,rtol=1e-12),'输出尺度校准失败'
    la.backward();lb.backward();assert float(b.router.weight.grad.norm())>1e-7,'正梯度对照失活'
    e1=cls(sh['d'],1,1,sh['expert_hidden'],renorm=True).double();assert torch.equal(e1(x),e1.experts[0](x)),'旧类E1恒等失败'
    report=update_probe(cls,4,state,'frozen','float64',x,target,'adamw');assert report['router_delta_from_initial_l2']==0,'冻结路由器仍被更新'
    assert report['experts_bitwise_unchanged']
    return {'passed':True,'scope':'尺度对齐、正梯度、E1恒等、冻结更新、专家固定；不是质量或历史CUDA复现'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:raise SystemExit('仅准备阶段；审查绑定后以 --run 执行')
    if (HERE/'results.json').exists():raise SystemExit('已有读数，拒绝覆盖或重新执行')
    sys.path.insert(0,str(ROOT));from tools.prereg_bind import require
    binding=json.loads((HERE/'prereg_binding.json').read_text(encoding='utf-8'))
    if binding.get('bound_at') in (None,'unbound') or require(HERE)!=0:raise SystemExit('必须有有效新绑定')
    if not all(n in binding.get('contract_files',{}) for n in ['README.md','config.json','run.py']):raise SystemExit('三份契约文件必须全部绑定')
    global torch
    import torch
    torch.set_num_threads(CFG['threads'])
    cls,source=source_class();tests=self_tests(cls);cases=[];unsupported=[]
    for E in CFG['experts']:
        for seed in CFG['seeds']:
            state=base_state(cls,E,seed)
            for dtype in CFG['dtypes']:
                if dtype=='cpu_bfloat16_autocast':
                    # 完整实际旧类能力检查；只登记首次失败的精确CPU dtype错误。
                    cap=CFG['cpu_bf16_capability']
                    probe=model_for(cls,E,state,cap['probe_arm'],dtype)
                    px,pt=inputs(seed);px=px.to(dt(dtype));pt=pt[cap['probe_target']].to(dt(dtype))
                    try:
                        probe_loss,_=evaluate(probe,px,pt,dtype,None)
                        probe_loss.backward()
                    except RuntimeError as exc:
                        if str(exc)!=cap['exact_unsupported_runtime_error']:raise
                        unsupported.append(dict(E=E,seed=seed,dtype=dtype,error=str(exc),probe_arm=cap['probe_arm'],probe_target=cap['probe_target'],stage='full_old_class_forward_backward',skipped_arms=list(CFG['arms']),skipped_targets=list(CFG['targets']),source_file_sha256=source['file_sha256']))
                        continue
                for arm in CFG['arms']:
                    for target in CFG['targets']:cases.append(one_case(cls,E,seed,dtype,arm,target,state))
    grouped={}
    for case in cases:
        key=(case['E'],case['seed'],case['dtype'],case['arm'])
        grouped.setdefault(key,{})[case['target']]=case
    sensitivity=[]
    for key,group in grouped.items():
        a=group['target_a']['router_gradient_values'];b=group['target_b']['router_gradient_values']
        row=dict(E=key[0],seed=key[1],dtype=key[2],arm=key[3])
        if a is None or b is None:row['cosine']=None
        else:
            a=torch.tensor(a,dtype=torch.float64);b=torch.tensor(b,dtype=torch.float64)
            den=float(a.norm()*b.norm());row.update(cosine=float(a.dot(b))/den if den>0 else None,gradient_difference_l2=float((a-b).norm()),grad_l2_target_a=float(a.norm()),grad_l2_target_b=float(b.norm()))
        sensitivity.append(row)
    out=dict(target_sensitivity=sensitivity,experiment=CFG['experiment'],created_at=datetime.now(timezone.utc).isoformat(),source=source,environment=dict(torch=torch.__version__,python=sys.version,platform=platform.platform(),device='cpu',threads=CFG['threads'],cuda_used=False),code_hashes={p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in [HERE/'run.py',HERE/'config.json',HERE/'README.md',ROOT/CFG['source']]},code_hash_run_py=digest(Path(__file__).read_bytes()),self_tests=tests,cases=cases,unsupported=unsupported,scope='合成目标的局部直接任务梯度/更新诊断，非语言模型质量；CPU bf16不等同旧CUDA')
    dest=HERE/'results.json'
    if dest.exists():raise SystemExit('拒绝覆盖已有读数；由Manager决定新运行归属')
    # 工级writer会补写/覆盖code_hashes，输入来源与三文件契约哈希独立保留。
    out['input_source_hashes']={CFG['source']:digest((ROOT/CFG['source']).read_bytes()),'class_source_sha256':source['class_source_sha256'],'class_ast_sha256':source['class_ast_sha256']}
    out['contract_hashes']={p.name:digest(p.read_bytes()) for p in [HERE/'README.md',HERE/'config.json',HERE/'run.py']}
    json.dumps(out,ensure_ascii=False,allow_nan=False)  # writer之前拒绝NaN/Inf。
    from tools.run_provenance import write_results
    write_results(dest,out,source=__file__)
    print(f'已写{dest}，共{len(cases)}个条件；不得将非零残差自动读成有效学习。')
if __name__=='__main__':main()
