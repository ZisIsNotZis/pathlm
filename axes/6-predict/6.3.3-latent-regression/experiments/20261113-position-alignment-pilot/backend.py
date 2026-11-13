"""新pilot张量后端；只复用固定因果PathLM/TransformHead，不调用旧run。"""
import hashlib,json,math,random,sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from pathlm.config import ModelConfig,PathConfig,PathSample
from pathlm.model import PathLM,TransformHead,cap_norm
from interface import Prediction,generate,target_rows
from scoring import score_target_pair


def make_teacher(cfg,device):
    m=cfg['model'];torch.manual_seed(cfg['teacher_candidate']['seed'])
    model=PathLM(ModelConfig(d_model=m['d_model'],n_layers=m['n_layers'],n_heads=m['n_heads'],
                            seq_len=cfg['data']['sequence_length'],mlp_mult=m['mlp_mult'],dropout=0),
                 PathConfig(n_mtp=1),m['vocab_size'])
    return model.to(device)


def hidden(model,tokens):
    """无腐蚀/随机路径的现有模型接线；不执行额外conf损失或未来条件。"""
    if tokens.ndim!=2 or tokens.shape[1]>model.mcfg.seq_len:raise ValueError('invalid context length')
    h=cap_norm(model.embed(tokens)+model.pos_embed.weight[:tokens.shape[1]],model.mcfg.norm_cap)
    path=PathSample(layer_order=list(range(model.mcfg.n_layers)),layer_repeats=[1]*model.mcfg.n_layers)
    return model._run_layers(h,path)[0]


def teacher_loss(model,tokens):
    h=hidden(model,tokens);E=model.embed.weight
    self_ce=F.cross_entropy((h@E.T).reshape(-1,model.vocab_size),tokens.reshape(-1))
    next_ce=F.cross_entropy((model.transforms[0](h[:,:-1])@E.T).reshape(-1,model.vocab_size),tokens[:,1:].reshape(-1))
    return self_ce+next_ce,{'self_ce':float(self_ce.detach()),'next_ce':float(next_ce.detach()),
                            'self_tokens':tokens.numel(),'next_tokens':tokens[:,1:].numel()}


def freeze_teacher(model):
    model.eval()
    for p in model.parameters():p.requires_grad_(False);p.grad=None


def make_heads(model,seed):
    torch.manual_seed(seed)
    return nn.ModuleList([TransformHead(model.mcfg.d_model) for _ in range(2)]).to(model.embed.weight.device)


def head_loss(model,heads,tokens,lam):
    if any(p.requires_grad for p in model.parameters()):raise ValueError('teacher must be frozen')
    n=tokens.shape[1]-3
    if n<1:raise ValueError('need at least 4 tokens')
    # teacher计算可读取真值未来，只用作stop-gradient训练标签。
    with torch.no_grad():H=hidden(model,tokens)
    source=H[:,:n];E=model.embed.weight
    ce=[];mse=[]
    for j,head in enumerate(heads):
        q=target_rows(0,j,tokens.shape[1])['ce_position']
        z=head(source)
        ce.append(F.cross_entropy((z@E.T).reshape(-1,model.vocab_size),tokens[:,q:q+n].reshape(-1)))
        mse.append(F.mse_loss(z,H[:,q:q+n]))
    loss=sum(ce)/2+lam*sum(mse)/2
    return loss,{'ce':[float(x.detach()) for x in ce],'mse':[float(x.detach()) for x in mse],
                 'valid_source_positions':tokens.shape[0]*n,'ce_supervised_tokens':2*tokens.shape[0]*n,
                 'mse_scalar_elements':2*tokens.shape[0]*n*model.mcfg.d_model}


def state_sha(module):
    h=hashlib.sha256()
    for name,t in sorted(module.state_dict().items()):
        v=t.detach().cpu().contiguous();h.update(name.encode());h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode());h.update(bytes(v.view(torch.uint8).flatten().tolist()))
    return h.hexdigest()


class ByteSource:
    def __init__(self,path,split,seed):
        self.file=open(path,'rb');self.lo,self.hi=split;self.rng=random.Random(seed)
    def batch(self,batch,length,device):
        offsets=[self.rng.randrange(self.lo,self.hi-length+1) for _ in range(batch)]
        rows=[]
        for o in offsets:
            self.file.seek(o);data=self.file.read(length)
            if len(data)!=length:raise ValueError('short raw input')
            rows.append(list(data))
        return torch.tensor(rows,dtype=torch.long,device=device),offsets
    def at(self,offset,length,device):
        if offset<self.lo or offset+length>self.hi:raise ValueError('split boundary crossed')
        self.file.seek(offset);v=self.file.read(length)
        if len(v)!=length:raise ValueError('short raw input')
        return torch.tensor([list(v)],dtype=torch.long,device=device)
    def close(self):self.file.close()


@torch.no_grad()
def pool_logits(model,heads,h):
    E=model.embed.weight
    return {'native':model.transforms[0](h)@E.T,'head0':heads[0](h)@E.T,'head1':heads[1](h)@E.T}


class TensorPool:
    def __init__(self,model,heads,check=None):self.model=model;self.heads=heads;self.calls=0;self.context_lengths=[];self.check=check
    @torch.no_grad()
    def __call__(self,prefix):
        if self.check:self.check()
        # 全局接口位置独立于局部滑窗位置；局部表全部处于已训练0..T-1。
        ctx=prefix[-self.model.mcfg.seq_len:]
        x=torch.tensor([ctx],dtype=torch.long,device=self.model.embed.weight.device)
        logits=pool_logits(self.model,self.heads,hidden(self.model,x)[:,-1])
        i=len(prefix)-1;self.calls+=1;self.context_lengths.append(len(ctx))
        return {name:Prediction(int(lg[0].argmax()),i,i+offset,'T1_E_next' if name=='native' else 'bare_E_self')
                for name,lg,offset in [(n,logits[n],o) for n,o in [('native',1),('head0',2),('head1',3)]]}


@torch.no_grad()
def forced_row(model,heads,tokens):
    H=hidden(model,tokens);n=tokens.shape[1]-3
    logits=pool_logits(model,heads,H[:,:n]);truth=tokens[0]
    pairs=[]
    for i in range(n):pairs.append(score_target_pair({k:v[0,i].float().cpu().tolist() for k,v in logits.items()},[int(truth[i+1]),int(truth[i+2])]))
    _,head_diag=head_loss(model,heads,tokens,1.0)
    native=pool_logits(model,heads,H[:,:-1])['native']
    native_sum=F.cross_entropy(native.reshape(-1,model.vocab_size),tokens[:,1:].reshape(-1),reduction='sum')
    return {'source_positions':n,'target_pair_rows':pairs,'head_diagnostic':head_diag,
            'native_true_ce_sum':float(native_sum),'native_true_tokens':tokens.shape[1]-1}


def degeneration(tokens):
    longest=run=0;previous=None
    for t in tokens:
        run=run+1 if t==previous else 1;longest=max(longest,run);previous=t
    grams=[tuple(tokens[i:i+4]) for i in range(max(0,len(tokens)-3))]
    return {'max_identical_run':longest,'repeat_4gram_rate':1-len(set(grams))/len(grams) if grams else 0}


@torch.no_grad()
def score_generated_with_native(model,prompt,stream,check=None):
    # 相关scorer诊断，不作为开放质量真值；每步只看到此前已发token。
    history=list(prompt);nll=0.
    for target in stream:
        if check:check()
        ctx=history[-model.mcfg.seq_len:];x=torch.tensor([ctx],device=model.embed.weight.device)
        logits=model.transforms[0](hidden(model,x)[:,-1])@model.embed.weight.T
        nll+=float(F.cross_entropy(logits,torch.tensor([target],device=x.device)))
        history.append(target)
    return {'native_stream_nll_nats':nll,'scored_tokens':len(stream),'role':'correlated_scorer_diagnostic_only'}
