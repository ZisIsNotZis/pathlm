"""标准库审计：只读旧实验，仅写本目录。不运行torch/训练。"""
from pathlib import Path
import hashlib,json,math,statistics
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
OLD=HERE.parent/'2611-moe-topk-vs-dense-same-active-macs-13m'
r=json.loads((OLD/'results.json').read_text(encoding='utf-8'))
c=json.loads((OLD/'config.json').read_text(encoding='utf-8'))
pf=json.loads((OLD/'preflight.json').read_text(encoding='utf-8'))
def paired(a,b):
 d=[x-y for x,y in zip(a,b)]
 return dict(n=len(d),delta=statistics.mean(d),se_eval_batches=statistics.stdev(d)/math.sqrt(len(d)),positive_batches=sum(x>0 for x in d))
quality={n:paired(r['per_batch_bpc'][p['comparator']],r['per_batch_bpc'][p['arm']]) for n,p in c['pairs'].items()}
for seed in [0,1]:
 quality[f'dense-width-s{seed}']=paired(r['per_batch_bpc'][f'dense-B0-s{seed}'],r['per_batch_bpc'][f'dense-eqparam-E4-s{seed}'])
exposure={}
for n,a in r['arm_table'].items():
 if not a['routing']:continue
 layers=[]
 for i,l in enumerate(a['routing']['per_layer']):
  u=l['usage'];N=sum(u);E=len(u);assert N==20*16*512
  p=[x/N for x in u];h=-sum(x*math.log(x) for x in p if x)
  layers.append(dict(layer=i,total=N,min_count=min(u),max_count=max(u),entropy_norm=h/math.log(E),inverse_simpson=1/sum(x*x for x in p),entropy_effective=math.exp(h),collapse=h/math.log(E)<.5 or max(p)>.5,below_1pct_uniform=sum(x<.01/E for x in p),below_10pct_uniform=sum(x<.1/E for x in p)))
 exposure[n]=dict(E=E,layers=layers,collapse_layers=[l['layer'] for l in layers if l['collapse']],worst_effective_layer=min(layers,key=lambda x:x['inverse_simpson']))
def loss(z,renorm):
 v=[math.exp(x-max(z)) for x in z];p=[x/sum(v) for x in v];i=max(range(len(p)),key=lambda i:p[i]);w=p[i]/p[i] if renorm else p[i]
 return (w*[2.,-1.,.5,3.][i]-.7)**2
z=[1.2,-.4,.1,.3];checks=[]
for eps in [.01,.0001,.000001]:
 item=dict(epsilon=eps)
 for norm in [True,False]:
  g=[]
  for i in range(4):
   a=z.copy();b=z.copy();a[i]+=eps;b[i]-=eps;g.append((loss(a,norm)-loss(b,norm))/(2*eps))
  item['renorm' if norm else 'not_renorm']=g
 assert max(map(abs,item['renorm']))==0
 assert max(map(abs,item['not_renorm']))>.01
 checks.append(item)
files=[OLD/n for n in ['config.json','results.json','run.py','preflight.json','analysis.md','train_arms.out','train_arms.sh','prereg_binding.json']]+[ROOT/'train_depth_ar.py']
binding=json.loads((OLD/'prereg_binding.json').read_text(encoding='utf-8'))
for name in ['run.py','config.json','train_arms.sh']:
 digest=hashlib.sha256((OLD/name).read_bytes()).hexdigest()
 key=(OLD/name).relative_to(ROOT).as_posix()
 assert digest==r['code_hashes'][key]==binding['contract_files'][name]
assert all(a.get('top_k')==1 for a in c['arms'] if a['kind']=='moe')
assert c['gating']['renorm'] and c['gating']['aux_weight']==0
out=dict(source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},inventory=dict(runs_exists=(OLD/'runs').exists(),train_logs=[str(p.relative_to(OLD)) for p in OLD.rglob('train_log.jsonl')],result_keys=list(r)),paired_quality=quality,terminal_eval_exposure=exposure,router_structure=dict(top_k=1,renorm=True,aux_weight=0,preflight_router_grad_abs_sum=pf['liveness']['router_grad_abs_sum'],scalar_local_finite_differences=checks,scope='标准库标量局部模型；不是PyTorch反传或旧权重复现'))
(HERE/'audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for n,e in exposure.items():
 w=e['worst_effective_layer'];print(n,'坍缩层',e['collapse_layers'],'最差有效专家',round(w['inverse_simpson'],4),'所在层',w['layer'],'最小终评计数',min(l['min_count'] for l in e['layers']))
print('稠密加宽收益',*[quality[f'dense-width-s{s}']['delta'] for s in [0,1]])
print('标量有限差分：归一top1全部0，未归一对照非0；未运行torch。')
