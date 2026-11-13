"""纯标准库选择/测量；模型callback只接已有前缀。"""
import hashlib,math,random,struct


def distribution(logits):
    if not logits or not all(math.isfinite(x) for x in logits):raise ValueError('finite logits required')
    peak=max(logits);weights=[math.exp(x-peak) for x in logits];total=sum(weights)
    return [x/total for x in weights]


def inverse_cdf(probs,u):
    if not 0<=u<1 or not probs or any(not math.isfinite(x) or x<0 for x in probs):raise ValueError('invalid categorical input')
    total=sum(probs)
    if total<=0:raise ValueError('positive mass required')
    target=u*total;running=0.
    for i,p in enumerate(probs):
        running+=p
        if target<running:return i
    return max(i for i,p in enumerate(probs) if p>0) # 浮点尾差不落零质量槽


def generate(prompt,n_new,logits_fn,mode,seed=None,window=128):
    if not prompt or n_new<0 or mode not in ['greedy','ancestral_t1']:raise ValueError('invalid generation request')
    if mode=='ancestral_t1' and seed is None:raise ValueError('explicit sampling seed required')
    rng=random.Random(seed) if mode=='ancestral_t1' else None
    history=list(prompt);tokens=[];trace=[]
    for step in range(n_new):
        logits=logits_fn(tuple(history[-window:]));probs=distribution(logits)
        top=max(range(len(logits)),key=lambda i:logits[i]);u=rng.random() if rng else None
        token=top if mode=='greedy' else inverse_cdf(probs,u)
        probability=probs[token]
        if probability<=0:raise ValueError('selected zero probability token')
        trace.append({'step':step,'global_source_row':len(history)-1,'context_length':min(len(history),window),
                      'selected_token':token,'selected_probability':probability,'selected_log_probability':math.log(probability),
                      'top1_token':top,'top1_probability':probs[top],
                      'entropy_nats':-sum(p*math.log(p) for p in probs if p>0),'top5_mass':sum(sorted(probs,reverse=True)[:5]),
                      'uniform':u,'distribution_sha256':hashlib.sha256(struct.pack('<'+'d'*len(probs),*probs)).hexdigest()})
        history.append(token);tokens.append(token)
    return {'tokens':tokens,'trace':trace,'mode':mode,'seed':seed,'self_nll_nats':-sum(x['selected_log_probability'] for x in trace),**metrics(tokens)}


def metrics(tokens):
    longest=run=0;last=None
    for t in tokens:run=run+1 if t==last else 1;longest=max(longest,run);last=t
    g4=[tuple(tokens[i:i+4]) for i in range(max(0,len(tokens)-3))]
    g2=[tuple(tokens[i:i+2]) for i in range(max(0,len(tokens)-1))]
    return {'repeat4_rate':1-len(set(g4))/len(g4) if g4 else 0.,'max_identical_run':longest,
            'distinct2_rate':len(set(g2))/len(g2) if g2 else 0.}


def require_parent_stream(actual,expected,prompt_index):
    if actual!=expected:
        first=next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b),min(len(actual),len(expected)))
        raise ValueError(f'parent greedy mismatch prompt={prompt_index} first_position={first}')


def summarize(greedy,sampled,bootstrap_seed,resamples):
    differences=[]
    for i,reference in enumerate(greedy):
        arms=[row for row in sampled if row['prompt_index']==i]
        if len(arms)!=4:raise ValueError('complete four-seed sampling per prompt required')
        differences.append(sum(row['repeat4_rate'] for row in arms)/4-reference['repeat4_rate'])
    rng=random.Random(bootstrap_seed);n=len(differences)
    draws=sorted(sum(rng.choices(differences,k=n))/n for _ in range(resamples))
    return {'delta':sum(differences)/n,'ci95':[draws[int(.025*(resamples-1))],draws[int(.975*(resamples-1))]],
            'prompt_differences':differences,'unit':'prompt','clusters':n,'resamples':resamples,'direction':'ancestral_minus_greedy'}
