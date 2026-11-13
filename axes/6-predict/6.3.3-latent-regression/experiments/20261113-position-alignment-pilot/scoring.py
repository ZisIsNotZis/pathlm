"""同真值前缀、同两槽真目标的指标；不用生成token给自己评分。"""
import math

def target_ce(logits, target):
    if not logits or not 0 <= target < len(logits) or not all(math.isfinite(x) for x in logits):
        raise ValueError('finite logits and in-vocabulary true target required')
    peak=max(logits)
    return math.log(sum(math.exp(x-peak) for x in logits))+peak-logits[target]

def score_target_pair(pool_logits, true_next_two):
    if len(true_next_two)!=2:raise ValueError('exactly two true target tokens required')
    rows={}
    for arm,names in [('broken_pair',('head0','head1')),('fixed_pair',('native','head0'))]:
        ces=[target_ce(pool_logits[name],target) for name,target in zip(names,true_next_two)]
        hits=[max(range(len(pool_logits[name])),key=lambda t:pool_logits[name][t])==target
              for name,target in zip(names,true_next_two)]
        rows[arm]={'mean_target_ce_nats':sum(ces)/2,'target_hit_rate':sum(hits)/2}
    rows['delta_direction']='arm_minus_comparator'
    rows['deltas_fixed_minus_broken']={key:rows['fixed_pair'][key]-rows['broken_pair'][key]
                                      for key in ['mean_target_ce_nats','target_hit_rate']}
    return rows
