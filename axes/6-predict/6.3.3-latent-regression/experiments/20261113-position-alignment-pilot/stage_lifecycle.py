"""标准库阶段结算；不依赖健康CUDA上下文，且不拥有外层GPU锁。"""
import copy,json,math,time,traceback
from pathlib import Path


def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.pending')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    temp.replace(path)


class StageLifecycle:
    def __init__(self,history,ledger,out,payload,*,clock=time.monotonic,limit=1200):
        self.history=history;self.ledger=Path(ledger);self.out=Path(out);self.payload=payload
        self.clock=clock;self.limit=limit;self.cleanups=[];self.queries=[];self.results_writer=None
        self.base=history['gpu_active_seconds']
        if not math.isfinite(self.base) or self.base<0:raise ValueError('invalid GPU resource ledger')
        self.remaining=limit-self.base
        if self.remaining<=0:raise TimeoutError('GPU budget exhausted')

    def __enter__(self):
        self.start=self.clock();self.deadline=self.start+self.remaining
        # 先保守预留全部剩余预算：进程硬退出或最终落账失败也不会让重试获得免费时间。
        self.reserved=copy.deepcopy(self.history)
        self.reserved['gpu_active_seconds']=self.limit
        self.reserved['stages'].append({'stage':self.payload['stage'],'seed':self.payload['seed'],
                                       'state':'reserved','seconds_reserved':self.remaining,'complete':False,'out':str(self.out)})
        atomic_json(self.ledger,self.reserved)
        self.out.mkdir(parents=True,exist_ok=True)
        return self

    def add_cleanup(self,name,callback):self.cleanups.append((name,callback))
    def add_resource(self,name,callback):self.queries.append((name,callback))

    def __exit__(self,exc_type,exc,tb):
        errors=[];first_cleanup=None
        def attempt(name,callback):
            nonlocal first_cleanup
            try:return callback()
            except BaseException as failure:
                errors.append({'operation':name,'error_type':type(failure).__name__,'error':str(failure),
                               'traceback':traceback.format_exc()})
                if first_cleanup is None:first_cleanup=failure
                return None
        # 各关闭、同步及属性查询彼此隔离，原始异常始终优先。
        for name,callback in reversed(self.cleanups):attempt(name,callback)
        resources={'dtype':'float32','cpu_threads':1,'data_workers':0}
        for name,callback in self.queries:resources[name]=attempt(name,callback)
        used=max(0.,self.clock()-self.start)
        settled=copy.deepcopy(self.history);settled['gpu_active_seconds']=self.base+used
        if settled['gpu_active_seconds']>self.limit:
            overrun=TimeoutError('measured GPU budget exceeded; further stages forbidden')
            errors.append({'operation':'budget_overrun','error_type':'TimeoutError','error':str(overrun)})
            if first_cleanup is None:first_cleanup=overrun
        primary=exc if exc is not None else first_cleanup
        if primary is not None:
            self.payload.update(complete=False,error_type=type(primary).__name__,error=str(primary))
        if exc is not None:self.payload['primary_traceback']=''.join(traceback.format_exception(exc_type,exc,tb))
        self.payload['cleanup_errors']=errors
        resources.update(gpu_active_seconds=used,gpu_budget_seconds_remaining=max(0.,self.limit-settled['gpu_active_seconds']),
                         gpu_budget_exceeded=settled['gpu_active_seconds']>self.limit)
        # CPU持久化也分开尝试；落账失败时预留记录仍耗尽预算，禁止免费重试。
        attempt('persist_resources',lambda:atomic_json(self.out/'resources.json',resources))
        if errors:self.payload['complete']=False
        if self.results_writer is not None:attempt('persist_results',lambda:self.results_writer(self.payload))
        if errors:self.payload['complete']=False
        settled['stages'].append({'stage':self.payload['stage'],'seed':self.payload['seed'],'seconds':used,
                                 'complete':self.payload['complete'],'state':'settled','out':str(self.out)})
        attempt('persist_ledger',lambda:atomic_json(self.ledger,settled))
        if errors or exc is not None:
            self.payload['complete']=False
            settled['stages'][-1]['complete']=False
            if 'error_type' not in self.payload and first_cleanup is not None:
                self.payload.update(error_type=type(first_cleanup).__name__,error=str(first_cleanup))
            # 最小CPU失败凭证不借助torch或provenance导入；它不是模型科学读数。
            attempt('persist_failure',lambda:atomic_json(self.out/'failure.json',
                    {'kind':'stage_failure_not_model_result','payload':self.payload,'resources':resources,
                     'cleanup_errors':errors,'original_error_preserved':exc is not None}))
        self.history.clear()
        self.history.update(self.reserved if any(e['operation']=='persist_ledger' for e in errors) else settled)
        if exc is None and first_cleanup is not None:raise first_cleanup
        return False
