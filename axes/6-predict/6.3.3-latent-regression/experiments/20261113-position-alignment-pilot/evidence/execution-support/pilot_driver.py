"""交接驱动：默认只写计划；--execute须等待root真实开跑信号。"""
import argparse,hashlib,json,math,os,re,subprocess,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
EXP=ROOT/'axes/6-predict/6.3.3-latent-regression/experiments/20261113-position-alignment-pilot'
GPU=HERE.parent/'venv310-cu128/Scripts/python.exe'
LOCK=HERE.parent/'environment/gpu_lock.py'
SEQUENCE=[('smoke',0),('teacher',0),('head',0),('evaluate',0)]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def planned_commands(run_id,approval):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',run_id):raise ValueError('safe new run id required')
    run=HERE/'runs'/run_id;assets=ROOT/'.tmp/pathlm-assets'/run_id;ledger=run/'gpu-ledger.json'
    tensor=[str(GPU),'-B','-X','utf8',str(HERE/'tensor_test_entry.py'),'--approval',str(approval),'--out',str(run/'tensor-tests')]
    stages=[]
    for stage,seed in SEQUENCE:
        out=run/(stage+'-s'+str(seed))
        cmd=[str(GPU),'-B','-X','utf8',str(LOCK),'--timeout','30',str(EXP/'train_backend.py'),
             '--stage',stage,'--seed',str(seed),'--approval',str(approval),'--asset-root',str(assets),'--out',str(out),'--ledger',str(ledger)]
        stages.append({'stage':stage,'seed':seed,'out':str(out),'argv':cmd})
    return run,assets,ledger,tensor,stages


def launch(name,argv,run,env,timeout):
    out=run/(name+'.stdout.txt');err=run/(name+'.stderr.txt')
    if out.exists() or err.exists():raise FileExistsError('existing launch logs; inspect actual state before retry')
    with out.open('wb') as stdout,err.open('wb') as stderr:
        process=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
        try:rc=process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # 仅本驱动刚创建的进程树；不查找/终止任何其他项目进程，不手删GPU锁。
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,timeout=30)
            else:process.kill()
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:pass
            write(run/(name+'.launch.json'),{'argv':argv,'timed_out':True,'pid':process.pid,'lock_cleanup_attempted':False})
            raise TimeoutError('own stage watchdog expired; stop and inspect conservative ledger/lock')
    write(run/(name+'.launch.json'),{'argv':argv,'exit':rc,'timed_out':False,'pid':process.pid})
    if rc:raise RuntimeError(f'{name} exited {rc}; no automatic retry; inspect raw stderr')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--approval',required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    approval=Path(a.approval).resolve();run,assets,ledger,tensor,stages=planned_commands(a.run_id,approval)
    run.mkdir(parents=True,exist_ok=True)
    plan={'execute_requested':a.execute,'root':str(ROOT),'gpu_python':str(GPU),'asset_root':str(assets),'ledger':str(ledger),
          'tensor_command':tensor,'stages':stages,'head1_included':False,'driver_sha256':sha(Path(__file__)),
          'single_thread_env':{k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']},
          'gpu_budget_seconds':1200,'minimum_gap_after_gpu_stage_seconds':60}
    write(run/'driver-plan.json',plan)
    if not a.execute:
        print('仅写命令计划；未导入torch、未启动测试或模型。'+str(run/'driver-plan.json'));return 0
    if not GPU.is_file():raise FileNotFoundError(GPU)
    ap=json.loads(approval.read_text(encoding='utf8'))
    for flag in ['protocol_accepted','backend_accepted','environment_accepted']:
        if ap.get(flag) is not True:raise RuntimeError('missing reviewed execution signal: '+flag)
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    tensor_result=run/'tensor-tests/tensor-tests.json'
    if tensor_result.exists():
        recorded=json.loads(tensor_result.read_text(encoding='utf8'))
        if recorded.get('passed') is not True or recorded['approved_code_sha256']!=ap['code_sha256']:raise RuntimeError('old tensor gate failed or stale; do not reuse')
    else:launch('tensor-tests',tensor,run,env,180)
    tensor_record=json.loads(tensor_result.read_text(encoding='utf8'))
    if not tensor_record.get('passed') or tensor_record.get('tests_run')!=10:raise RuntimeError('10 CPU tensor tests required')
    driver_state=run/'driver-state.json';state=json.loads(driver_state.read_text(encoding='utf8')) if driver_state.exists() else {}
    if ledger.exists():
        prior=json.loads(ledger.read_text(encoding='utf8'))
        if prior['stages'] and not driver_state.exists():raise RuntimeError('ledger has prior stages but driver identity is absent; root must reconcile')
    for name,h in state.get('checkpoint_sha256',{}).items():
        if not (assets/name).is_file() or sha(assets/name)!=h:raise RuntimeError('checkpoint changed since completed stage: '+name)
    for spec in stages:
        stage=spec['stage'];out=Path(spec['out']);result=out/'results.json'
        current=json.loads(ledger.read_text(encoding='utf8')) if ledger.exists() else {'gpu_active_seconds':0,'stages':[]}
        matches=[r for r in current['stages'] if r['stage']==stage and r['seed']==0]
        if matches:
            if len(matches)!=1 or matches[0].get('complete') is not True or matches[0].get('state')!='settled':raise RuntimeError('prior failed/reserved/duplicate stage; no automatic continuation: '+stage)
            data=json.loads(result.read_text(encoding='utf8'))
            if data.get('complete') is not True or data.get('execution_approval_sha256')!=sha(approval):raise RuntimeError('stage output failed/stale: '+stage)
            if stage=='teacher' and not (assets/'teacher.pt').is_file():raise RuntimeError('teacher checkpoint missing')
            if stage=='head' and not (assets/'heads-s0.pt').is_file():raise RuntimeError('head checkpoint missing')
            continue
        if result.exists():raise RuntimeError('unreconciled result without ledger stage: '+stage)
        spent=current['gpu_active_seconds']
        if not math.isfinite(spent) or spent<0 or spent>=1200:raise RuntimeError('budget unavailable; do not reset ledger')
        if current['stages']:
            # 无持久驱动状态时保守等待完整60秒，不猜上次释放时间。
            gap=max(0.,60-(time.time()-state['last_release_epoch'])) if 'last_release_epoch' in state else 60.
            while gap>0:
                print(f'GPU礼让窗口剩余{gap:.1f}秒；未持卡。',flush=True);time.sleep(min(gap,10));gap-=min(gap,10)
        print('即将串行执行 '+stage+' seed0',flush=True)
        launch(stage+'-s0',spec['argv'],run,env,1200-spent+45)
        actual=json.loads(ledger.read_text(encoding='utf8'));data=json.loads(result.read_text(encoding='utf8'))
        if data.get('complete') is not True or not actual['stages'][-1].get('complete'):raise RuntimeError('stage incomplete; stop: '+stage)
        state['last_release_epoch']=time.time();state['last_complete_stage']=stage
        state['gpu_active_seconds']=actual['gpu_active_seconds'];state['checkpoint_sha256']={n:sha(assets/n) for n in ['teacher.pt','heads-s0.pt'] if (assets/n).exists()}
        write(driver_state,state)
    write(run/'first-seed-driver-complete.json',{'first_seed_all_stages_complete':True,'head1_started':False,'ledger_sha256':sha(ledger),'driver_sha256':sha(Path(__file__))})
    print('首seed完整四阶段结束；不启动head1，不自行下科学结论。',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
