"""单次隐藏执行与只读状态恢复，不自动重试。"""
import argparse,ctypes,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[2]
E=R/'axes/6-predict/6.3.3-latent-regression/experiments/20261114-native-decoding-control'
O=P/'run-01';OUTPUT=E/'evidence/run-01';CPU=R/'.scratch/2026-11-12-runtime/venv310/Scripts/python.exe'
GPU=R/'.scratch/2026-11-13-gpu-resume/venv310-cu128/Scripts/python.exe';LOCK=R/'.scratch/2026-11-13-gpu-resume/environment/gpu_lock.py'
APPROVAL=P/'EXECUTION-APPROVAL.json'
COMMAND=[str(GPU),'-B','-X','utf8',str(LOCK),'--timeout','30',str(E/'run.py'),'--approval',str(APPROVAL),'--out',str(OUTPUT)]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def save(name,obj):
    path=O/name;temp=path.with_name(path.name+'.pending');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temp.replace(path)
def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf8'))
    except (OSError,ValueError):return None
def alive(pid):
    if not pid:return False
    from ctypes import wintypes
    k=ctypes.WinDLL('kernel32',use_last_error=True);k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE
    k.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=k.OpenProcess(0x1000,False,int(pid))
    if not handle:return ctypes.get_last_error()!=87
    try:
        code=wintypes.DWORD();return not k.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value==259
    finally:k.CloseHandle(handle)
def status():
    state=read(O/'supervisor-state.json') or {};request=read(O/'launch-request.json') or {}
    return {'state':state,'supervisor_alive':alive(state.get('supervisor_pid')),'gpu_child_alive':alive(state.get('child_pid')),'launch_request':request}
def supervise():
    state={'phase':'starting','supervisor_pid':os.getpid(),'command':COMMAND,'approval_sha256':sha(APPROVAL),
           'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    save('supervisor-state.json',state);child=subprocess.Popen(COMMAND,cwd=R,stdout=sys.stdout,stderr=sys.stderr)
    state.update(phase='running',child_pid=child.pid);save('supervisor-state.json',state);started=time.monotonic()
    while child.poll() is None:
        state.update(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),ledger=read(E/'evidence/gpu-ledger.json'))
        try:state['gpu_lock_holder_pid']=int(Path('D:/tmp/pathlm_gpu.lock/holder_pid').read_text().strip())
        except (OSError,ValueError):state['gpu_lock_holder_pid']=None
        save('supervisor-state.json',state)
        if time.monotonic()-started>345:
            subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True,timeout=30)
            state['watchdog_timeout']=True
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:pass
            break
        time.sleep(5)
    state.update(phase='complete' if child.returncode==0 and not state.get('watchdog_timeout') else 'failed',child_exit=child.returncode,
                 finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),ledger=read(E/'evidence/gpu-ledger.json'),
                 final_gpu_lock_exists=Path('D:/tmp/pathlm_gpu.lock').exists())
    save('supervisor-state.json',state);print(json.dumps({'phase':state['phase'],'exit':child.returncode,'final_gpu_lock_exists':state['final_gpu_lock_exists']}),flush=True)
    return child.returncode or (1 if state.get('watchdog_timeout') else 0)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');parser.add_argument('--supervise',action='store_true');a=parser.parse_args()
    O.mkdir(parents=True,exist_ok=True)
    if a.supervise:return supervise()
    if not a.launch:print(json.dumps(status(),ensure_ascii=False));return 0
    try:
        with (O/'launch.reservation').open('x') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat())
    except FileExistsError:print(json.dumps({'not_restarted':True,**status()},ensure_ascii=False));return 0
    argv=[str(CPU),'-B','-X','utf8',str(Path(__file__).resolve()),'--supervise']
    with (O/'stdout.txt').open('xb') as out,(O/'stderr.txt').open('xb') as err:
        child=subprocess.Popen(argv,cwd=R,stdout=out,stderr=err,creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW,close_fds=True)
    save('launch-request.json',{'child_pid':child.pid,'argv':argv,'gpu_command':COMMAND,'source_sha256':sha(Path(__file__)),
                              'approval_sha256':sha(APPROVAL),'hidden':True,'automatic_retry':False})
    print(json.dumps({'launched_once':True,'redirector_pid':child.pid,'state_path':str(O/'supervisor-state.json')},ensure_ascii=False));return 0
if __name__=='__main__':raise SystemExit(main())
