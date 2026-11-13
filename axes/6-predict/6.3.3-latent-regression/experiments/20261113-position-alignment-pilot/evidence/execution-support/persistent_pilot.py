"""隐藏持久监督：只启动一次首seed驱动；状态恢复绝不重复启动。"""
import argparse,ctypes,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path

P=Path(__file__).resolve().parent;R=P.parents[2];O=P/'runs/pilot-20261113-01'
CPU=R/'.scratch/2026-11-12-runtime/venv310/Scripts/python.exe'
APPROVAL=P/'EXECUTION-APPROVAL.json'
COMMAND=[str(CPU),'-B','-X','utf8',str(P/'pilot_driver.py'),'--run-id','pilot-20261113-01','--approval',str(APPROVAL),'--execute']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def save(name,obj):
    p=O/name;t=p.with_name(p.name+'.pending');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8');t.replace(p)


def read(name):
    try:return json.loads((O/name).read_text(encoding='utf8'))
    except (OSError,ValueError):return None


def alive(pid):
    if not pid:return False
    if os.name!='nt':
        try:os.kill(pid,0);return True
        except ProcessLookupError:return False
    from ctypes import wintypes
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE
    k.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=k.OpenProcess(0x1000,False,int(pid))
    if not handle:return ctypes.get_last_error()!=87
    try:
        code=wintypes.DWORD();return not k.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value==259
    finally:k.CloseHandle(handle)


def status():
    state=read('supervisor-state.json') or {};launch=read('launch-request.json') or {}
    return {'state':state,'launch':launch,'supervisor_alive':alive(state.get('supervisor_pid')),
            'driver_redirector_alive':alive(state.get('driver_pid')),'launcher_child_alive':alive(launch.get('child_pid'))}


def supervise():
    state={'supervisor_pid':os.getpid(),'phase':'starting','driver_command':COMMAND,'approval_sha256':sha(APPROVAL),
           'driver_sha256':sha(P/'pilot_driver.py'),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    save('supervisor-state.json',state)
    child=subprocess.Popen(COMMAND,cwd=R,stdout=sys.stdout,stderr=sys.stderr)
    state['driver_pid']=child.pid;state['phase']='running';save('supervisor-state.json',state)
    previous=None
    while child.poll() is None:
        ledger=read('gpu-ledger.json');driver=read('driver-state.json')
        try:holder=int(Path('D:/tmp/pathlm_gpu.lock/holder_pid').read_text().strip())
        except (OSError,ValueError):holder=None
        state.update(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),ledger=ledger,driver_state=driver,gpu_lock_holder_pid=holder)
        save('supervisor-state.json',state)
        marker=(ledger['stages'][-1]['stage'],ledger['stages'][-1]['state']) if ledger and ledger['stages'] else ('before-ledger',None)
        if marker!=previous:print(json.dumps({'actual_state':marker,'driver_pid':child.pid,'gpu_holder':holder}),flush=True);previous=marker
        time.sleep(5)
    state.update(phase='complete' if child.returncode==0 else 'failed',driver_exit=child.returncode,
                 finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),ledger=read('gpu-ledger.json'),driver_state=read('driver-state.json'))
    save('supervisor-state.json',state);print(json.dumps({'driver_exit':child.returncode,'phase':state['phase']}),flush=True)
    return child.returncode


def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
    O.mkdir(parents=True,exist_ok=True)
    if a.supervise:return supervise()
    if not a.launch:print(json.dumps(status(),ensure_ascii=False));return 0
    reservation=O/'persistent-launch.reservation'
    try:
        with reservation.open('x',encoding='utf8') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat())
    except FileExistsError:
        print(json.dumps({'not_restarted':True,**status()},ensure_ascii=False));return 0
    flags=(subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW) if os.name=='nt' else 0
    with (O/'supervisor.stdout.txt').open('xb') as out,(O/'supervisor.stderr.txt').open('xb') as err:
        argv=[str(CPU),'-B','-X','utf8',str(Path(__file__).resolve()),'--supervise']
        child=subprocess.Popen(argv,cwd=R,stdout=out,stderr=err,creationflags=flags,close_fds=True)
    save('launch-request.json',{'child_pid':child.pid,'argv':argv,'driver_argv':COMMAND,'approval_sha256':sha(APPROVAL),
                                'source_sha256':sha(Path(__file__)),'hidden':True,'restart_policy':'never_automatically_restart'})
    print(json.dumps({'launched_once':True,'child_pid':child.pid,'state_file':str(O/'supervisor-state.json')},ensure_ascii=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
