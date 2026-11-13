"""仅在root执行信号后运行10项CPU张量测试；无需pytest。"""
import argparse,hashlib,io,json,os,sys,unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
EXP=ROOT/'axes/6-predict/6.3.3-latent-regression/experiments/20261113-position-alignment-pilot'


def main():
    p=argparse.ArgumentParser();p.add_argument('--approval',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'tensor-tests.json').exists():raise FileExistsError('do not overwrite tensor test evidence')
    approval=json.loads(Path(a.approval).read_text(encoding='utf8'))
    for flag in ['protocol_accepted','backend_accepted','environment_accepted']:
        if approval.get(flag) is not True:raise RuntimeError('root execution signal missing: '+flag)
    manifest=json.loads((HERE/'backend-manifest.json').read_text(encoding='utf8'))
    for name,h in approval['code_sha256'].items():
        if hashlib.sha256((EXP/name).read_bytes()).hexdigest()!=h:raise RuntimeError('approval hash mismatch: '+name)
    for name in ['backend.py','test_backend.py','interface.py','scoring.py']:
        if approval['code_sha256'].get(name)!=manifest['files_sha256'][name]:raise RuntimeError('tensor code not approved: '+name)
    # 在张量库导入前屏蔽GPU，避免CPU定点测试触发新GPU任务。
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    sys.path.insert(0,str(EXP))
    suite=unittest.defaultTestLoader.discover(str(EXP),pattern='test_backend.py')
    capture=io.StringIO();result=unittest.TextTestRunner(stream=capture,verbosity=2).run(suite)
    text=capture.getvalue();(out/'tests.txt').write_text(text,encoding='utf8');print(text,flush=True)
    record={'kind':'cpu_tensor_tests_not_model_quality_results','tests_run':result.testsRun,'passed':result.wasSuccessful() and result.testsRun==10,
            'torch_version':torch.__version__,'intraop_threads':torch.get_num_threads(),'interop_threads':torch.get_num_interop_threads(),
            'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'gpu_work':False,
            'approved_code_sha256':approval['code_sha256'],'execution_approval_sha256':hashlib.sha256(Path(a.approval).read_bytes()).hexdigest()}
    (out/'tensor-tests.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return 0 if record['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
