"""复制到系统临时目录后变异，永不写原实现。"""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    here=Path(__file__).resolve().parent;src=(here/'interface.py').read_text(encoding='utf8')
    mutations={
        'future_target_shift':('q = i + j + 2','q = i + j + 1'),
        'mse_source_shift':('"z_row": i,','"z_row": i + j + 1,'),
        'missing_native_bridge':('"fixed_pair": ("native", "head0")','"fixed_pair": ("head0", "head1")')}
    records=[]
    for name,(old,new) in mutations.items():
        assert src.count(old)==1,(name,'anchor not unique')
        with tempfile.TemporaryDirectory(prefix='pathlm-position-') as td:
            t=Path(td);(t/'interface.py').write_text(src.replace(old,new),encoding='utf8')
            (t/'test_interface.py').write_bytes((here/'test_interface.py').read_bytes())
            (t/'scoring.py').write_bytes((here/'scoring.py').read_bytes())
            r=subprocess.run([sys.executable,'-X','utf8','-m','unittest','test_interface'],cwd=t,capture_output=True,text=True,encoding='utf8')
            records.append({'mutation':name,'exit':r.returncode,'caught':r.returncode!=0,'output':r.stdout+r.stderr})
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);f=out/'mutation-checks.json'
    if f.exists():raise FileExistsError(f)
    f.write_text(json.dumps({'kind':'static_mutation_not_model_results','mutations':records,'original_never_written':True,'model_run':False},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    assert all(r['caught'] for r in records)
    print('三种真实位置错误变异均抓红；原实现未写入。')
if __name__=='__main__':main()
