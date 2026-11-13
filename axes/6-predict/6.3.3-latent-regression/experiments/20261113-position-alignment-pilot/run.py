"""静态位置样本入口，不导入torch，不接受训练参数。"""
import argparse, hashlib, json, unittest
from pathlib import Path
from interface import generate, position_oracle, target_rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args()
    here=Path(__file__).resolve().parent;out=Path(args.out).resolve()
    suite=unittest.defaultTestLoader.discover(str(here),pattern='test_interface.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():return 1
    out.mkdir(parents=True,exist_ok=True)
    traces={}
    for arm in ['broken_pair','fixed_pair','native_ar','fixed_triplet']:
        tokens,trace=generate([0,1,2],7,position_oracle,arm,allow_misaligned_diagnostic=(arm=='broken_pair'))
        traces[arm]={'symbolic_tokens':tokens,'trace':trace}
    payload={'kind':'integer_position_contract_not_model_results','test_count':result.testsRun,
             'teacher_rows':[target_rows(8,j,16) for j in range(2)],'symbolic_example':traces,
             'model_run':False,'torch_imported':False,
             'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [here/'interface.py',here/'scoring.py',here/'test_interface.py',here/'run.py',here/'mutation_check.py',here/'config.json',here/'README.md']}}
    path=out/'position-checks.json'
    if path.exists():raise FileExistsError('choose a new evidence directory; do not overwrite prior check')
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('整数位置样本通过；未训练或执行模型。')
    return 0


if __name__=='__main__':raise SystemExit(main())
