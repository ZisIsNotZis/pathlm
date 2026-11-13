"""真实生命周期类的标准库故障注入；不导入torch。"""
import ast,json,tempfile,unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import stage_lifecycle as L


class LifecycleTests(unittest.TestCase):
    def setup_stage(self,folder,clock_values=(100.,105.),base=17):
        p=Path(folder);history={'gpu_active_seconds':base,'stages':[]};payload={'stage':'smoke','seed':0,'complete':False}
        clock=iter(clock_values)
        stage=L.StageLifecycle(history,p/'ledger.json',p/'evidence',payload,clock=lambda:next(clock))
        return stage,history,payload

    def read(self,path):return json.loads(Path(path).read_text(encoding='utf8'))

    def test_cuda_preparation_failure_is_accounted_and_saved_without_torch(self):
        with tempfile.TemporaryDirectory() as td:
            s,h,p=self.setup_stage(td);original=RuntimeError('CUDA initialization failed')
            with self.assertRaises(RuntimeError) as got:
                with s:raise original
            self.assertIs(got.exception,original);self.assertEqual(h['gpu_active_seconds'],22)
            f=self.read(Path(td)/'evidence/failure.json')
            self.assertEqual(f['payload']['error'],'CUDA initialization failed');self.assertFalse(f['payload']['complete'])
            self.assertEqual(self.read(Path(td)/'ledger.json')['gpu_active_seconds'],22)

    def test_synchronize_failure_does_not_skip_ledger_or_resources(self):
        with tempfile.TemporaryDirectory() as td:
            s,h,p=self.setup_stage(td)
            def sync():raise RuntimeError('asynchronous CUDA failure')
            with self.assertRaisesRegex(RuntimeError,'asynchronous'):
                with s:
                    s.add_cleanup('cuda_synchronize',sync);p['complete']=True
            self.assertEqual(h['gpu_active_seconds'],22);self.assertFalse(h['stages'][-1]['complete'])
            self.assertTrue((Path(td)/'evidence/resources.json').exists())
            self.assertEqual(self.read(Path(td)/'evidence/failure.json')['cleanup_errors'][0]['operation'],'cuda_synchronize')

    def test_original_exception_survives_close_sync_and_device_query_failures(self):
        with tempfile.TemporaryDirectory() as td:
            s,h,p=self.setup_stage(td);original=ValueError('original model preparation failure');seen=[]
            def broken(name):
                def action():seen.append(name);raise RuntimeError(name)
                return action
            with self.assertRaises(ValueError) as got:
                with s:
                    s.add_cleanup('sync',broken('sync'));s.add_cleanup('close',broken('close'))
                    s.add_resource('device',broken('device'));raise original
            self.assertIs(got.exception,original);self.assertEqual(seen,['close','sync','device'])
            f=self.read(Path(td)/'evidence/failure.json');self.assertEqual(f['payload']['error'],str(original));self.assertEqual(len(f['cleanup_errors']),3)

    def test_budget_reservation_blocks_retry_after_unsettled_process(self):
        with tempfile.TemporaryDirectory() as td:
            s,h,p=self.setup_stage(td);s.__enter__() # 模拟进程硬退出，无法运行finally。
            persisted=self.read(Path(td)/'ledger.json');self.assertEqual(persisted['gpu_active_seconds'],1200)
            with self.assertRaises(TimeoutError):L.StageLifecycle(persisted,Path(td)/'ledger.json',Path(td)/'next',p)

    def test_settlement_io_failure_leaves_conservative_reservation(self):
        with tempfile.TemporaryDirectory() as td:
            s,h,p=self.setup_stage(td);real=L.atomic_json
            def injected(path,obj):
                if Path(path).name=='ledger.json' and obj['stages'][-1]['state']=='settled':raise OSError('ledger disk error')
                real(path,obj)
            with patch.object(L,'atomic_json',injected):
                with self.assertRaisesRegex(OSError,'ledger disk error'):
                    with s:p['complete']=True
            self.assertEqual(self.read(Path(td)/'ledger.json')['gpu_active_seconds'],1200)
            self.assertEqual(h['gpu_active_seconds'],1200)
            self.assertTrue((Path(td)/'evidence/failure.json').exists())

    def test_failed_results_persistence_cannot_mark_stage_complete(self):
        with tempfile.TemporaryDirectory() as td:
            s,h,p=self.setup_stage(td)
            def writer(payload):raise OSError('result writer failed')
            with self.assertRaisesRegex(OSError,'result writer failed'):
                with s:s.results_writer=writer;p['complete']=True
            self.assertFalse(self.read(Path(td)/'ledger.json')['stages'][-1]['complete'])

    def test_outer_wrapper_still_releases_lock_when_cleanup_fails(self):
        with tempfile.TemporaryDirectory() as td:
            released=[];s,h,p=self.setup_stage(td)
            @contextmanager
            def wrapper():
                try:yield
                finally:released.append(True)
            def sync():raise RuntimeError('sync')
            with self.assertRaises(RuntimeError):
                with wrapper():
                    with s:s.add_cleanup('sync',sync)
            self.assertEqual(released,[True])

    def test_overshoot_is_never_clipped_into_free_remaining_budget(self):
        with tempfile.TemporaryDirectory() as td:
            s,h,p=self.setup_stage(td,(100.,107.),base=1197)
            with self.assertRaises(TimeoutError):
                with s:p['complete']=True
            self.assertEqual(h['gpu_active_seconds'],1204)
            self.assertEqual(self.read(Path(td)/'evidence/resources.json')['gpu_budget_seconds_remaining'],0)
            with self.assertRaises(TimeoutError):L.StageLifecycle(h,Path(td)/'ledger.json',Path(td)/'next',p)

    def test_success_settles_and_can_persist_results(self):
        with tempfile.TemporaryDirectory() as td:
            s,h,p=self.setup_stage(td)
            with s:
                s.results_writer=lambda payload:L.atomic_json(Path(td)/'evidence/results.json',payload)
                p['complete']=True
            self.assertTrue(self.read(Path(td)/'evidence/results.json')['complete']);self.assertEqual(h['gpu_active_seconds'],22)

    def test_tensor_imports_and_model_preparation_are_inside_lifecycle(self):
        tree=ast.parse(Path(__file__).with_name('train_backend.py').read_text(encoding='utf8'))
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        scope=next(n for n in main.body if isinstance(n,ast.With))
        tensor_imports=[n for n in ast.walk(main) if isinstance(n,ast.Import) and any(x.name=='torch' for x in n.names)]
        self.assertEqual(len(tensor_imports),1);self.assertIn(tensor_imports[0],list(ast.walk(scope)))
        creates=[n for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='make_teacher']
        self.assertEqual(len(creates),1);self.assertIn(creates[0],list(ast.walk(scope)))


if __name__=='__main__':unittest.main()
