"""新张量后端定点测试：CPU即可；环境未就绪时不要启动。"""
import copy,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import torch.nn as nn
import backend as B


def tiny():
    return {'model':{'d_model':8,'n_layers':1,'n_heads':2,'mlp_mult':2,'vocab_size':256},
            'data':{'sequence_length':8},'teacher_candidate':{'seed':9}}


class BackendTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_hidden_matches_existing_fixed_path(self):
        m=B.make_teacher(tiny(),'cpu');x=torch.tensor([[0,1,2,255]])
        h,_=m._input_latents(x)
        h,_=m._run_layers(h,B.PathSample(layer_order=[0],layer_repeats=[1]))
        self.assertTrue(torch.equal(h,B.hidden(m,x)))

    def test_future_token_change_cannot_change_prefix_hidden(self):
        m=B.make_teacher(tiny(),'cpu').eval();x=torch.tensor([[1,2,3,4,5,6]])
        y=x.clone();y[:,4:]=200
        self.assertTrue(torch.equal(B.hidden(m,x)[:,:4],B.hidden(m,y)[:,:4]))

    def test_teacher_gradient_and_real_denominators(self):
        m=B.make_teacher(tiny(),'cpu');x=torch.tensor([[0,1,2,3,4,5]])
        loss,stats=B.teacher_loss(m,x);loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertEqual(stats['self_tokens'],6);self.assertEqual(stats['next_tokens'],5)
        self.assertGreater(float(m.transforms[0].mlp[0].weight.grad.abs().sum()),0)

    def test_freeze_and_head_gradient_isolation(self):
        m=B.make_teacher(tiny(),'cpu');B.freeze_teacher(m);before=B.state_sha(m);heads=B.make_heads(m,0)
        x=torch.tensor([[1,2,3,4,5,6,7,8]]);loss,stats=B.head_loss(m,heads,x,1.)
        loss.backward();self.assertEqual(stats['valid_source_positions'],5);self.assertEqual(stats['ce_supervised_tokens'],10)
        self.assertEqual(stats['mse_scalar_elements'],80)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in heads.parameters()))
        self.assertEqual(before,B.state_sha(m))

    def test_actual_tensor_mse_uses_same_source_row(self):
        class Fake(nn.Module):
            def __init__(self):
                super().__init__();self.embed=nn.Embedding(2,2);self.embed.weight.requires_grad_(False)
                self.vocab_size=2;self.mcfg=SimpleNamespace(d_model=2)
        class Shift(nn.Module):
            def __init__(self,n):super().__init__();self.n=n
            def forward(self,h):return h+self.n
        H=torch.arange(6,dtype=torch.float32)[None,:,None].expand(1,6,2).clone()
        with patch.object(B,'hidden',return_value=H):
            _,stats=B.head_loss(Fake(),[Shift(2),Shift(3)],torch.tensor([[0,1,0,1,0,1]]),1.)
        self.assertEqual(stats['mse'],[0.,0.])

    def test_unfrozen_teacher_rejected(self):
        m=B.make_teacher(tiny(),'cpu');heads=B.make_heads(m,0)
        with self.assertRaises(ValueError):B.head_loss(m,heads,torch.ones((1,6),dtype=torch.long),1.)

    def test_saved_model_has_same_predictions(self):
        m=B.make_teacher(tiny(),'cpu');x=torch.tensor([[3,4,5,6]])
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'teacher.pt';torch.save(m.state_dict(),p)
            m2=B.make_teacher(tiny(),'cpu');m2.load_state_dict(torch.load(p,weights_only=True))
            self.assertEqual(B.state_sha(m),B.state_sha(m2));self.assertTrue(torch.equal(B.hidden(m,x),B.hidden(m2,x)))

    def test_rolling_context_keeps_global_interface_positions(self):
        m=B.make_teacher(tiny(),'cpu');B.freeze_teacher(m);h=B.make_heads(m,0);pool=B.TensorPool(m,h)
        pred=pool(tuple(range(14)))
        self.assertEqual(pool.context_lengths,[8]);self.assertEqual(pred['head0'].source_row,13);self.assertEqual(pred['head0'].target_position,15)
        expected=B.pool_logits(m,h,B.hidden(m,torch.tensor([list(range(6,14))]))[:,-1])
        self.assertEqual(pred['native'].token,int(expected['native'][0].argmax()))

    def test_heldout_pair_rows_and_native_denominator(self):
        m=B.make_teacher(tiny(),'cpu');B.freeze_teacher(m);heads=B.make_heads(m,0)
        row=B.forced_row(m,heads,torch.tensor([[0,1,2,3,4,5,6,7]]))
        self.assertEqual(row['source_positions'],5);self.assertEqual(len(row['target_pair_rows']),5)
        self.assertEqual(row['native_true_tokens'],7)

    def test_byte_sampler_never_crosses_split(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'bytes';p.write_bytes(bytes(range(256)))
            src=B.ByteSource(p,[100,160],9)
            try:
                x,offsets=src.batch(20,8,'cpu')
                self.assertTrue(all(100<=o and o+8<=160 for o in offsets))
                self.assertEqual(x[0].tolist(),list(range(offsets[0],offsets[0]+8)))
                with self.assertRaises(ValueError):src.at(99,8,'cpu')
            finally:src.close()


if __name__=='__main__':unittest.main()
