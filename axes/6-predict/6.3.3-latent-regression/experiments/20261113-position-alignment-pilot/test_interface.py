"""精确位置/尾轮/负向干预；不产生模型能力读数。"""
import unittest
from dataclasses import replace
from interface import Prediction, emission_names, generate, position_oracle, target_rows
from scoring import score_target_pair, target_ce


class PositionTests(unittest.TestCase):
    def test_ce_and_teacher_target_same_future_row(self):
        for t in range(4, 24):
            for j in range(4):
                for i in range(max(0, t-j-2)):
                    row = target_rows(i, j, t)
                    self.assertEqual(row['ce_position'], i+j+2)
                    self.assertEqual(row['teacher_row'], i+j+2)
                    self.assertEqual(row['teacher_visible_through'], i+j+2)
                    self.assertEqual(row['deployment_visible_through'], i)

    def test_mse_uses_same_z_source_row_as_ce(self):
        for i in range(5):
            for j in range(2):
                row = target_rows(i,j,10)
                self.assertEqual(row['z_row'],i)
                self.assertNotEqual(row['z_row'],i+j+1)  # 旧评测错误

    def test_future_boundary_rejected(self):
        for i,j,t in [(0,0,2),(4,1,7),(-1,0,9),(0,-1,9)]:
            with self.assertRaises(ValueError):target_rows(i,j,t)

    def test_corrected_pair_outputs_every_position(self):
        out,trace=generate([0,1,2],9,position_oracle,'fixed_pair')
        self.assertEqual(out,list(range(3,12)))
        self.assertTrue(all(t['aligned'] for t in trace))

    def test_corrected_triplet_and_ar_have_same_oracle_stream(self):
        for n in range(14):
            ar,_=generate([0,1],n,position_oracle,'native_ar')
            triplet,_=generate([0,1],n,position_oracle,'fixed_triplet')
            self.assertEqual(ar,triplet)

    def test_broken_interface_is_detected_not_silently_accepted(self):
        with self.assertRaises(ValueError):generate([0,1],2,position_oracle,'broken_pair')
        out,trace=generate([0,1],5,position_oracle,'broken_pair',allow_misaligned_diagnostic=True)
        self.assertEqual(out,[3,4,5,6,7])
        self.assertTrue(all(not t['aligned'] for t in trace))

    def test_same_pool_and_round_count_for_primary_pair(self):
        seen=[]
        def spy(p):
            seen.append(p)
            return position_oracle(p)
        generate([0,1],7,spy,'fixed_pair'); lengths1=[len(p) for p in seen];seen.clear()
        generate([0,1],7,spy,'broken_pair',allow_misaligned_diagnostic=True)
        self.assertEqual(lengths1,[len(p) for p in seen])
        self.assertEqual(lengths1,[2,4,6,8])
        # 只第一轮前缀值相同；自由生成后前缀分叉不是新增teacher信息。

    def test_relabelled_pool_target_is_rejected(self):
        def wrong(p):
            pool=position_oracle(p)
            pool['head0']=replace(pool['head0'],target_position=len(p))
            return pool
        with self.assertRaises(ValueError):generate([0,1],2,wrong,'fixed_pair')

    def test_backend_wrong_source_row_is_rejected(self):
        def wrong(p):
            pool=position_oracle(p)
            pool['native']=replace(pool['native'],source_row=0)
            return pool
        with self.assertRaises(ValueError):generate([0,1],2,wrong,'native_ar')

    def test_tail_and_empty_requests(self):
        for arm in ['fixed_pair','fixed_triplet','native_ar']:
            for n in range(13):
                out,tr=generate([10],n,position_oracle,arm)
                self.assertEqual(len(out),n)
                self.assertEqual([r['append_position'] for r in tr],list(range(1,n+1)))
        with self.assertRaises(ValueError):generate([],1,position_oracle,'fixed_pair')
        with self.assertRaises(ValueError):generate([1],-1,position_oracle,'fixed_pair')

    def test_fixed_pair_explicitly_drops_far_head(self):
        self.assertEqual(emission_names('fixed_pair'),('native','head0'))
        self.assertNotIn('head1',emission_names('fixed_pair'))

    def test_true_targets_not_generated_argmax_are_scored(self):
        pool={'native':[0,9,0],'head0':[0,0,9],'head1':[9,0,0]}
        scores=score_target_pair(pool,[1,2])
        self.assertEqual(scores['fixed_pair']['target_hit_rate'],1)
        self.assertEqual(scores['broken_pair']['target_hit_rate'],0)
        self.assertLess(scores['deltas_fixed_minus_broken']['mean_target_ce_nats'],0)

    def test_low_entropy_wrong_prediction_is_not_quality_success(self):
        self.assertGreater(target_ce([100,0],1),99)
        self.assertLess(target_ce([100,0],0),0.001)

    def test_metric_ties_and_nonfinite_values(self):
        pool={name:[0,0] for name in ['native','head0','head1']}
        self.assertEqual(score_target_pair(pool,[0,1])['fixed_pair']['target_hit_rate'],0.5)
        with self.assertRaises(ValueError):target_ce([float('nan'),0],0)


if __name__=='__main__':unittest.main()
