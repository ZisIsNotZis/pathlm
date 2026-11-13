import math,unittest
import native_decoding as N


class DecodingTests(unittest.TestCase):
    def test_stable_softmax_and_translation_invariance(self):
        a=N.distribution([1000,1001,999]);b=N.distribution([0,1,-1])
        self.assertAlmostEqual(sum(a),1);self.assertEqual(a,b)
    def test_inverse_cdf_boundaries(self):
        self.assertEqual(N.inverse_cdf([.25,.75],0),0);self.assertEqual(N.inverse_cdf([.25,.75],.25),1)
        self.assertEqual(N.inverse_cdf([0,1,0],.999999999999),1)
    def test_invalid_probabilities_rejected(self):
        for p,u in [([0,0],.5),([-1,2],.5),([1],1),([1],-1)]:
            with self.assertRaises(ValueError):N.inverse_cdf(p,u)
    def test_greedy_first_index_tie(self):
        r=N.generate([0],3,lambda p:[1,1,0],'greedy')
        self.assertEqual(r['tokens'],[0,0,0]);self.assertTrue(all(x['uniform'] is None for x in r['trace']))
    def test_sampling_replays_same_seed(self):
        a=N.generate([0],64,lambda p:[0,0],'ancestral_t1',seed=9)
        self.assertEqual(a,N.generate([0],64,lambda p:[0,0],'ancestral_t1',seed=9))
        self.assertNotEqual(a['tokens'],N.generate([0],64,lambda p:[0,0],'ancestral_t1',seed=10)['tokens'])
    def test_sampling_uses_conditional_selected_history(self):
        seen=[]
        def f(p):seen.append(p);return [0,1] if p[-1]==0 else [1,0]
        r=N.generate([0],5,f,'ancestral_t1',seed=2)
        self.assertEqual(list(seen[-1]),[0]+r['tokens'][:-1])
    def test_common_initial_distribution_and_rolling_window(self):
        seen=[]
        def f(p):seen.append(p);return [0,1]
        a=N.generate(list(range(128)),4,f,'greedy')
        b=N.generate(list(range(128)),4,f,'ancestral_t1',seed=4)
        self.assertEqual(a['trace'][0]['distribution_sha256'],b['trace'][0]['distribution_sha256'])
        self.assertTrue(all(len(p)==128 for p in seen));self.assertEqual(a['trace'][-1]['global_source_row'],130)
    def test_parent_mismatch_is_hard_failure(self):
        N.require_parent_stream([1,2],[1,2],0)
        with self.assertRaisesRegex(ValueError,'first_position=1'):N.require_parent_stream([1,3],[1,2],0)
    def test_metrics_and_true_length(self):
        r=N.metrics([1]*10);self.assertEqual(r['max_identical_run'],10);self.assertAlmostEqual(r['repeat4_rate'],6/7)
        self.assertEqual(N.generate([0],0,lambda p:[1],'greedy')['tokens'],[])
    def test_invalid_logits_and_unseeded_sampling(self):
        with self.assertRaises(ValueError):N.distribution([float('nan')])
        with self.assertRaises(ValueError):N.generate([0],1,lambda p:[0,1],'ancestral_t1')
    def test_selected_probability_and_entropy_correct(self):
        r=N.generate([0],1,lambda p:[0,0],'ancestral_t1',seed=5)
        self.assertEqual(r['trace'][0]['selected_probability'],.5);self.assertAlmostEqual(r['self_nll_nats'],math.log(2))
        self.assertAlmostEqual(r['trace'][0]['entropy_nats'],math.log(2))
    def test_bootstrap_clusters_prompts_after_seed_mean(self):
        greedy=[{'repeat4_rate':.8},{'repeat4_rate':.6}]
        sampled=[{'prompt_index':i,'repeat4_rate':.2} for i in range(2) for _ in range(4)]
        r=N.summarize(greedy,sampled,2,2000);self.assertEqual(r['clusters'],2);self.assertAlmostEqual(r['delta'],-.5)
        with self.assertRaises(ValueError):N.summarize(greedy,sampled[:-1],2,2000)


if __name__=='__main__':unittest.main()
