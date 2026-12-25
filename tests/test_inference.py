import unittest
from unittest.mock import patch
import torch
from shapnet.inference import _resident, sample_bag, predict_bag
from shapnet.models import ImportanceStudent, build_mil


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.x = torch.randn(101, 8)
        self.c = dict(block_size=5, min_patches=1, sample_ratio=.3)
        self.student = ImportanceStudent(8, 'context_mlp', 16).eval()

    @torch.no_grad()
    def test_device_operator_matches_streaming(self):
        for kind in ('context_mlp', 'patch_mlp'):
            model = ImportanceStudent(8, kind, 16).eval()
            for n in (1, 7, 101):
                x = self.x[:n]
                ref = sample_bag(model, x, self.c, 'cpu', optimized=False)
                for chunk in (11, 1000):
                    result = _resident(model, x, 'cpu', .3, 1, 5, chunk)
                    self.assertTrue(torch.equal(result.indices, ref.indices))
                    self.assertTrue(torch.equal(result.features, ref.features))

    @torch.no_grad()
    def test_stable_boundary_and_order(self):
        for p in self.student.parameters():
            p.zero_()
        result = _resident(self.student, self.x, 'cpu', .3, 1, 5, 13)
        self.assertEqual(result.path, 'boundary_recheck')
        self.assertEqual(result.indices.tolist(), list(range(30)))
        self.assertTrue(torch.equal(result.features, self.x[:30]))

    def test_transformer_keeps_original_blocks(self):
        model = ImportanceStudent(8, 'transformer', 16, 4, 1).eval()
        with patch('shapnet.inference._resident', side_effect=AssertionError()):
            sampled = sample_bag(model, self.x, self.c, 'cuda' if torch.cuda.is_available() else 'cpu')
            self.assertEqual(sampled.path, 'streaming')

    def test_fallback_only_for_oom(self):
        ref = sample_bag(self.student, self.x, self.c, 'cpu')
        with patch('shapnet.inference._resident', side_effect=torch.cuda.OutOfMemoryError()), \
             patch('torch.cuda.empty_cache'), \
             patch('shapnet.inference.score_bag', return_value=torch.arange(101.)):
            with self.assertWarns(UserWarning):
                result = sample_bag(self.student, self.x, self.c, 'cuda')
            self.assertEqual(result.path, 'oom_streaming')
            self.assertEqual(len(result.indices), len(ref.indices))
        with patch('shapnet.inference._resident', side_effect=RuntimeError('other')):
            with self.assertRaisesRegex(RuntimeError, 'other'):
                sample_bag(self.student, self.x, self.c, 'cuda')

    def test_eval_and_inputs(self):
        teacher = build_mil(dict(name='attmil', input_dim=8)).eval()
        p, idx, path = predict_bag(teacher, self.x, self.c, 'cpu')
        self.assertEqual((idx,path), (None,'full'))
        self.assertTrue(0 <= p <= 1)
        with self.assertRaises(ValueError):
            sample_bag(self.student, self.x[:0], self.c, 'cpu')
        with self.assertRaises(ValueError):
            sample_bag(self.student.train(), self.x, self.c, 'cpu')


class TimingTests(unittest.TestCase):
    def test_rotation_and_ratios(self):
        from shapnet.benchmark import summarize, MODES
        trials = []
        for slide in range(2):
            for run in range(3):
                for pos in range(3):
                    mode = MODES[(run+pos+slide)%3]
                    ms = dict(full=8, streaming=10, optimized=4)[mode]
                    trials.append(dict(ordinal=slide+1, patches=12, mode=mode, position=pos+1,
                                       model_ms=ms, end_ms=ms+10 if pos==0 else '',
                                       read_ms=10 if pos==0 else '', pass_id=run+1, peak_mib=45))
        result, rows = summarize(trials, 2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(result['comparisons']['full_over_optimized']['model_ms'], 2.)
        self.assertEqual(result['comparisons']['streaming_over_optimized']['end_ms'], 20/14)
        with self.assertRaises(RuntimeError):
            summarize(trials[:-1], 2)
