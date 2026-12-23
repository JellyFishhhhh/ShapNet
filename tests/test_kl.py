import copy
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from shapnet.__main__ import run
from shapnet.io import load_checkpoint, save_checkpoint
from shapnet.metrics import ranking_metrics
from shapnet.models import ImportanceStudent
from shapnet.objectives import objective
from shapnet.streaming import backward_bag


class KLTests(unittest.TestCase):
    def test_kl_matches_distribution_and_gradient(self):
        for n in (1, 513, 122295):
            x = torch.randn(n, dtype=torch.float64, requires_grad=True)
            a = torch.randn(n, dtype=torch.float64).softmax(0)
            loss = objective(x, a, 'kl')
            torch.testing.assert_close(loss, (a * (a.log()-x.softmax(0).log())).sum())
            torch.testing.assert_close(torch.autograd.grad(loss, x)[0], x.softmax(0)-a)
        self.assertAlmostEqual(float(objective(torch.zeros(2), torch.tensor([0.,1.]), 'kl')),
                               math.log(2), places=6)

    def test_replay_equals_full_bag(self):
        model = ImportanceStudent(8, 'context_mlp', 16)
        replay = copy.deepcopy(model)
        x, a = torch.randn(113, 8), torch.randn(113).softmax(0)
        logits = model(x, x.mean(0))
        expected = (a * (a.log() - logits.log_softmax(0))).sum()
        expected.backward()
        loss, _ = backward_bag(replay, x, a, 11, 'cpu', 'kl')
        self.assertAlmostEqual(loss, float(expected), places=5)
        for p, q in zip(model.parameters(), replay.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=2e-5)

    def test_invalid_targets_and_combinations(self):
        for a in ([0.,0.], [-1.,2.], [0.,float('nan')], [.6,.6]):
            with self.assertRaises(ValueError):
                objective(torch.zeros(2), torch.tensor(a), 'kl')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.json'
            for extra in (dict(normalization='log'), dict(importance_method='gradient'), dict(temperature=2)):
                config = dict(importance_method='attention', normalization='none', student_loss='kl')
                path.write_text(json.dumps({**config, **extra}))
                with self.assertRaisesRegex(ValueError, 'KL requires'):
                    run(path, ['teacher'])

    def test_coverage_and_probability_mae(self):
        a = torch.tensor([.1,.2,.3,.4])
        result = ranking_metrics(torch.tensor([1.,4.,0.,2.]), a, .25, 2, a, True)
        self.assertAlmostEqual(result['attention_coverage'], .6)
        self.assertEqual(result['topk_overlap'], .5)
        self.assertAlmostEqual(ranking_metrics(a.log(), a, kl=True)['mae'], 0., places=6)

    def test_complete_fold_and_student_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'config.json'
            manifest = root/'manifest.csv'
            with manifest.open('w') as stream:
                writer = csv.writer(stream)
                writer.writerow(['slide_id','patient_id','label','feature_path'])
                for i in range(24):
                    pt = root/f'{i}.pt'
                    torch.save(torch.randn(38+i,8), pt)
                    writer.writerow([f's{i}', f'p{i}', i%2, pt])
            c = json.loads((Path(__file__).resolve().parents[1]/'configs/lung_cancer_rrtmil_attention_kl.json').read_text())
            c.update(device='cpu', manifest=str(manifest), output_dir=str(root/'run'), block_size=13,
                     mil_epochs=1, student_epochs=2, val_ratio=.25)
            c['mil']['input_dim'] = c['student']['input_dim'] = 8
            c['mil']['params']['region_num'] = 2
            c['student']['hidden_dim'] = 16
            path.write_text(json.dumps(c))
            out = root/'run/fold_0'
            def interrupt(file, value):
                save_checkpoint(file, value)
                if file.name == 'student_last.pt':
                    raise RuntimeError('simulated stop')
            with patch('shapnet.__main__.sample_pairs', side_effect=AssertionError('KL sampled pairs')):
                with patch('shapnet.__main__.save_checkpoint', side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, 'simulated stop'):
                        run(path, ['teacher','targets','student'])
                run(path, ['student','evaluate'], resume=True)
                path.write_text(json.dumps(dict(c, output_dir=str(root/'reference'))))
                run(path, ['teacher','targets','student','evaluate'])
            ref = root/'reference/fold_0'
            for file in ('student_history.json','metrics.json','teacher.csv','student.csv'):
                self.assertEqual((out/file).read_bytes(), (ref/file).read_bytes())
            actual = load_checkpoint(out/'student_last.pt')['model']
            for k, v in load_checkpoint(ref/'student_last.pt')['model'].items():
                torch.testing.assert_close(actual[k], v, atol=0, rtol=0)
            rows = list(csv.DictReader((out/'student.csv').read_text().splitlines()))
            self.assertEqual(len(rows), 2)
            self.assertGreater(float(rows[0]['val_attention_coverage']), 0.)
            self.assertTrue(math.isfinite(float(rows[-1]['val_loss'])))
            self.assertIn('val_loss', (out/'teacher.csv').read_text())
            self.assertIn('测试集分类结果', (out/'dashboard.html').read_text())
            self.assertEqual(json.loads((out/'progress.json').read_text())['state'], 'completed')
