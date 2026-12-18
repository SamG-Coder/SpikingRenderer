"""Exercise the train-only history, gradient projection and matched controls on CPU."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from history_report import changes, population
from history_space import conflict, learn_xyz, Neighborhood, partition, refine
from history_train import History, objective, TOP_WEIGHT
from spike_update import Factors


class HistoryTests(unittest.TestCase):
    def test_weighting_and_resume(self):
        data = {'ids':torch.ones((1, 4, 1), dtype=torch.long),
                'spike':torch.tensor([[0, 1, 1, 0]]), 'wide':torch.tensor([[0, 1, 1, 1]]),
                'base':torch.tensor([[0, 1, 1, 1]])}
        memory = History(data)
        idx = torch.tensor([0])
        before = memory.weights(idx)
        self.assertAlmostEqual(float(before.mean()), 1., places=6)
        self.assertGreater(before[0,0], before[0,3])
        self.assertEqual(memory.observe(idx, torch.tensor([[1, 0, 1, 0]])).tolist(), [2, 1, 1, 1])
        self.assertGreater(memory.weights(idx)[0,1], memory.weights(idx)[0,2])
        self.assertEqual(before[0,1], before[0,2])
        resume = History(data)
        for key, v in resume.state().items():
            v.copy_(memory.state()[key])
        torch.testing.assert_close(resume.weights(idx), memory.weights(idx))
        self.assertEqual(resume.persistent.sum(), 1)

    def test_tail_mass_and_gradients(self):
        logits = torch.tensor([[1., .5, .2, -.3]], requires_grad=True)
        p = logits.log_softmax(-1)
        ids = torch.tensor([[0, 1]])
        prob = torch.tensor([[.5, .3]])
        actual = objective(p, ids, prob, 1.)
        q = torch.cat([p.exp()[0,:2], p.exp()[0,2:].sum().view(1)])
        teacher = torch.tensor([.5, .3, .2])
        expected = (teacher*(teacher.log()-q.log())).sum()-TOP_WEIGHT*p[0,0]
        torch.testing.assert_close(expected, actual)
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        same = torch.tensor([[0., -100., -100., -100.]])
        self.assertTrue(torch.isfinite(objective(same, ids, torch.tensor([[1., 0.]]), 1.)))

    def test_adaptive_split(self):
        labels = np.repeat(np.arange(4), 16)
        v = np.tile([1.,0.,0.], (64, 1))
        v[:8] *= -1
        refined = refine(labels, v)
        self.assertEqual(len(np.unique(refined)), 5)
        self.assertTrue(np.all(refined[16:] == labels[16:]))
        self.assertAlmostEqual(conflict(refined, v)[1], 0.)
        self.assertAlmostEqual(conflict(labels, v)[1], .25)
        np.testing.assert_array_equal(refine(labels, np.zeros_like(v)), labels)

    def test_projection_and_occupancy(self):
        rng = np.random.default_rng(503)
        points = rng.standard_normal((128, 3))
        v = np.tile([1.,0.,0.,0.], (128, 1))
        v[::2] *= -1
        learned, explained = learn_xyz(points, v)
        self.assertGreater(explained, .9)
        np.testing.assert_allclose(learned.mean(0), points.mean(0), atol=1e-12)
        self.assertAlmostEqual(float(learned.var(0).sum()), float(points.var(0).sum()))
        labels = partition(learned)
        self.assertLess(conflict(labels, v)[1], conflict(partition(points), v)[1])
        shuffled = rng.permutation(labels)
        np.testing.assert_array_equal(np.bincount(shuffled), np.bincount(labels))
        with self.assertRaises(ValueError):
            partition(points[:21])

    def test_signed_route_and_neighborhood(self):
        share = Neighborhood(np.array([1, 0, 1, 0]), 'cpu')
        g = torch.tensor([[2.], [0.], [-2.], [1.]])
        value = share(g)
        torch.testing.assert_close(value, torch.tensor([[.5], [.375], [-.5], [.625]]))
        torch.testing.assert_close(share.observed, -g)
        # Confirm the hook sees each output row before the spike-table scatter.
        base = torch.zeros((32, 32))
        keys = np.ones((64, 16), dtype=np.uint32)
        layer = Factors(base, 4, (keys, 1))
        layer.row_hook = Neighborhood(np.repeat(np.arange(2),16), 'cpu')
        layer(base).sum().backward()
        self.assertEqual(layer.row_hook.observed.shape, (32, 4))
        self.assertEqual(layer.left.grad.shape, (16, 4))

    def test_cohort_counts(self):
        ref = np.array([1,1,1,1,1,1])
        base = np.array([0,1,1,0,1,0])
        narrow = np.array([0,1,0,1,1,0])
        wide = np.array([0,1,0,1,1,0])
        outcome = np.array([1,0,1,0,1,2])
        masks = population(ref, base, narrow, wide)
        score = changes(ref, narrow, outcome, masks)
        self.assertEqual(score, dict(matches=3, changed=5, gains=2, losses=2,
                                     net=0, persistent_gains=1, unanimous_losses=1))
