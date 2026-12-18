"""Causality, graph filtering, readout and native motion checks."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from dynamic import CELLS, MODES, features, motion, reference, scores
from dynamic_alignment import alignment
from dynamic_capture import shortlist
from dynamic_train import graph, permute


class ContextTests(unittest.TestCase):
    def test_tied_logits_preserve_argmax(self):
        x = torch.tensor([[1., 5., 5., 5., 0.], [0., 5., 2., 1., 5.]])
        ids, gaps, mass = shortlist(x.clone(), 3)
        self.assertTrue(torch.equal(ids[:, 0], x.argmax(-1)))
        self.assertTrue(all(len(set(row)) == 3 for row in ids.tolist()))
        torch.testing.assert_close(gaps, x.gather(-1, ids)-x.amax(-1, keepdim=True))
        torch.testing.assert_close(mass, x.log_softmax(-1).amax(-1, keepdim=True))

    def test_reject_resets_voltage_and_never_crosses_windows(self):
        links = torch.full((1, 4), -1, dtype=torch.int32)
        x = torch.tensor([[[.6], [.6], [.7]], [[-.6], [.9], [.6]]])
        pulse, keep, shift = motion(x, links, MODES['reject'])
        self.assertEqual(pulse.squeeze(-1).tolist(), [[0., 1., 0.], [0., 1., 0.]])
        self.assertEqual(keep.squeeze(-1).tolist(), [[0., 1., 1.], [0., 0., 1.]])
        self.assertEqual(motion(x, links, MODES['history'])[0][1, 1].item(), 0.)
        self.assertEqual(shift.count_nonzero(), 0)

    def test_dynamic_weight_downweights_dissimilar_neighbour(self):
        x = torch.tensor([[[0., 1., -3.]]])
        links = torch.tensor([[1, 2, -1, -1], [-1]*4, [-1]*4], dtype=torch.int32)
        fixed = motion(x, links, MODES['uniform'])[2]
        dynamic = motion(x, links, MODES['current'])[2]
        self.assertAlmostEqual(fixed[0, 0, 0].item(), -.5)
        self.assertAlmostEqual(dynamic[0, 0, 0].item(), 1./6)

    def test_consensus_refuses_unsupported_edges(self):
        rng = np.random.default_rng(3)
        xyz = rng.normal(size=(24, 3))
        folds = np.ones((4, 24, 6))
        folds[-1, 0] = -1
        _, links, stats = graph(xyz, folds)
        self.assertEqual(stats['isolated'], 1)
        self.assertEqual(alignment(links, folds)['positive_all_four'], stats['links'])
        self.assertLess(alignment(permute(links), folds)['positive_all_four'], stats['links'])
        self.assertTrue(np.all(links[0] == -1) and not (links == 0).any())
        self.assertFalse((links == np.arange(len(links))[:, None]).any())
        np.testing.assert_array_equal(np.sort((links >= 0).sum(1)),
                                      np.sort((permute(links) >= 0).sum(1)))
        self.assertTrue((graph(xyz, folds[:1])[1][0] >= 0).all())

    def test_prefix_only_and_zero_strength(self):
        g = torch.Generator().manual_seed(130)
        def rand(*shape):
            return torch.randn(shape, generator=g)
        head = rand(64, CELLS)
        state = dict(cell=torch.arange(CELLS), mean=torch.zeros(CELLS), std=torch.ones(CELLS),
                     links=torch.randint(CELLS, (CELLS, 4), dtype=torch.int32, generator=g))
        ids, gap, mass = shortlist(rand(2, 12, 64), 16)
        data = dict(ids=ids, gap=gap, mass=mass, lens=rand(2, 12, 16, 3),
                    x=rand(2, 12, CELLS), inputs=ids[..., 0])
        for arm in ('cheap', 'reject', 'analog'):
            full = features(data, head, state, arm)
            for length in (1, 7):
                part = features({k:v[:, :length] for k,v in data.items()}, head, state, arm)
                torch.testing.assert_close(part, full[:, :length])
            params = dict(scale=torch.ones(full.shape[-1]), weights=rand(full.shape[-1]), strength=0.)
            torch.testing.assert_close(gap, scores(gap, full, params))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_native_modes(self):
        g = torch.Generator().manual_seed(382)
        links = torch.randint(-1, 137, (137, 4), dtype=torch.int32, generator=g)
        x = torch.randn(4, 128, 137, generator=g)
        for mode in MODES.values():
            expected = reference(x, links, mode)
            with torch.cuda.stream(torch.cuda.Stream()):
                actual = motion(x.cuda(), links.cuda(), mode)
                for gpu, cpu in zip(actual, expected, strict=True):
                    torch.testing.assert_close(gpu.cpu(), cpu, atol=1.e-6, rtol=0)


if __name__ == '__main__':
    unittest.main()
