"""Numerical checks for diagnostic channels and the matched rate control."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from flow_replay import paths, transitions
from render_flow import cancellation
from render_probe import address_load, identify, mix, per_channel, relative, summary
from render_report import check_training, compare


class RenderTests(unittest.TestCase):
    def test_axes_and_zero_norm(self):
        x = torch.tensor([[3., 4.], [0., 0.]])
        self.assertEqual(per_channel(x).tolist(), [7., 0., 3., 4.])
        self.assertEqual(relative(x, 2*x).tolist(), [1., 0., 1., 1.])
        self.assertEqual(identify('model.layers.10.self_attn.o_proj.weight'), (10, 1))
        self.assertEqual(identify('model.layers.2.self_attn.v_proj.bias'), (-1, -1))

    def test_routing_ignores_sign_and_separates_banks(self):
        keys = np.zeros((64, 16), dtype='<u4')
        keys[16:, :] = 2
        keys[0::2, :] |= 1
        loads = address_load(keys)
        np.testing.assert_array_equal(loads[:16], 16.)
        np.testing.assert_array_equal(loads[16:], 48.)

    def test_replay_mask_and_interpolation(self):
        w = {'a': torch.ones(2, 3).bfloat16(), 'b': torch.ones(2).bfloat16()}
        a = {k: v*2 for k, v in w.items()}
        b = {k: v*6 for k, v in w.items()}
        mix(w, a, b, lambda k: torch.tensor([True, False]) if k == 'a' else 0)
        self.assertEqual(w['a'][:, 0].tolist(), [6., 2.])
        self.assertEqual(w['b'].tolist(), [2., 2.])
        mix(w, a, b, .5)
        self.assertTrue(all(bool((x == 4).all()) for x in w.values()))

    def test_changes_are_not_all_wins_or_losses(self):
        prev = np.zeros((1, 128), dtype='i')
        ids, ref = prev.copy(), prev.copy()
        ids[0, :3] = [1, 1, 1]
        ref[0, :3] = [0, 1, 2]
        stats = compare(ids, prev, ref, ids)
        self.assertEqual((stats['changed'], stats['fixed'], stats['lost']), (3, 1, 1))
        self.assertEqual(stats['agreement']['matches_delta'], 0)
        self.assertEqual(stats['accuracy']['matches_delta'], 3)
        self.assertEqual(summary((ids, prev, prev), ref, (prev,))['correct'], 126)
        with self.assertRaises(ValueError):
            summary((ids, np.full_like(prev, np.nan, dtype='f'), prev), ref)

    def test_local_cancellation(self):
        velocity = np.array([[1., 0, 0], [-1., 0, 0], [0, 0, 0]])
        local, total = cancellation(velocity, np.array([0, 0, 1]))
        np.testing.assert_array_equal(local, [1., 1., 0.])
        self.assertEqual(total, 1.)
        self.assertEqual(cancellation(velocity, np.arange(3))[1], 0.)
        self.assertEqual(cancellation(velocity*0, np.arange(3))[1], 0.)

    def test_path_crossings(self):
        picks = np.array([[0, 1, 1, 1], [1, 0, 1, 0], [0, 1, 1, 0]])
        ref = np.ones(4, dtype=int)
        report = paths(picks, ref)
        self.assertEqual(report['stable_token'], 1)
        self.assertEqual(report['return_to_token'], 2)
        self.assertEqual(report['briefly_lost'], 1)
        self.assertEqual(report['briefly_matched'], 1)
        self.assertEqual(transitions(picks[0], picks[1], ref), dict(changed=3, gained=1, lost=2))

    def test_controls_match(self):
        fields = ('base_sha256 targets_sha256 train_sha256 size steps selected reg selection seed '
                  'ranks lr top_weight text_share adapter_bytes').split()
        log = dict.fromkeys(fields, 1)
        wide = dict(log, method='wide', adapter_lr=.001)
        reduced = dict(log, method='half_lr', adapter_lr=.0005)
        check_training(wide, reduced)
        legacy = {k: v for k,v in wide.items() if k != 'text_share'}
        check_training(legacy, dict(reduced, text_share=0.))
        with self.assertRaises(ValueError):
            check_training(legacy, reduced)
        for k in ('seed', 'lr', 'ranks', 'steps', 'adapter_lr'):
            with self.assertRaises(ValueError):
                check_training(wide, dict(reduced, **{k: 3}))
