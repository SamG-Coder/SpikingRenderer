"""Offline controls for streaming, vocabulary projection and donor comparisons."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import safe_open, save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from donor_stream import blocks, forward, kernel, WIDTH
from donor_train import check_size, shared_scores, training_loss
from donor_report import alignment, normalize_probes, preference, transfers


class DonorTests(unittest.TestCase):
    @torch.inference_mode()
    def test_split_layer_and_causality(self):
        torch.manual_seed(5)
        for tied in (False, True):
            config = Qwen2Config(vocab_size=WIDTH, hidden_size=16, num_hidden_layers=2,
                                 intermediate_size=32, num_attention_heads=2,
                                 num_key_value_heads=1, tie_word_embeddings=tied)
            config._attn_implementation = 'sdpa'
            net = Qwen2ForCausalLM(config).bfloat16().eval()
            weights = dict(net.named_parameters())
            tokens = torch.randint(0, 100, (3, 129))
            tokens[1, :60] = tokens[0, :60]
            with tempfile.TemporaryDirectory() as temp:
                def shards():
                    for i, keys in enumerate([list(weights)[:5], list(weights)[5:]]):
                        path = Path(temp)/(str(i)+'.safetensors')
                        save_file({k: weights[k] for k in keys}, path)
                        with safe_open(path, framework='pt') as f:
                            yield f
                states, head, grams = forward(config, blocks(config, shards(), 'cpu'), tokens, 0, 2)
                expected = net.model(tokens[:, :-1], use_cache=False).last_hidden_state
                torch.testing.assert_close(states, expected, rtol=.02, atol=.02)
                torch.testing.assert_close(states[0, :60], states[1, :60], rtol=0, atol=0)
                self.assertTrue(torch.equal(head, net.lm_head.weight))
                self.assertEqual(grams.shape, (2, 256, 256))

    def test_padding_projection(self):
        x = torch.tensor([[4., 1., -1.], [1., 2., 0.]])
        y, mass = shared_scores(x, 2)
        torch.testing.assert_close(y.exp(), x[:, :2].softmax(-1))
        self.assertAlmostEqual(mass, float(x.softmax(-1)[:, -1].max()))
        with self.assertRaises(ValueError):
            shared_scores(x, 4)
        with self.assertRaises(ValueError):
            shared_scores(torch.tensor([1., 2., 3.]), 2)

    def test_preference_excludes_shared_choices(self):
        a = np.array([[1, 2, 3], [1, 2, 3]])
        b = np.array([[1, 5, 3], [1, 2, 5]])
        self.assertEqual(preference(a, b, a, b)['percentage_points'], 100.)
        self.assertEqual(preference(b, a, a, b)['percentage_points'], -100.)
        self.assertEqual(preference(b, b, a, b)['extra_matches'], 0)
        with self.assertRaises(ValueError):
            preference(a, b, a, a)
        truth = np.array([[1, 5, 3], [1, 2, 3]])
        stats = transfers(b, a, b, truth)
        self.assertEqual(stats['opportunities'], 1)
        self.assertEqual(stats['fixed'], 1)
        self.assertEqual(stats['copied_errors'], 1)

    def test_budget_and_capacity(self):
        check_size('spike', 284851334, 15139696, 299991128)
        check_size('wide', 284851334, 60556144, 345407576)
        check_size('half_lr', 284851334, 60556144, 345407576)
        with self.assertRaises(ValueError):
            check_size('spike', 284851334, 60556144, 345407576)
        with self.assertRaises(ValueError):
            check_size('wide', 284851334, 60556144, 345407577)

    def test_mixed_supervision(self):
        tokens = torch.tensor([[2, 1, 0]])
        pred = torch.tensor([[[1., 2., 3.], [3., 2., 1.]]], requires_grad=True).log_softmax(-1)
        teacher = pred.detach().flip(-1)
        _, a = training_loss(pred, tokens, teacher, 0.)
        _, b = training_loss(pred, tokens, None, 1.)
        _, mix = training_loss(pred, tokens, teacher, .5)
        torch.testing.assert_close(mix, (a+b)*.5)
        g = torch.autograd.grad(mix, pred)[0]
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(-g[0, 0, 1], .25)

    def test_depth_mapping(self):
        blocks = np.eye(4).reshape(4, 2, 2)
        summary, full = alignment(blocks, np.repeat(blocks, 2, axis=0))
        self.assertEqual(summary['donor_blocks'], [0, 2, 5, 7])
        self.assertEqual(summary['mean'], 1.)
        self.assertEqual(full.shape, (4, 8))

    def test_normalized_probe(self):
        rng = np.random.default_rng(123)
        x = rng.standard_normal((2, 256, 8))
        centered = x-x.mean(1, keepdims=True)
        g = centered@centered.transpose(0, 2, 1)
        z = x[:, np.arange(256) % 128 != 0]
        z -= z.mean(1, keepdims=True)
        z /= np.linalg.norm(z, axis=2, keepdims=True)
        z -= z.mean(1, keepdims=True)
        expected = z@z.transpose(0, 2, 1)
        expected /= np.linalg.norm(expected, axis=(1, 2), keepdims=True)
        np.testing.assert_allclose(normalize_probes(g), expected, atol=1e-12)

    def test_layer_similarity(self):
        x = torch.randn(2, 16, 24)
        y = torch.cat([x*2+1., torch.zeros_like(x)], dim=2)
        torch.testing.assert_close((kernel(x)*kernel(y)).sum(), torch.tensor(1.))
        self.assertTrue(torch.isfinite(kernel(x*0)).all())


if __name__ == '__main__':
    unittest.main()
