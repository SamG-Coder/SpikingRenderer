"""Small offline checks for the optional PyTorch cross-model experiments."""
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))

from adapter import Adapters, packet
from alignment import attention, project, states
from bundle import files
from family_sample import header, read, sample
from generator import budget, LIMIT
from generator_chat import marker_rows, protect
from parent_vq import allocation, butterfly, MARKERS, members, overhead, pack
from layer_budget import choose
from layer_fit import Scales, straight, unpack
from spike_update import emit, routing, Factors, read_features


class Family(unittest.TestCase):
    def test_matched_budget(self):
        for base in [298583277, 284860172, 265488728, 234062846]:
            rank = budget(base)
            size = base+16+72*12+98+rank*344064
            self.assertLess(size, LIMIT)
            self.assertGreaterEqual(size+2*344064, LIMIT)
            self.assertEqual(rank % 2, 0)
        with self.assertRaises(ValueError):
            budget(299999995)

    def test_protected_markers(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp)/'model.safetensors'
            dest = Path(temp)/'protected.safetensors'
            entry = dict(shape=[4, 2], dtype='BF16', data_offsets=[4, 20])
            layout = json.dumps({'model.embed_tokens.weight': entry}).encode()
            prefix = struct.pack('<Q', len(layout))+layout+b'abcd'
            model.write_bytes(prefix+b'A000B111C222D333')
            rows = marker_rows(model, [1, 3])
            model.write_bytes(prefix+b'X000Y111Z222W333')
            protect(model, dest, rows)
            self.assertEqual(dest.read_bytes(), prefix+b'X000B111Z222D333')
            self.assertEqual(model.read_bytes(), prefix+b'X000Y111Z222W333')
            with self.assertRaises(ValueError):
                marker_rows(model, [4])

    def test_parent_packing(self):
        rng = np.random.default_rng(37)
        for bits in range(1, 17):
            v = rng.integers(0, 1 << bits, size=8*31)
            raw = pack(v, bits)
            self.assertEqual(len(raw), bits*31)
            self.assertTrue(np.array_equal(unpack(raw, bits, 'cpu').numpy(), v))
            word = int.from_bytes(raw, 'little')
            self.assertEqual(list(v), [(word >> (i*bits)) & ((1 << bits)-1) for i in range(len(v))])
        with self.assertRaises(ValueError):
            pack([0, 1, 2, 3, 4, 5, 6, 8], 3)
        w = torch.arange(-256, 256, dtype=torch.float32).reshape(2, 256)
        self.assertTrue(torch.equal(butterfly(butterfly(w)), w*128))

    def test_shift_budget(self):
        candidates = {
            'early': dict(bits=12, protected=True, trial_loss=.1, relative_output_mse=.2),
            'cheap': dict(bits=12, trial_loss=.21, relative_output_mse=.2),
            'costly': dict(bits=12, trial_loss=.3, relative_output_mse=.1),
            'medium': dict(bits=12, trial_loss=.18, relative_output_mse=.1),
            'unchanged': dict(bits=14, relative_output_mse=.1),
        }
        self.assertEqual(choose(candidates), {'early': 14, 'cheap': 11, 'medium': 11})
        candidates.pop('cheap')
        candidates.pop('medium')
        with self.assertRaises(ValueError):
            choose(candidates)

    def test_signed_zero(self):
        x = torch.tensor([-0., .0, -.01, .1], requires_grad=True)
        y = straight(x, torch.bfloat16)
        self.assertTrue(torch.equal(y.view(torch.int32), x.bfloat16().float().view(torch.int32)))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_scale_gradients(self):
        layer = Scales(torch.tensor([.2, .4]), torch.tensor([1., -.5, 2.]))
        weight = torch.arange(1., 7.).view(2, 3)
        with torch.no_grad():
            layer.delta.copy_(torch.tensor([.03, -.02, .1, -.25, 0.]))
        result = layer(weight)
        row, col = (layer.initial*layer.delta.exp()).half().float().split([2, 3])
        expected = ((weight*col)*row[:, None]).bfloat16().float()
        self.assertTrue(torch.equal(result, expected))
        self.assertTrue(torch.equal(layer.values().sign(), layer.initial.sign()))
        result.square().sum().backward()
        self.assertTrue(torch.isfinite(layer.delta.grad).all())
        self.assertTrue((layer.delta.grad.abs() > 0).all())

    def test_parent_budget(self):
        rows = np.arange(1, 151937)
        tokens = dict(frequency=rows, mass=rows, top=rows)
        for budget in (46668229, 46555293):
            widths = allocation(tokens, budget)
            self.assertTrue((widths[list(MARKERS)] == 16).all())
            self.assertEqual(widths[-1], 4)
            self.assertEqual(widths[0], 1)
            size = 68+3*len(rows)+int(widths.sum())*192
            self.assertTrue(size <= budget < size+192)
        self.assertEqual(overhead(members('spike')), 626)
        self.assertEqual(overhead(members('pure')), 426)
        self.assertNotIn('network.bin', members('direct'))

    def test_signed_pooling(self):
        keys = np.tile(np.arange(16, dtype=np.uint32)*2+1, (128, 1))
        keys[1] ^= 1
        table = torch.arange(64*4, dtype=torch.float32).reshape(64, 4)
        response = emit(table, routing(keys, 'cpu'))
        expected = sum(table[i*4+i%4] for i in range(16))*.25
        torch.testing.assert_close(response[0], expected)
        torch.testing.assert_close(response[1], -expected)
        torch.testing.assert_close(response[2], expected)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'spikes.bin'
            payload = packet(keys.tobytes())
            record = struct.pack('<II', 9, keys.size)+payload[4:]
            path.write_bytes(record)
            self.assertTrue(np.array_equal(read_features(path)[9][0], keys))
            path.write_bytes(record[:-1])
            with self.assertRaises(ValueError):
                read_features(path)

    def test_generated_gradients(self):
        rng = np.random.default_rng(7)
        keys = rng.integers(0, 2**32, size=(384, 16), dtype=np.uint32)
        base = torch.zeros(128, 256)
        update = Factors(base, 8, (keys, 0))
        direct = Factors(base, 4, None)
        self.assertEqual(sum(p.numel() for p in update.parameters()),
                         sum(p.numel() for p in direct.parameters()))
        self.assertTrue(torch.equal(update(base), base))
        with torch.no_grad():
            update.left.normal_()
        update(base).square().sum().backward()
        for p in update.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum(), 0)

    def test_different_widths(self):
        torch.manual_seed(7)
        x = torch.randn(4, 64, 3)
        y = x @ torch.randn(4, 3, 7)
        mapping = project(x, y, ridge=0.)
        self.assertTrue(torch.allclose(x @ mapping, y, atol=2e-6))
        # Ridge should remain defined even with a singular Gram matrix.
        self.assertTrue(torch.isfinite(project(x*0, y)).all())

    def test_layer_pairing(self):
        def output(heads, depth):
            return SimpleNamespace(
                hidden_states=[torch.tensor([[[float(i), 1.]]]) for i in range(depth+1)],
                attentions=[torch.full((1, heads, 2, 2), float(i+1)) for i in range(depth)])
        for index, heads, depth in [(0, 14, 24), (1, 12, 28)]:
            data = output(heads, depth)
            x = states(data, index)
            y = attention(data, index)[:, 0, 0, 0]
            torch.testing.assert_close(y, torch.arange(1., 5.)*(depth/4))
            torch.testing.assert_close(x[:, 0, 0]/x[:, 0, 1], y)

    def test_factors(self):
        torch.manual_seed(5)
        net = nn.Module()
        net.config = SimpleNamespace(num_hidden_layers=1)
        net.block = nn.Module()
        net.block.mlp = nn.Module()
        net.block.self_attn = nn.Module()
        layout = {}
        for i, suffix in enumerate(reversed(Adapters.ranks)):
            _, sub, name = suffix.split('.')
            layer = nn.Linear(16, 8, bias=False).requires_grad_(False)
            setattr(getattr(net.block, sub), name, layer)
            layout['block'+suffix+'.weight'] = dict(data_offsets=[256*i, 256*i+256])
        saved = {key: val.clone() for key, val in net.state_dict().items()}
        a = Adapters()
        params = a.install(net, layout)
        self.assertEqual(6, len(params))
        layer = net.block.mlp.down_proj
        before = saved['block.mlp.down_proj.weight']
        with torch.no_grad():
            self.assertTrue(torch.equal(layer.weight, before.bfloat16().float()))
        layer(torch.randn(4, 16)).sum().backward()
        update = layer.parametrizations.weight[0]
        self.assertGreater(update.left.grad.abs().sum(), 0.)
        with torch.no_grad():
            update.left.fill_(.25)
            expected = (before+.25*update.right.sum(0)).bfloat16().float()
            self.assertTrue(torch.equal(layer.weight, expected))
        payload = a.export()
        self.assertEqual(packet(payload[8:]), payload)
        self.assertEqual(struct.unpack_from('<4sIII', payload, 8), (b'LRA1', 3, 0, 2))
        self.assertEqual(files('rate-kl-adapter'), files('rate-kl')+['adapter.bin'])
        a.uninstall()
        for name, value in net.state_dict().items():
            self.assertTrue(torch.equal(saved[name], value))

    def test_whole_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'test.safetensors'
            layout = {'matrix': dict(shape=[256, 128], dtype='BF16', data_offsets=[0, 65536])}
            text = json.dumps(layout).encode()
            path.write_bytes(struct.pack('<Q', len(text))+text+b''.join(bytes([i])*256 for i in range(256)))
            src = dict(header(path))['matrix']
            entry = sample('matrix', src, random.Random(7), budget=499)
            self.assertEqual(entry['shape'], [3, 128])
            data = read(path, entry['start'], entry['bytes'])
            self.assertEqual(data[::256], bytes(range(entry['first_row'], entry['first_row']+3)))
            with self.assertRaises(ValueError):
                read(path, path.stat().st_size-1, 2)
            src[2]['shape'][1] = 127
            with self.assertRaises(ValueError):
                sample('matrix', src, random.Random(7))


if __name__ == '__main__':
    unittest.main()
