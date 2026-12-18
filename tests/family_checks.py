"""Small offline checks for the optional PyTorch cross-model experiments."""
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))

from adapter import Adapters, packet
from alignment import attention, project, states
from bundle import files
from family_sample import header, read, sample


class Family(unittest.TestCase):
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
