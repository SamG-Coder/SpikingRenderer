"""Train and serialize BF16 low-rank corrections for native rate recovery."""
import json
import struct

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn.utils import parametrize


class Update(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        rows, cols = weight.shape
        self.left = nn.Parameter(weight.new_zeros((rows, rank)))
        right = weight.new_empty((rank, cols)).normal_(std=.02)
        self.right = nn.Parameter(right.bfloat16().float())

    def forward(self, weight):
        # Backpropagate through the addition. Match the native rounded
        # checkpoint in the forward pass. Validation uses native sum order.
        if torch.is_grad_enabled():
            merged = torch.addmm(weight, self.left, self.right)
            return merged + (merged.detach().bfloat16().float()-merged.detach())
        update = torch.zeros_like(weight)
        for k in range(len(self.right)):
            update.addcmul_(self.left[:, k:k+1], self.right[k:k+1])
        return (weight+update).bfloat16().float()


def packet(payload):
    h = 2166136261
    for b in payload:
        h = ((h ^ b)*16777619) & 0xffffffff
    return struct.pack('<II', len(payload), h)+payload


class Adapters:
    ranks = {'.mlp.down_proj': 4, '.self_attn.o_proj': 2, '.self_attn.v_proj': 2}

    def __init__(self, lr=.0006):
        self.lr = lr
        self.layers = []

    def make_update(self, weight, rank, offset):
        return Update(weight, rank)

    def install(self, net, layout):
        for name, layer in list(net.named_modules()):
            for suffix, rank in self.ranks.items():
                if name.endswith(suffix):
                    offset = layout[name+'.weight']['data_offsets'][0]//2
                    adapter = self.make_update(layer.weight, rank, offset)
                    parametrize.register_parametrization(layer, 'weight', adapter)
                    self.layers.append((offset, layer, adapter))
        if len(self.layers) != len(self.ranks)*net.config.num_hidden_layers:
            raise ValueError('Missing adapter projections')
        self.layers.sort(key=lambda item: item[0])
        return [p for _, _, adapter in self.layers for p in adapter.parameters()]

    def snapshot(self):
        payload = bytearray(struct.pack('<4sI', b'LRA1', len(self.layers)))
        for offset, _, adapter in self.layers:
            payload.extend(struct.pack('<II', offset, len(adapter.right)))
            for part in (adapter.left, adapter.right):
                payload.extend(part.detach().bfloat16().view(torch.int16).cpu().numpy().tobytes())
        return payload

    def export(self):
        return packet(self.snapshot())

    def uninstall(self):
        for _, layer, _ in self.layers:
            parametrize.remove_parametrizations(layer, 'weight', leave_parametrized=False)
        self.layers.clear()


@torch.no_grad()
def verify(folder):
    """Cross-check every native BF16 matrix against a separate PyTorch fold."""
    blob = (folder/'adapter.bin').read_bytes()
    if packet(blob[8:]) != blob:
        raise ValueError('Invalid adapter checksum')
    layout = json.loads((folder/'layout.bin').read_bytes()[8:])
    before = load_file(folder/'rate.safetensors')
    after = load_file(folder/'rate-kl-adapter.safetensors')
    offsets = {layout[key]['data_offsets'][0]//2: key for key in before if before[key].ndim == 2}
    magic, count = struct.unpack_from('<4sI', blob, 8)
    if magic != b'LRA1' or not count:
        raise ValueError('Invalid adapter header')
    pos = 16
    for _ in range(count):
        offset, rank = struct.unpack_from('<II', blob, pos)
        key = offsets.pop(offset)
        rows, cols = before[key].shape
        size = rank*(rows+cols)*2
        pos += 8
        parts = torch.frombuffer(bytearray(blob[pos:pos+size]), dtype=torch.bfloat16).float()
        pos += size
        left = parts[:rows*rank].reshape(rows, rank)
        right = parts[rows*rank:].reshape(rank, cols)
        correction = torch.zeros(rows, cols)
        for k in range(rank):
            correction += left[:, k:k+1]*right[k:k+1]
        if not torch.equal((before[key].float()+correction).bfloat16(), after[key]):
            raise ValueError(f'Native adapter mismatch on {key}')
    if pos != len(blob) or any(not torch.equal(before[k], after[k]) for k in offsets.values()):
        raise ValueError('Unexpected adapter bytes or changes to untouched matrices')
    vectors = sorted((layout[k]['data_offsets'][0], k) for k in after if after[k].ndim == 1)
    packed = torch.cat([after[k] for _, k in vectors]).view(torch.int16).numpy().tobytes()
    if packed != (folder/'rate-kl.bf16').read_bytes():
        raise ValueError('Updated vectors differ')
    print('Verified', count, 'adapter matrices and all other weights', flush=True)
