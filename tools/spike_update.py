"""Generate both correction factors from frozen eight-tick features and learned synapses."""
import json
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from adapter import Adapters, packet


def read_features(path):
    codes = {}
    with path.open('rb') as f:
        while head := f.read(12):
            offset, n, check = struct.unpack('<III', head)
            if offset in codes or n % 16 or not 0 < n <= 16*32768:
                raise ValueError('Bad spike feature record')
            data = f.read(n*4)
            if len(data) != n*4 or packet(data)[4:8] != head[8:]:
                raise ValueError('Damaged spike feature data')
            codes[offset] = (np.frombuffer(data, dtype='<u4').reshape(-1, 16), check)
    return codes


def routing(keys, device):
    size, rem = divmod(len(keys), 32)
    if not size or rem or keys.shape[1] != 16:
        raise ValueError('Expected 16 banks and channel count divisible by 32')
    addresses = (keys >> 1) % size + size*np.arange(16)
    signs = (keys & 1).astype('f')*.5-.25
    return torch.as_tensor(addresses, device=device), torch.as_tensor(signs, device=device)


def emit(table, route):
    index, gain = route
    return F.embedding_bag(index, table, per_sample_weights=gain, mode='sum')


class Factors(nn.Module):
    def __init__(self, weight, rank, features):
        super().__init__()
        rows, cols = weight.shape
        self.generated = features is not None
        if self.generated:
            keys, self.checksum = features
            if len(keys) != rows+cols:
                raise ValueError('Wrong spike feature dimensions')
            self.row = routing(keys[:rows], weight.device)
            self.col = routing(keys[rows:], weight.device)
            rows, cols = rows//2, cols//2
        self.left = nn.Parameter(weight.new_zeros((rows, rank)))
        shape = (cols, rank) if self.generated else (rank, cols)
        self.right = nn.Parameter(weight.new_empty(shape).normal_(std=.02).bfloat16().float())

    def forward(self, base):
        left, right = self.left, self.right
        if self.generated:
            left, right = emit(left, self.row), emit(right, self.col).T
            # Optional training-only gradient sharing in output-channel space,
            # before autograd distributes the update to signed spike addresses.
            hook = getattr(self, 'row_hook', None)
            if hook is not None and left.requires_grad:
                left.register_hook(hook)
        merged = torch.addmm(base, left, right)
        rounded = merged.detach().bfloat16().float()
        return merged+(rounded-merged.detach())


class Readouts(Adapters):
    def __init__(self, down_rank, features=None):
        if down_rank < 2 or down_rank % 2 or down_rank > 512:
            raise ValueError('Invalid rank')
        super().__init__(.0006*(4/down_rank)**.5)
        self.ranks = {'.mlp.down_proj': down_rank, '.self_attn.o_proj': down_rank//2,
                      '.self_attn.v_proj': down_rank//2}
        self.features = features

    def make_update(self, weight, rank, offset):
        return Factors(weight, rank, None if self.features is None else self.features[offset])

    def snapshot(self):
        if self.features is None:
            return super().snapshot()
        data = bytearray(struct.pack('<4sI', b'LRS1', len(self.layers)))
        for offset, _, module in self.layers:
            data.extend(struct.pack('<III', offset, module.left.shape[1], module.checksum))
            for part in (module.left, module.right):
                data.extend(part.detach().bfloat16().view(torch.int16).cpu().numpy().tobytes())
        return data


@torch.no_grad()
def verify_trial(folder, source, mode='rate'):
    """Recompute every decoded weight separately from the serialized parameters."""
    data = (folder/'adapter.bin').read_bytes()
    if packet(data[8:]) != data:
        raise ValueError('Invalid correction stream')
    magic, count = struct.unpack_from('<4sI', data, 8)
    if magic not in (b'LRA1', b'LRS1') or not count:
        raise ValueError('Unknown correction format')
    generated = magic == b'LRS1'
    codes = read_features(source/'spikes.bin') if generated else {}
    before = load_file(source/f'{mode}.safetensors')
    after = load_file(folder/f'{mode}-kl-adapter.safetensors')
    layout = json.loads((source/'layout.bin').read_bytes()[8:])
    offsets = {layout[k]['data_offsets'][0]//2: k for k in before if before[k].ndim == 2}
    pos = 16
    for _ in range(count):
        offset, rank = struct.unpack_from('<II', data, pos)
        pos += 8
        name = offsets.pop(offset)
        rows, cols = before[name].shape
        if generated:
            keys, check = codes[offset]
            if check != struct.unpack_from('<I', data, pos)[0]:
                raise ValueError('Feature checksum mismatch')
            pos += 4
        size = rank*(rows+cols)*(1 if generated else 2)
        parts = torch.frombuffer(bytearray(data[pos:pos+size]), dtype=torch.bfloat16).cuda().float()
        pos += size

        def expand(table, route):
            width = len(route)//32
            result = table.new_zeros(len(route), rank)
            for bank, key in enumerate(route.T):
                index = torch.tensor(((key >> 1) % width + bank*width).astype('i8'), device='cuda')
                gain = torch.tensor((key & 1).astype('f'), device='cuda')*.5-.25
                result.addcmul_(table[index], gain[:, None])
            return result

        if generated:
            table = parts.view(-1, rank)
            left = expand(table[:rows//2], keys[:rows])
            right = expand(table[rows//2:], keys[rows:]).T.contiguous()
        else:
            left = parts[:rows*rank].view(rows, rank)
            right = parts[rows*rank:].view(rank, cols)
        delta = torch.zeros(rows, cols, device='cuda')
        # Explicit FP32 products and sums in native rank order.
        for k in range(rank):
            delta.add_(left[:, k:k+1]*right[k:k+1])
        expected = (before[name].cuda().float()+delta).bfloat16()
        if not torch.equal(expected.cpu(), after[name]):
            raise ValueError(f'Native generation mismatch at {name}')
    if pos != len(data) or any(not torch.equal(before[k], after[k]) for k in offsets.values()):
        raise ValueError('Unexpected bytes or changes to unmodified matrices')
    vectors = sorted((layout[k]['data_offsets'][0], k) for k in after if after[k].ndim == 1)
    packed = torch.cat([after[k] for _, k in vectors]).view(torch.int16).numpy().tobytes()
    if packed != (folder/f'{mode}-kl.bf16').read_bytes():
        raise ValueError('Tuned vectors differ')
    print('Verified', count, 'matrices and all other weights', flush=True)
