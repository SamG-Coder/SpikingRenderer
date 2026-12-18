"""Sequentially fit the existing FP16 scales to teacher block outputs at fixed bit cost."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from safetensors.torch import safe_open

from bundle import digest
from distill import windows
from layer_budget import copy_base, raw, records, verify
from parent_vq import butterfly, EMBED, entries, scale_bytes
from transfer import teacher
from transfer_report import read


def unpack(data, bits, device):
    """Inverse of parent_vq.pack, with two zero bytes to permit a final 24-bit read."""
    if len(data)%bits:
        raise ValueError('Fractional group')
    x = torch.tensor(np.frombuffer(data+bytes(2), dtype=np.uint8), device=device, dtype=torch.int32)
    offsets = torch.arange(len(data)*8//bits, device=device, dtype=torch.int32)*bits
    pos = offsets//8
    words = x[pos] | x[pos+1] << 8 | x[pos+2] << 16
    return (words >> (offsets%8)) & ((1 << bits)-1)


class Round(torch.autograd.Function):
    # An additive straight-through estimate silently converts -0 to +0.
    @staticmethod
    def forward(ctx, x, dtype):
        return x.to(dtype).float()

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def straight(x, dtype):
    return Round.apply(x, dtype)


class Scales(nn.Module):
    """Train relative log-scales, preserving the signs of the column transform."""
    def __init__(self, row, col):
        super().__init__()
        self.register_buffer('initial', torch.cat([row, col]))
        self.rows = len(row)
        self.delta = nn.Parameter(torch.zeros_like(self.initial))

    def values(self):
        return straight(self.initial*self.delta.clamp(-.7, .7).exp(), torch.float16)

    def forward(self, unscaled):
        scales = self.values()
        result = (unscaled*scales[self.rows:])*scales[:self.rows, None]
        return straight(result, torch.bfloat16)


def install(layer, idx, packed, books, checkpoint):
    fitted = {}
    for name, m in list(layer.named_modules()):
        if not isinstance(m, nn.Linear):
            continue
        key = f'model.layers.{idx}.{name}.weight'
        rows, cols = m.weight.shape
        _, bits, payload = packed[key]
        splits = 2*(rows+cols)
        device = m.weight.device
        scales = torch.tensor(np.frombuffer(payload[:splits], dtype='<f2'), device=device, dtype=torch.float)
        ids = unpack(payload[splits:], bits, device)
        values = butterfly(books[bits][ids].view(rows, cols))
        m.weight.data.copy_(values)
        unit = Scales(scales[:rows], scales[rows:])
        parametrize.register_parametrization(m, 'weight', unit)
        if not torch.equal(m.weight.detach().bfloat16().cpu(), checkpoint.get_tensor(key)):
            raise ValueError('Incorrect unscaled reconstruction for '+key)
        fitted[key] = (m, unit)
    return fitted


def error(output, target):
    # Average relative squared error across tokens so very large residuals
    # do not determine the fit of an entire block.
    denominator = target.square().mean(-1).clamp_min(1.e-9)
    return ((output-target).square().mean(-1)/denominator).mean()


def fit_block(original, index, inputs, teacher_inputs, rotary, packed, books, checkpoint, steps, batch, ntrain):
    student = copy.deepcopy(original)
    fitted = install(student, index, packed, books, checkpoint)
    params = [u.delta for _, u in fitted.values()]
    opt = torch.optim.AdamW(params, lr=.012, weight_decay=0., fused=True)

    @torch.no_grad()
    def run(block, states):
        return torch.cat([block(x, position_embeddings=rotary) for x in states.split(8)])

    target = run(original, teacher_inputs)
    before = run(student, inputs[ntrain:])
    initial = best = float(error(before, target[ntrain:]))
    chosen = [p.detach().clone() for p in params]
    best_step = 0
    for step in range(1, steps+1):
        start = ((step-1)*batch)%ntrain
        opt.zero_grad(set_to_none=True)
        x = inputs[start:start+batch]
        y = student(x, position_embeddings=rotary)
        loss = error(y, target[start:start+batch])
        loss = loss+.003*sum(p.square().mean() for p in params)
        loss.backward()
        opt.param_groups[0]['lr'] = .012*(.1+.9*math.cos(.5*math.pi*step/steps)**2)
        opt.step()
        if step%32 == 0 or step == steps:
            val = float(error(run(student, inputs[ntrain:]), target[ntrain:]))
            if not math.isfinite(val):
                raise ValueError('Non-finite validation loss')
            if val < best:
                best = val
                best_step = step
                chosen = [p.detach().clone() for p in params]
    hashes = {}
    with torch.no_grad():
        torch._foreach_copy_(params, chosen)
        for key, (m, unit) in fitted.items():
            offset, bits, payload = packed[key]
            scales = scale_bytes(unit.values())
            packed[key] = (offset, bits, scales+payload[len(scales):])
            hashes[key] = hashlib.sha256(raw(m.weight.bfloat16())).hexdigest()
            parametrize.remove_parametrizations(m, 'weight', leave_parametrized=True)
        outputs = run(student, inputs)
        final = float(error(outputs[ntrain:], target[ntrain:]))
        similarity = float(F.cosine_similarity(outputs[ntrain:], target[ntrain:], dim=-1).mean())
    stats = dict(initial=initial, final=final, selected=best_step, cosine=similarity)
    return outputs, target, stats, hashes


def calibrate(src, folder, steps, exe):
    if digest(src/'parent.safetensors') != read(src/'plan.json')['decoded_sha256']:
        raise ValueError('Unexpected base')
    copy_base(src, folder)
    layout = (src/'layout.bin').read_bytes()
    stream = records(src/'projections.bin', layout)
    arrays, header = next(stream)
    packed = dict(stream)
    books = {k: torch.tensor(v, device='cuda', dtype=torch.float) for k, v in arrays.items()}
    torch.manual_seed(981)
    torch.set_float32_matmul_precision('high')
    net = teacher()
    batch = 4
    ntrain = steps*batch
    tokens = torch.cat([windows('train', ntrain, seed=1679), windows('validation', 32, seed=323)])[:, :-1]
    teacher_inputs = net.model.embed_tokens(tokens)
    rotary = net.model.rotary_emb(teacher_inputs, torch.arange(128, device='cuda')[None, :])
    stats = []
    expected = {}
    start = time.perf_counter()
    with safe_open(src/'parent.safetensors', framework='pt') as checkpoint:
        inputs = F.embedding(tokens, checkpoint.get_tensor(EMBED).cuda()).float()
        for _, key, _ in entries(layout):
            if key not in packed:
                expected[key] = hashlib.sha256(raw(checkpoint.get_tensor(key))).hexdigest()
        for idx, layer in enumerate(net.model.layers):
            inputs, teacher_inputs, item, hashes = fit_block(
                layer, idx, inputs, teacher_inputs, rotary, packed, books, checkpoint, steps, batch, ntrain)
            print('Layer', idx, item, round(time.perf_counter()-start, 1), flush=True)
            stats.append(item)
            expected.update(hashes)
    with (folder/'projections.bin').open('wb') as dst:
        dst.write(header)
        for offset, bits, payload in packed.values():
            dst.write(struct.pack('<II', offset, bits)+payload)
    if (folder/'projections.bin').stat().st_size != (src/'projections.bin').stat().st_size:
        raise ValueError('Projection budget changed')
    del net, layer, inputs, teacher_inputs
    torch.cuda.empty_cache()
    verify(folder, expected, exe)
    report = dict(source_sha256=digest(src/'parent.safetensors'), decoded_sha256=digest(folder/'parent.safetensors'),
                  layers=stats, train_positions=ntrain*128, validation_positions=32*128, steps=steps)
    (folder/'plan.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('out/layers/shift'))
    p.add_argument('--dir', type=Path, default=Path('out/layers/fit'))
    p.add_argument('--steps', type=int, default=128)
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    args = p.parse_args()
    if args.steps < 1:
        p.error('Expected positive number of updates')
    calibrate(args.source, args.dir, args.steps, args.exe)
