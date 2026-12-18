"""Fit parent corrections on train windows, selecting checkpoints on validation only."""
import argparse
import gc
import json
import math
from pathlib import Path
import time

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from adapter import packet
from bundle import digest
from distill import windows, scores, kl, restore, vector_bytes
from parent_vq import MODEL
from spike_update import Readouts, read_features
from transfer import teacher, HASH


@torch.no_grad()
def cache(root, steps):
    # Cache teacher hidden states. This retains the full output distribution
    # without keeping a second copy of the entire network in GPU memory.
    torch.set_float32_matmul_precision('highest')
    net = teacher()
    result = dict(source=HASH, steps=steps)
    for name, n, seed in [('validation', 64, 287), ('train', 2*steps, 149)]:
        tokens = windows(name, n, seed=seed)
        states = torch.cat([net.model(b[:, :-1], use_cache=False).last_hidden_state.cpu()
                            for b in tokens.split(8)])
        result[name] = (tokens.cpu(), states)
        print('Saved teacher states', name, states.shape, flush=True)
    torch.save(result, root/'teacher.pt')
    tokens, states = result['validation']
    targets = torch.cat([net.lm_head(b.cuda()).argmax(-1) for b in states.split(2)])
    for base in [root, root/'pure']:
        restore(net, base/'parent.safetensors')
        test = torch.cat([scores(net, b.cuda()).argmax(-1) for b in tokens.split(2)])
        print('Initial validation', base, int((test == targets).sum()), targets.numel(), flush=True)


def train(root, method, data, net):
    folder = root/method
    folder.mkdir(exist_ok=False)
    fixed = method == 'vectors'
    source = (root/'pure' if fixed else root)/'parent.safetensors'
    torch.manual_seed(41)
    restore(net, source)
    layout = json.loads((root/'layout.bin').read_bytes()[8:])
    vectors = [p.requires_grad_() for p in net.parameters() if p.ndim == 1]
    generated = method == 'spike'
    readout = None if fixed else Readouts(16 if generated else 8, read_features(root/'spikes.bin') if generated else None)
    factors = [] if fixed else readout.install(net, layout)
    # Match the learning rates and optimizer budget in both arms.
    groups = [dict(params=vectors, lr=.0008)]
    if factors:
        groups.append(dict(params=factors, lr=.0008))
    params = vectors+factors
    master = [v.detach().clone() for v in params]
    opt = torch.optim.AdamW(groups, weight_decay=.01, fused=True)
    steps = data['steps']
    x, hidden = data['train']
    val, val_hidden = data['validation']
    head = load_file(MODEL)['model.embed_tokens.weight'].cuda().float()
    if digest(MODEL) != data['source'] or data['source'] != HASH:
        raise ValueError('Teacher mismatch')
    history = []
    started = time.perf_counter()

    @torch.no_grad()
    def measure(step):
        torch.set_float32_matmul_precision('highest')
        matches, loss = 0, 0.
        for b, h in zip(val.split(2), val_hidden.split(2), strict=True):
            ref = F.linear(h.cuda(), head).log_softmax(-1)
            pred = scores(net, b.cuda())
            matches += int((ref.argmax(-1) == pred.argmax(-1)).sum())
            loss += float(kl(ref, pred))
        torch.set_float32_matmul_precision('high')
        entry = dict(step=step, validation_matches=matches, validation_kl=loss*2/len(val))
        history.append(entry)
        print(method, entry, round(time.perf_counter()-started, 1), 'sec', flush=True)
        return (matches, -entry['validation_kl'])

    best = measure(0)
    selected = 0
    block = None if fixed else readout.snapshot()
    vec = vector_bytes(net, layout)
    for i, (tokens, state) in enumerate(zip(x.split(2), hidden.split(2), strict=True), 1):
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            ref = F.linear(state.cuda(), head).log_softmax(-1)
            target = ref.argmax(-1)
        pred = scores(net, tokens.cuda())
        loss = kl(ref, pred)-.12*pred.gather(-1, target[..., None]).mean()
        loss.backward()
        del pred, ref
        if not math.isfinite(float(loss.detach())):
            raise ValueError('Training diverged')
        with torch.no_grad():
            torch._foreach_copy_(params, master)
            torch.nn.utils.clip_grad_norm_(params, 1.)
            for g in opt.param_groups:
                g['lr'] = .0008*min(1., i/16)*(.1+.9*math.cos(.5*math.pi*i/steps)**2)
            opt.step()
            torch._foreach_copy_(master, params)
            for p in params:
                p.copy_(p.bfloat16())
        if i%32 == 0:
            print(method, i, 'loss', round(float(loss.detach()), 4), 'sec', round(time.perf_counter()-started, 1), flush=True)
        if i%128 == 0 or i == steps:
            candidate = measure(i)
            if candidate > best:
                best, selected = candidate, i
                block = None if fixed else readout.snapshot()
                vec = vector_bytes(net, layout)
    if not fixed:
        (folder/'adapter.bin').write_bytes(packet(block))
        readout.uninstall()
    (folder/'parent-kl.bf16').write_bytes(vec)
    meta = dict(method=method, steps=steps, seed=41, selected=selected, training_positions=steps*256,
                validation_positions=len(val)*128, base_sha256=digest(source), ranks={} if fixed else readout.ranks,
                history=history, correction_bytes=0 if fixed else 8+len(block), vector_bytes=len(vec))
    (folder/'training.json').write_text(json.dumps(meta, indent=2)+'\n')
    print('Selected', method, selected, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/parent'))
    p.add_argument('--steps', type=int, default=512)
    p.add_argument('--teacher-cache', type=Path, help='Reuse a prior run’s teacher states with --stage train')
    p.add_argument('--stage', choices=['all', 'cache', 'train'], default='all')
    p.add_argument('--methods', nargs='+', choices=['direct', 'spike', 'vectors'], default=['spike', 'direct', 'vectors'])
    a = p.parse_args()
    if a.stage in ('all', 'cache'):
        cache(a.dir, a.steps)
    if a.stage in ('all', 'train'):
        data = torch.load(a.teacher_cache or a.dir/'teacher.pt', weights_only=True, mmap=True)
        if data['steps'] != a.steps:
            p.error('Cache step count differs')
        net = teacher()
        for method in a.methods:
            train(a.dir, method, data, net)
            gc.collect()
            torch.cuda.empty_cache()
