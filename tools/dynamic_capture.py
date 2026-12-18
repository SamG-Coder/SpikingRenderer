"""Capture causal student features and only train/validation donor winners."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from bundle import digest
from distill import windows
from donor_stream import STEPS, MANIFEST, project, token_hash
from render_probe import init, load
from transfer_report import read

TOP = 16
TAPS = (12, 18, 22)


def shortlist(logits, k=TOP):
    # topk has unspecified tie order. Reserve slot zero for the FP32 argmax.
    best = logits.argmax(-1, keepdim=True)
    peak = logits.gather(-1, best)
    mass = peak-logits.logsumexp(-1, keepdim=True)
    logits.scatter_(-1, best, -torch.inf)
    rest, ids = logits.topk(k-1)
    return torch.cat([best, ids], -1), torch.cat([peak, rest], -1)-peak, mass


@torch.no_grad()
def capture(net, inputs, *, baseline=False):
    """All tokens supplied here are visible inputs. Retain no shifted targets."""
    length = inputs.shape[1]
    if not 1 <= length <= 128:
        raise ValueError('Expected 1 to 128 input tokens')
    x = net.model.embed_tokens(inputs)
    rotary = net.model.rotary_emb(x, torch.arange(length, device=x.device)[None, :])
    taps = []
    for depth, layer in enumerate(net.model.layers, 1):
        for part in x.split(32):
            part.copy_(layer(part, position_embeddings=rotary))
        if not baseline and depth in TAPS:
            taps.append(net.model.norm(x))
    for part in x.split(32):
        part.copy_(net.model.norm(part))
    head = net.lm_head.weight.float()
    if baseline:
        return torch.cat([F.linear(part.float(), head).argmax(-1) for part in x.split(4)])
    result = []
    for i in range(0, len(inputs), 4):
        sl = slice(i, i+4)
        ids, gap, mass = shortlist(F.linear(x[sl].float(), head))
        vectors = head[ids]
        lens = torch.stack([(vectors*h[sl].float().unsqueeze(-2)).sum(-1) for h in taps], -1)
        result.append(dict(ids=ids, gap=gap, mass=mass, lens=lens-lens[..., :1, :]))
    return dict(x=x, inputs=inputs.contiguous(),
                **{key: torch.cat([r[key] for r in result]) for key in result[0]})


@torch.no_grad()
def prepare(a, size, tokens):
    src, dst = a.states/size, a.dir/size
    dst.mkdir(parents=True, exist_ok=True)
    ref = read(src/'reference.json')
    state = src/'targets.safetensors'
    child = 'spike_'+size
    info = read(a.children/child/'measurement.json')
    if (ref['source'] != MANIFEST[size]['revision'] or digest(state) != ref['targets_sha256']
            or info['val_sha256'] != ref['val_sha256']):
        raise ValueError('Donor cache mismatch')
    target = load_file(state)
    head = target['head'].cuda()
    net = init(load(a.children, a.cache, child))
    meta = dict(child=info['checkpoint']['decoded_sha256'], donor=ref['targets_sha256'],
                revision=ref['source'], top=TOP, taps=TAPS)
    for name, data in tokens.items():
        if token_hash(data) != ref[name+'_sha256']:
            raise ValueError('Prefix mismatch')
        print(size, name, 'projecting teacher', flush=True)
        teacher = torch.cat([project(b.cuda().float(), head).argmax(-1)
                             for b in target[name].split(4)])
        print(size, name, 'capturing student', flush=True)
        rows = capture(net, data[:, :-1])
        path = dst/(name+'.safetensors')
        save_file({**rows, 'teacher': teacher}, path)
        hit = rows['ids'] == teacher[..., None]
        meta[name] = dict(sha256=digest(path), tokens=token_hash(data), count=teacher.numel(),
                          hits=int(hit[..., 0].sum()), reachable=int(hit.sum()))
        print(size, name, meta[name], flush=True)
        del rows
    (dst/'inputs.json').write_text(json.dumps(meta, indent=2)+'\n', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--states', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--sizes', nargs='+', choices=['14','32'], default=['32','14'])
    a = p.parse_args()
    torch.set_float32_matmul_precision('highest')
    splits = dict(train=windows('train', STEPS*2), val=windows('validation', 64, seed=287))
    for size in a.sizes:
        prepare(a, size, splits)
