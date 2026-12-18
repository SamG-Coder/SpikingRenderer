"""Build training-only per-position history and a compact distribution from each frozen donor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from bundle import digest
from distill import windows
from donor_stream import MANIFEST, STEPS, WIDTH, project, token_hash
from render_probe import frame, init, load
from transfer_report import read

COUNT = 192
TOP = 64


def sample():
    # Select a fixed subset without replacement from the original training windows.
    tokens = windows('train', STEPS*2)
    index = np.random.default_rng(104).permutation(len(tokens))[:COUNT]
    return tokens, index


@torch.no_grad()
def targets(folder, size, index, full):
    info = read(folder/'reference.json')
    path = folder/'targets.safetensors'
    if (info['source'] != MANIFEST[size]['revision'] or info['train_sha256'] != token_hash(full)
            or info['targets_sha256'] != digest(path)):
        raise ValueError('Unverified donor state cache')
    data = load_file(path)
    head = data['head'].cuda()
    values, labels = [], []
    for rows in np.array_split(index, len(index)//4):
        logits = project(data['train'][rows].cuda().float(), head)
        if (logits.argmax(-1) >= WIDTH).any():
            raise ValueError('Unrepresentable donor winner')
        probs, ids = logits[..., :WIDTH].softmax(-1).topk(TOP)
        values.append(probs.cpu())
        labels.append(ids.cpu())
        del logits
    return torch.cat(values), torch.cat(labels), info['targets_sha256']


def run(a):
    torch.set_float32_matmul_precision('highest')
    train, index = sample()
    batch = train[index]
    base = init(load(a.children, a.cache, 'base'))
    common = torch.from_numpy(frame(base, batch)[0])
    del base
    for size in a.sizes:
        folder = a.dir/size
        folder.mkdir(parents=True, exist_ok=True)
        probs, ids, sha = targets(a.states/size, size, index, train)
        print('Targets', size, 'mean retained probability', float(probs.sum(-1).mean()), flush=True)
        data = dict(probs=probs, ids=ids, base=common, tokens=batch.cpu())
        sources = {}
        for name in ('spike', 'wide'):
            label = name+'_'+size
            net = init(load(a.children, a.cache, label))
            data[name] = torch.from_numpy(frame(net, batch)[0])
            sources[name] = read(a.children/label/'measurement.json')['checkpoint']['decoded_sha256']
            del net
        path = folder/'train.safetensors'
        save_file(data, path)
        meta = dict(size=size, source_sha256=sha, children=sources, train_sha256=token_hash(batch),
                    state_sha256=digest(path), count=COUNT, positions=COUNT*128, top=TOP,
                    mean_mass=float(probs.sum(-1).mean()),
                    initial_hits={k:int((data[k] == ids[...,0]).sum()) for k in ('base','spike','wide')})
        (folder/'training_inputs.json').write_text(json.dumps(meta, indent=2)+'\n', newline='\n')
        print('Initial matches', size, meta['initial_hits'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('out/debug/cache'))
    p.add_argument('--dir', type=Path, default=Path('out/history'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--states', type=Path, default=Path('out/donors'))
    p.add_argument('--sizes', nargs='+', choices=['14','32'], default=['32','14'])
    run(p.parse_args())
