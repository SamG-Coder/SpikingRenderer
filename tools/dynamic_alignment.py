"""Check whether the selected spatial links also agree on separate validation text."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from bundle import digest
from dynamic_train import directions
from history_space import unit
from transfer_report import read


def alignment(links, folds):
    rows, slots = np.where(links >= 0)
    targets = links[rows, slots]
    if not len(rows):
        raise ValueError('Empty graph')

    def cosine(v):
        vec = unit(v)
        return (vec[rows]*vec[targets]).sum(-1)

    pooled = cosine(folds.sum(0))
    return dict(links=len(rows), mean_cosine=float(pooled.mean()), positive=int((pooled > 0).sum()),
                positive_all_four=int(np.all([cosine(v) > 0 for v in folds], axis=0).sum()))


def compare(a, size):
    folder = a.dir/size
    fit = read(a.output/size/'results.json')['fit']
    decoded = a.cache/('spike_'+size+'.safetensors')
    if digest(decoded) != fit['inputs']['child']:
        raise ValueError('Child changed')
    head = load_file(decoded, device='cuda')['model.embed_tokens.weight']
    models = {}
    for arm in ('single', 'pooled', 'shuffle', 'reject'):
        path = folder/(arm+'.safetensors')
        if digest(path) != fit['arms'][arm]['sha256']:
            raise ValueError('Graph changed')
        models[arm] = load_file(path, device='cuda')
    state = models['reject']
    result = {}
    for split in ('train', 'val'):
        path = folder/(split+'.safetensors')
        if digest(path) != fit['inputs'][split]['sha256']:
            raise ValueError('Split changed')
        data = load_file(path, device='cuda')
        folds = directions(data, head, state['mean'], state['std'])
        result[split] = {arm:alignment(m['links'].cpu().numpy(), folds) for arm,m in models.items()}
    print(size, result)
    (a.output/size/'alignment.json').write_text(json.dumps(result, indent=2)+'\n', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('docs/results/dynamic'))
    a = p.parse_args()
    torch.set_float32_matmul_precision('highest')
    for size in ('14', '32'):
        compare(a, size)
