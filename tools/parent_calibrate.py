"""Collect Qwen2.5-1.5B training moments and embedding priorities, without test data."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from distill import corpus, windows
from hierarchy_targets import shared
from transfer import teacher, HASH


@torch.inference_mode()
def collect(folder, count):
    folder.mkdir(parents=True, exist_ok=False)
    net = teacher()
    torch.set_float32_matmul_precision('high')
    # Hold only one quarter of the 28 layers' Gram matrices on the GPU at once.
    data = windows('train', count, seed=1679)
    mass = torch.zeros(net.config.vocab_size, device='cuda')
    top = mass.clone()
    for start in range(0, 28, 7):
        grams = {}
        hooks = []

        def hook(key):
            def record(module, inputs):
                x = inputs[0].flatten(0, 1).float()
                grams[key].addmm_(x.T, x)
            return record

        for name, module in net.named_modules():
            if not isinstance(module, torch.nn.Linear) or not name.startswith('model.layers.'):
                continue
            key = name+'.weight'
            if shared(key) == key and start <= int(key.split('.')[2]) < start+7:
                grams[key] = torch.zeros((module.in_features,)*2, device='cuda')
                hooks.append(module.register_forward_pre_hook(hook(key)))
        try:
            for b in data.split(4):
                hidden = net.model(b[:, :-1], use_cache=False).last_hidden_state
                if start == 0:
                    logits = net.lm_head(hidden).flatten(0, 1)
                    mass.add_(logits.softmax(-1).sum(0))
                    ids = logits.topk(2).indices.flatten()
                    top.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))
                    del logits
        finally:
            for h in hooks:
                h.remove()
        for key, gram in grams.items():
            if not torch.isfinite(gram).all():
                raise ValueError(key)
            np.save(folder/(key+'.npy'), gram.div_(count*128).cpu().numpy())
        del grams, gram
        print('Collected through layer', start+7, flush=True)
    freq = np.bincount(corpus('train'), minlength=len(mass))
    np.savez(folder/'tokens.npz', frequency=freq, mass=mass.cpu().numpy(), top=top.cpu().numpy())
    (folder/'calibration.json').write_text(json.dumps(dict(parent=HASH, positions=count*128, seed=1679), indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/parent/calibration'))
    p.add_argument('--windows', type=int, default=512)
    a = p.parse_args()
    collect(a.dir, a.windows)
