"""Estimate mean squared gradients of the teacher log probabilities on calibration text."""
import argparse
import json
from pathlib import Path

import torch
from distill import ORIGINAL, model, restore, windows, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/adaptive'))
    p.add_argument('--batches', type=int, default=32)
    args = p.parse_args()
    torch.manual_seed(813)
    torch.set_float32_matmul_precision('high')
    net = model()
    restore(net, ORIGINAL)
    fields = {name: x.requires_grad_() for name,x in net.named_parameters() if x.ndim==2}
    acc = {name: torch.zeros((), device='cuda') for name in fields}
    for j,tok in enumerate(windows('train',args.batches*2,seed=181).split(2)):
        net.zero_grad(set_to_none=True)
        logprob = scores(net,tok).flatten(0,1)
        # One independent teacher draw at each position gives an unbiased
        # diagonal Fisher estimate in expectation over sampled continuations.
        with torch.no_grad():
            draws = torch.multinomial(logprob.exp(), 1)
        logprob.gather(1,draws).sum().backward()
        with torch.no_grad():
            for name,x in fields.items():
                acc[name] += x.grad.square().mean()
        if (j+1)%8==0:
            print('Batches',j+1,flush=True)
    fisher = {name: float(x)/(args.batches*256) for name,x in acc.items()}
    if not all(0 < x < float('inf') for x in fisher.values()):
        raise ValueError('Invalid sensitivity')
    args.dir.mkdir(exist_ok=True,parents=True)
    (args.dir/'fisher.json').write_text(json.dumps(fisher,indent=2)+'\n')
    print('Matrices',len(acc),'range',min(fisher.values()),max(fisher.values()))


if __name__=='__main__':
    main()
