"""Measure the full path between the decoded narrow and wide BF16 children."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bundle import digest
from distill import windows
from render_probe import frame, init, load, mix
from transfer_report import effect, test_data, read


def transitions(a, b, ref):
    return dict(changed=int((a != b).sum()), gained=int(((a != ref) & (b == ref)).sum()),
                lost=int(((a == ref) & (b != ref)).sum()))


def paths(stack, ref):
    hits = stack == ref
    flips = (stack[1:] != stack[:-1]).sum(0)
    changes = (hits[1:] != hits[:-1]).sum(0)
    return dict(positions=ref.size, stable_token=int((flips == 0).sum()),
                multiple_changes=int((flips >= 2).sum()),
                return_to_token=int(((flips > 0) & (stack[0] == stack[-1])).sum()),
                briefly_matched=int((~hits[0] & ~hits[-1] & hits.any(0)).sum()),
                briefly_lost=int((hits[0] & hits[-1] & ~hits.all(0)).sum()),
                repeated_match_crossings=int((changes >= 2).sum()),
                always_matched=int(hits.all(0).sum()), never_matched=int((~hits.any(0)).sum()))


def run(a, size):
    folder = a.dir/'donor'/size
    report = read(folder/'scores.json')
    prior = np.load(folder/'frames.npz')
    val = windows('validation', 64, seed=287)
    test, _, hashes = test_data(a.source)
    truth = test[:, 1:].cpu().numpy()
    path = a.states/size/'test.npy'
    if hashes != report['test_sha256'] or digest(path) != report['donor_picks_sha256']:
        raise ValueError('Reference mismatch')
    ref = np.load(path)
    first, last = [load(a.children, a.cache, k+'_'+size) for k in ('spike', 'wide')]
    net = init(first)
    params = {k: p for k, p in net.named_parameters() if not torch.equal(first[k], last[k])}
    data = torch.cat((val, test))
    results, ids = [], []
    for i in range(9):
        mix(params, first, last, i/8)
        picks, loss, margin = [t[len(val):] for t in frame(net, data)]
        if i in (0, 4, 8) and not np.array_equal(picks, prior[{0:'narrow',4:'mix_0.5',8:'wide'}[i]]):
            raise ValueError('Mismatch at a known frame')
        if not np.isfinite(loss).all() or not np.isfinite(margin).all():
            raise ValueError('Invalid scores')
        ids.append(picks)
        row = dict(t=i/8, matches=int((picks == ref).sum()), correct=int((picks == truth).sum()),
                   nll=float(loss.mean(dtype='d')), from_start=effect(picks, ids[0], ref))
        if i:
            row.update(transitions(ids[-2], picks, ref))
        results.append(row)
        print(size, i, row['matches'], row['correct'], flush=True)
    stack = np.stack(ids)
    record = dict(donor=size, checkpoints=report['checkpoints'], test_sha256=hashes,
                  reference_sha256=digest(path), frames=results, paths=paths(stack, ref))
    (folder/'trajectory.json').write_text(json.dumps(record, indent=2)+'\n', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('out/debug/cache'))
    p.add_argument('--dir', type=Path, default=Path('out/debug'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--states', type=Path, default=Path('out/donors'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--donors', nargs='+', choices=['14','32'], default=['32','14'])
    args = p.parse_args()
    torch.set_float32_matmul_precision('highest')
    for size in args.donors:
        run(args, size)
        torch.cuda.empty_cache()
