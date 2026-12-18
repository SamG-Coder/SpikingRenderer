"""Measure whether channel agreement survives on different prefixes at fixed weights."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from bundle import digest
from distill import model, restore, scores, windows
from donor_stream import project, token_hash, WIDTH
from history_space import conflict, learn_xyz, partition, refine, unit
from history_train import load_batch, objective, TOP, warm_start
from spike_update import Readouts, read_features
from transfer_report import read


@torch.no_grad()
def validation(state, inputs):
    full = windows('validation', 64, seed=287)
    info = read(state/'reference.json')
    path = state/'targets.safetensors'
    if (digest(path) != inputs['source_sha256'] or info['val_sha256'] != token_hash(full)
            or info['targets_sha256'] != inputs['source_sha256']):
        raise ValueError('Different validation reference')
    data = load_file(path)
    head = data['head'].cuda()
    probs, ids = [], []
    for batch in data['val'].split(4):
        logits = project(batch.cuda().float(), head)
        if int(logits.argmax(-1).max()) >= WIDTH:
            raise ValueError('Donor exceeds child vocabulary')
        p, i = logits[..., :WIDTH].softmax(-1).topk(TOP)
        probs.append(p)
        ids.append(i)
    return dict(tokens=full, probs=torch.cat(probs), ids=torch.cat(ids))


def gradients(net, readout, data):
    result = {}
    for offset, _, module in readout.layers:
        acc = result[offset] = module.left.new_zeros(len(module.row[0]), module.left.shape[1])
        def record(g, target=acc):
            target.sub_(g.detach())
            return g
        module.row_hook = record
    for i in range(0, 64, 2):
        keys = slice(i, i+2)
        net.zero_grad(set_to_none=True)
        pred = scores(net, data['tokens'][keys])
        objective(pred, data['ids'][keys], data['probs'][keys], 1.).backward()
        del pred
    net.zero_grad(set_to_none=True)
    for _, _, module in readout.layers:
        module.row_hook = None
    return {k:v.cpu().numpy().astype('d') for k,v in result.items()}


def run(a, size):
    base, root = a.children/'base', a.dir/size
    first = root/'history'/'first'
    torch.set_float32_matmul_precision('highest')
    train, inputs = load_batch(root)
    val = validation(a.states/size, inputs)
    torch.set_float32_matmul_precision('high')
    net = model()
    net.config._attn_implementation = 'eager'
    restore(net, base/'rate.safetensors')
    layout = json.loads((base/'layout.bin').read_bytes()[8:])
    readout = Readouts(88, read_features(base/'spikes.bin'))
    readout.install(net, layout)
    warm_start(first, net, readout, layout)
    old = load_file(first/'velocity.safetensors')
    points = np.fromfile(a.debug/'channels.fp16', '<f2').reshape(-1, 3).astype('d')
    if digest(a.debug/'channels.fp16') != read(a.debug/'capture.json')['positions']:
        raise ValueError('Changed positions')
    # Same frozen weights, same number of positions, same uniform loss.
    print('Frozen probes', size, flush=True)
    seen = gradients(net, readout, train)
    unseen = gradients(net, readout, val)
    start = 0
    groups, fields = [], []
    rng = np.random.default_rng(37)
    for offset, _, module in readout.layers:
        n, m = len(module.row[0]), len(module.col[0])
        p = points[start:start+n]
        start += n+m
        v = old[str(offset)].numpy().astype('d')
        updated, _ = learn_xyz(p, v)
        learned = partition(updated)
        split = refine(learned, v)
        labels = dict(xyz=partition(p), velocity=learned, split=split, shuffled=rng.permutation(split))
        row = dict(offset=offset, rows=n)
        cols = [split]
        for name, batch in [('train', seen), ('validation', unseen)]:
            g = batch[offset]
            row[name+'_cosine'] = float((unit(g)*unit(v)).sum()/n)
            for method, ids in labels.items():
                per_cell, row[name+'_'+method] = conflict(ids, g)
                if method == 'split':
                    cols.append(per_cell[ids])
        groups.append(row)
        fields.append(np.column_stack(cols))
    if start != len(points):
        raise ValueError('Partial capture')
    means = {k:float(np.average([r[k] for r in groups], weights=[r['rows'] for r in groups]))
             for k in groups[0] if k not in ('offset', 'rows')}
    print(size, means, flush=True)
    np.save(root/'transfer.npy', np.concatenate(fields).astype('<f4'))
    record = dict(positions_per_split=8192, validation_sha256=token_hash(val['tokens']),
                  train_sha256=token_hash(train['tokens'][:64]), checkpoint=digest(first/'adapter.bin'),
                  vectors=digest(first/'rate-kl.bf16'), means=means, groups=groups)
    (root/'transfer.json').write_text(json.dumps(record, allow_nan=False, indent=2)+'\n', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/history'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--states', type=Path, default=Path('out/donors'))
    p.add_argument('--debug', type=Path, default=Path('out/debug'))
    p.add_argument('--sizes', nargs='+', choices=['14','32'], default=['32','14'])
    args = p.parse_args()
    for donor in args.sizes:
        run(args, donor)
        gc.collect()
        torch.cuda.empty_cache()
