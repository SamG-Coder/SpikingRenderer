"""Continue rank-88 spike training with token history and spatial gradient sharing."""
import argparse
import gc
import json
import math
from pathlib import Path
import struct
import zipfile

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from adapter import packet
from bundle import digest
from distill import model, restore, scores, vector_bytes
from donor_stream import token_hash
from donor_train import TOP_WEIGHT
from history_prepare import COUNT, TOP, sample
from spike_update import Readouts, read_features
from transfer_report import read

METHODS = ('plain', 'history', 'xyz', 'velocity', 'split', 'shuffled')
EPOCHS = 3
LR = .000023
VECTOR_LR = .00003


class History:
    """One record per training prefix. Update only after using the previous state."""
    def __init__(self, data):
        self.ref = data['ids'][..., 0]
        self.last = data['spike'] == self.ref
        self.misses = sum((data[k] != self.ref).float() for k in ('base', 'wide', 'spike'))
        self.discounts = torch.zeros_like(self.misses)
        self.recovered = torch.zeros_like(self.misses)
        self.visits = torch.full_like(self.misses, 3.)
        self.persistent = self.misses == 3

    def weights(self, idx):
        # Repeated misses and recently broken matches both need attention.
        raw = 1+1.5*self.misses[idx]/self.visits[idx]+2*self.discounts[idx]+.5*self.recovered[idx]
        return raw/raw.mean()

    @torch.no_grad()
    def observe(self, idx, picks):
        hit = picks == self.ref[idx]
        old = self.last[idx]
        gained, lost = hit & ~old, ~hit & old
        self.misses[idx] += (~hit).float()
        self.visits[idx] += 1
        self.recovered[idx] = self.recovered[idx]*.5+gained.float()
        self.discounts[idx] = self.discounts[idx]*.5+lost.float()
        self.last[idx] = hit
        return torch.stack([hit.sum(), gained.sum(), lost.sum(), (hit & self.persistent[idx]).sum()])

    def state(self):
        return {k: v for k,v in vars(self).items() if k not in ('ref', 'persistent')}


def objective(logp, ids, probs, weights):
    # Preserve unlisted probability mass as one outcome in the KL term.
    pred = logp.gather(-1, ids)
    tail = (1-probs.sum(-1)).clamp_min(0)
    remaining = (1-pred.exp().sum(-1)).clamp_min(1e-7)
    div = (probs*(probs.clamp_min(1e-30).log()-pred)).sum(-1)
    div += tail*(tail.clamp_min(1e-30).log()-remaining.log())
    return (div-TOP_WEIGHT*weights*pred[..., 0]).mean()


@torch.no_grad()
def warm_start(root, student, readout, layout):
    # Decode the same LRS1 readout tables the native decoder consumes.
    raw = (root/'adapter.bin').read_bytes()
    if packet(raw[8:]) != raw or struct.unpack_from('<4sI', raw, 8) != (b'LRS1', len(readout.layers)):
        raise ValueError('Bad warm-start packet')
    pos = 16
    for offset, _, module in readout.layers:
        if struct.unpack_from('<III', raw, pos) != (offset, module.left.shape[1], module.checksum):
            raise ValueError('Incompatible spike geometry')
        pos += 12
        for param in (module.left, module.right):
            size = param.numel()*2
            param.copy_(torch.frombuffer(bytearray(raw[pos:pos+size]), dtype=torch.bfloat16).view_as(param))
            pos += size
    if pos != len(raw):
        raise ValueError('Extra adapter data')
    vectors = (root/'rate-kl.bf16').read_bytes()
    params = dict(student.named_parameters())
    order = sorted((v['data_offsets'][0], k) for k, v in layout.items() if k in params and params[k].ndim == 1)
    pos = 0
    for _, name in order:
        p = params[name]
        end = pos+2*p.numel()
        p.copy_(torch.frombuffer(bytearray(vectors[pos:end]), dtype=torch.bfloat16).view_as(p))
        pos = end
    if vector_bytes(student, layout) != vectors or readout.snapshot() != raw[8:]:
        raise ValueError('Warm start did not reproduce stored parameters')


def checkpoint(folder, net, layout, readout):
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'adapter.bin').write_bytes(readout.export())
    (folder/'rate-kl.bf16').write_bytes(vector_bytes(net, layout))


def load_batch(folder):
    meta = read(folder/'training_inputs.json')
    path = folder/'train.safetensors'
    if meta['state_sha256'] != digest(path):
        raise ValueError('Changed training records')
    data = load_file(path, device='cuda')
    full, idx = sample()
    if not torch.equal(data['tokens'], full[idx]) or token_hash(data['tokens']) != meta['train_sha256']:
        raise ValueError('Invalid training split or order')
    if data['ids'].shape != (COUNT, 128, TOP) or data['probs'].shape != data['ids'].shape:
        raise ValueError('Wrong teacher distribution')
    return data, meta


def branch_source_verified(root):
    archive = root/'rate-kl-adapter.zip'
    if digest(archive) != read(root/'measurement.json')['checkpoint']['zip_sha256']:
        return False
    with zipfile.ZipFile(archive) as z:
        return all(z.read(k) == (root/k).read_bytes() for k in ('adapter.bin', 'rate-kl.bf16'))


def run(a, size, method):
    root, base = a.dir/size, a.children/'base'
    path = root/method
    if (path/'training.json').exists():
        raise FileExistsError('Already trained '+str(path))
    path.mkdir(parents=True, exist_ok=True)
    data, inputs = load_batch(root)
    if inputs['size'] != size:
        raise ValueError('Wrong donor')
    initial = a.children/('spike_'+size)
    log = read(initial/'training.json')
    if (log['targets_sha256'] != inputs['source_sha256'] or digest(base/'rate.safetensors') != log['base_sha256']
            or read(initial/'measurement.json')['checkpoint']['decoded_sha256'] != inputs['children']['spike']):
        raise ValueError('Wrong initial checkpoint')
    if not branch_source_verified(initial):
        raise ValueError('Initial parameters do not match the measured archive')
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('high')
    net = model()
    net.config._attn_implementation = 'eager'
    restore(net, base/'rate.safetensors')
    layout = json.loads((base/'layout.bin').read_bytes()[8:])
    vectors = [p.requires_grad_() for p in net.parameters() if p.ndim == 1]
    readout = Readouts(88, read_features(base/'spikes.bin'))
    factors = readout.install(net, layout)
    memory = History(data)
    branch = method not in ('plain', 'history')
    start = root/'history'/'first' if branch else initial
    warm_start(start, net, readout, layout)
    history, spatial = [], None
    if branch:
        from history_space import install
        first = read(root/'history'/'training.json')
        if first['inputs'] != inputs:
            raise ValueError('Branch uses different training samples')
        state = load_file(start/'state.safetensors', device='cuda')
        for key, value in memory.state().items():
            value.copy_(state[key])
        history = first['epochs'][:1]
        spatial = install(a, start, path, readout, layout, method)
    params = vectors+factors
    print('Start', size, method, 'persistent errors', int(memory.persistent.sum()), flush=True)
    for epoch in range(len(history), EPOCHS):
        # Every arm restarts AdamW and rounds its weights at pass boundaries,
        # so a fork after pass one is a faithful continuation of history.
        optimizer = torch.optim.AdamW([dict(params=vectors, lr=VECTOR_LR), dict(params=factors, lr=LR)],
                                      weight_decay=0, foreach=True)
        masters = [p.detach().clone() for p in params]
        counters = torch.zeros(4, dtype=torch.long, device='cuda')
        losses = []
        velocity = {}
        if method == 'history' and epoch == 0:
            for offset, _, module in readout.layers:
                store = velocity[str(offset)] = torch.zeros(module.row[0].shape[0], module.left.shape[1], device='cuda')
                def collect(g, acc=store):
                    acc.sub_(g.detach())
                    return g
                module.row_hook = collect
        order = np.random.default_rng(503+epoch).permutation(COUNT).reshape(-1, 2)
        for i, batch in enumerate(order):
            idx = torch.as_tensor(batch, device='cuda')
            optimizer.zero_grad(set_to_none=True)
            pred = scores(net, data['tokens'][idx])
            weights = memory.weights(idx) if method != 'plain' else 1.
            loss = objective(pred, data['ids'][idx], data['probs'][idx], weights)
            counters += memory.observe(idx, pred.detach().argmax(-1))
            losses.append(loss.detach())
            loss.backward()
            del pred, loss
            with torch.no_grad():
                torch._foreach_copy_(params, masters)
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                for group, rate in zip(optimizer.param_groups, (VECTOR_LR, LR), strict=True):
                    group['lr'] = rate*(.1+.9*math.cos(math.pi*.5*(i+1)/len(order))**2)
                optimizer.step()
                torch._foreach_copy_(masters, params)
                for param in params:
                    param.copy_(param.bfloat16())
        hits, gains, lost, hard = counters.tolist()
        record = dict(epoch=epoch+1, online_matches=hits, gained=gains, lost=lost,
                      persistent_hits=hard, mean_loss=float(torch.stack(losses).mean()))
        history.append(record)
        print(size, method, record, flush=True)
        if velocity:
            for _, _, module in readout.layers:
                module.row_hook = None
            checkpoint(path/'first', net, layout, readout)
            save_file(velocity, path/'first'/'velocity.safetensors')
            save_file(memory.state(), path/'first'/'state.safetensors')
        del optimizer, masters
    checkpoint(path, net, layout, readout)
    if spatial is not None:
        from history_space import finish
        finish(readout, spatial, path)
    result = dict(inputs=inputs, method=method, seed=17, steps=EPOCHS*(COUNT//2), epochs=history,
                  lr=LR, vector_lr=VECTOR_LR, teacher_ce=TOP_WEIGHT, initial_persistent=int(memory.persistent.sum()),
                  adapter_bytes=(path/'adapter.bin').stat().st_size, spatial=spatial,
                  adapter_sha256=digest(path/'adapter.bin'), vectors_sha256=digest(path/'rate-kl.bf16'))
    if result['adapter_bytes'] != log['adapter_bytes']:
        raise ValueError('Archive size would differ')
    (path/'training.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/history'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--debug', type=Path, default=Path('out/debug'))
    p.add_argument('--sizes', nargs='+', choices=['14','32'], default=['32','14'])
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    args = p.parse_args()
    for donor in args.sizes:
        for name in args.methods:
            run(args, donor, name)
            gc.collect()
            torch.cuda.empty_cache()
