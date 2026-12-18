"""Train stored and spike-generated Qwen corrections at matched archive budgets."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import torch

from bundle import bundle, digest, files
from distill import fit, kl, model, scores, windows
from spike_update import read_features, Readouts, verify_trial
from transfer import teacher

LIMIT = 300_000_000
STEPS = {'tiny': .00094, 'small': .00110, 'medium': .001375, 'large': .00200}


def read(path):
    return json.loads(path.read_text())


def prepare(root, scale, exe, src, donor):
    folder = root/'base'/scale
    folder.mkdir(parents=True, exist_ok=False)
    if scale == 'tiny':
        for name in [*files('rate'), 'rate.verify.json', 'rate.zip']:
            shutil.copyfile(donor/name, folder/name)
    else:
        for name in ('channels.npz', 'margins.npz'):
            shutil.copyfile(src/name, folder/name)
        shutil.copyfile(donor/'network.bin', folder/'network.bin')
        subprocess.run([sys.executable, 'tools/rate_targets.py', '--dir', folder,
                        '--step', str(STEPS[scale])], check=True)
        subprocess.run([exe, 'rate', '--dir', folder, '--network', folder/'network.bin',
                        '--targets', folder/'targets.safetensors', '--color', 'tensor'], check=True)
    subprocess.run([exe, 'recover', '--dir', folder, '--mode', 'rate', '--spike-features', '1'], check=True)
    if scale != 'tiny':
        if digest(folder/'targets.safetensors') != digest(folder/'rate.safetensors'):
            raise RuntimeError('Base archive changed quantization targets')
        bundle(folder.resolve(), 'rate', exe.resolve())


def budget(size):
    # 24 layers. At down rank r, O and V each have rank r/2.
    # Reserve the LRS1 header, checksums and the additional ZIP directory entry.
    per_rank = 2*24*(896+4864+(896+896+128+896)//2)
    room = LIMIT-1-size-(16+72*12+98)
    rank = min(256, 2*(room//(2*per_rank)))
    if rank < 2:
        raise ValueError('Insufficient room under the archive cap')
    return rank


def objective(parent, student, batch):
    with torch.no_grad():
        ref = scores(parent, batch)
        token = ref.argmax(-1)
    pred = scores(student, batch)
    loss = kl(ref, pred)
    return loss, loss-.12*pred.gather(-1, token[..., None]).mean()


def train(args, trials):
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('high')
    batches = windows('train', 2*args.steps).view(args.steps, 2, -1)
    parent = teacher()
    student = model()
    for net in (parent, student):
        net.config._attn_implementation = 'eager'
    val = [(b, scores(parent, b)) for b in windows('validation', 8).split(2)]
    decision = None
    if args.top:
        validation = windows('validation', 64, seed=287).view(32, 2, -1)
        decision = (validation, torch.stack([scores(parent, b).argmax(-1) for b in validation]))
    for name, scale, generated in trials:
        src = args.dir/'base'/scale
        info = read(src/'rate.verify.json')
        if digest(src/'rate.safetensors') != info['decoded_sha256'] or digest(src/'rate.zip') != info['zip_sha256']:
            raise RuntimeError('Base differs from verified archive')
        codes = read_features(src/'spikes.bin') if generated else None
        rank = budget(info['zip_bytes'])*(2 if generated else 1)
        folder = args.dir/name
        folder.mkdir(parents=True, exist_ok=False)
        print(name, 'base', info['zip_bytes'], 'rank', rank, flush=True)
        torch.manual_seed(17)
        config = SimpleNamespace(source=src, dir=folder, lr=.00015, reg=.05, interval=max(1, args.steps//5),
                                 decision=decision, last=args.last)
        readout = Readouts(rank, codes)
        torch.cuda.reset_peak_memory_stats()
        fit(config, 'rate', parent, student, batches, val, objective if args.top else None, readout)
        log = folder/'rate-train.json'
        report = read(log)
        if args.last:
            report['selection_rule'] = 'last_step'
        report.update(base=scale, base_bytes=info['zip_bytes'], base_sha256=info['decoded_sha256'],
                      generated=generated, top_weight=.12 if args.top else 0,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated())
        log.write_text(json.dumps(report, indent=2)+'\n')
        selected = next(x for x in report['history'] if x['step'] == report['selected'])
        print('Ready', name, 'selected', selected, flush=True)


def pack(root, name, exe):
    folder = root/name
    settings = read(folder/'rate-train.json')
    source = root/'base'/settings['base']
    if digest(source/'rate.safetensors') != settings['base_sha256']:
        raise ValueError('Wrong base')
    for member in files('rate'):
        if member != 'vectors.bf16':
            shutil.copyfile(source/member, folder/member)
    subprocess.run([exe, 'recover', '--dir', folder, '--mode', 'rate', '--distilled', '1', '--adapter', '1'], check=True)
    verify_trial(folder, source)
    bundle(folder.resolve(), 'rate-kl-adapter', exe.resolve())
    if (folder/'rate-kl-adapter.zip').stat().st_size >= LIMIT:
        raise ValueError('Exceeded the complete archive budget')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/generator'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--donor', type=Path, default=Path('out/transfer/donor'))
    p.add_argument('--scales', nargs='+', choices=STEPS, default=list(STEPS))
    p.add_argument('--types', nargs='+', choices=['spike', 'direct'], default=['spike', 'direct'])
    p.add_argument('--stage', choices=['all', 'prepare', 'train', 'pack'], default='all')
    p.add_argument('--steps', type=int, default=160)
    p.add_argument('--top', action='store_true', help='Also train on the teacher top choice')
    p.add_argument('--last', action='store_true', help='Keep the final step for a fixed-length control')
    args = p.parse_args()
    if args.steps < 1:
        p.error('Need a positive step count')
    suffix = f'_{args.steps}' if args.steps != 160 else ''
    if args.top:
        suffix += '_top'
    if args.last:
        suffix += '_last'
    trials = [(f'{kind}_{scale}{suffix}', scale, kind == 'spike')
              for scale in args.scales for kind in args.types]
    if args.stage in ('all', 'prepare'):
        for scale in args.scales:
            prepare(args.dir, scale, args.exe, args.source, args.donor)
    if args.stage in ('all', 'train'):
        train(args, trials)
        torch.cuda.empty_cache()
    if args.stage in ('all', 'pack'):
        for name, _, _ in trials:
            pack(args.dir, name, args.exe)


if __name__ == '__main__':
    main()
