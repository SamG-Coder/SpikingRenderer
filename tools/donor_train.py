"""Train the same sub-300 MB child on real text, itself or a larger donor."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from bundle import bundle, digest, files
from distill import fit, kl, model, scores, windows
from donor_stream import CONTROLS, MANIFEST, STEPS, WIDTH, project, token_hash
from generator import LIMIT
from spike_update import read_features, Readouts, verify_trial
from transfer_report import read

MODE = 'rate-kl-adapter'
TRIALS = ('text', *CONTROLS, *MANIFEST)
TOP_WEIGHT = .12
RANKS = {'spike': 88, 'direct': 44, 'wide': 352, 'blend': 88, 'half_lr': 352}


def check_size(method, base_bytes, adapter_bytes, archive_bytes):
    # The ZIP entry for adapter.bin adds 98 bytes of headers and directory.
    if archive_bytes != base_bytes + adapter_bytes + 98:
        raise ValueError('Unexpected archive overhead')
    if method not in ('wide', 'half_lr') and archive_bytes >= LIMIT:
        raise ValueError('Matched archive exceeds budget')


def prepare(root, base, exe):
    dest = root/'base'
    dest.mkdir(parents=True, exist_ok=False)
    for k in files('rate'):
        shutil.copyfile(base/k, dest/k)
    subprocess.run([exe, 'recover', '--dir', dest, '--mode', 'rate', '--spike-features', '1'], check=True)
    if digest(base/'targets.safetensors') != digest(dest/'rate.safetensors'):
        raise ValueError('Protected base differs from native reconstruction')
    bundle(dest.resolve(), 'rate', exe.resolve(), deflate_layout=True)


def shared_scores(logits, width=WIDTH):
    # The larger output tables include 128 additional padding rows.
    if logits.shape[-1] < width:
        raise ValueError('Donor cannot cover child vocabulary')
    tail = 0.
    if logits.shape[-1] > width:
        if (logits.argmax(-1) >= width).any():
            raise ValueError('Unrepresentable donor choice')
        tail = float(logits.log_softmax(-1)[..., width:].exp().sum(-1).max())
    return logits[..., :width].log_softmax(-1), tail


def training_loss(pred, tokens, ref, share):
    # The text endpoint carries the same total loss weight as distillation.
    if ref is None:
        nll = -pred.gather(-1, tokens[:, 1:, None]).mean()
        return nll, (1+TOP_WEIGHT)*nll
    loss = kl(ref, pred)
    teacher_loss = loss-TOP_WEIGHT*pred.gather(-1, ref.argmax(-1, keepdim=True)).mean()
    if share == 0.:
        return loss, teacher_loss
    nll = -pred.gather(-1, tokens[:, 1:, None]).mean()
    return loss, (1-share)*teacher_loss+share*(1+TOP_WEIGHT)*nll


class Targets:
    def __init__(self, states, size, train, val, blend=False):
        if blend and size not in MANIFEST:
            raise ValueError('Use 14B or 32B with the combined loss')
        self.text_share = .5 if blend else float(size == 'text')
        self.index = 0
        self.batch = train
        self.text = size == 'text'
        self.maximum = 0.
        self.sha = None
        if not self.text:
            info = read(states/size/'reference.json')
            path = states/size/'targets.safetensors'
            expected = MANIFEST[size]['revision'] if size in MANIFEST else CONTROLS[size][1]
            self.sha = digest(path)
            if (info['size'] != size or info['source'] != expected or self.sha != info['targets_sha256']
                    or info['steps'] != STEPS or info['train_sha256'] != token_hash(train)
                    or info['val_sha256'] != token_hash(val)):
                raise ValueError('Incorrect training cache')
            weights = load_file(path)
            self.train = weights['train']
            self.val = weights['val']
            self.head = weights['head'].cuda()
            if (self.head.shape != (info['vocab'], info['width']) or self.train.shape !=
                    (2*STEPS, 128, info['width']) or self.val.shape != (64, 128, info['width'])):
                raise ValueError('Wrong state or vocabulary size')

    @torch.no_grad()
    def target(self, tokens, index, validation):
        if self.text:
            # A point mass has zero entropy. KL then equals cross-entropy.
            return torch.full((*tokens[:, 1:].shape, WIDTH), -1.e4, device=tokens.device).scatter_(
                -1, tokens[:, 1:, None], 0.)
        data = self.val if validation else self.train
        state = data[index:index+len(tokens)].cuda().float()
        # Exact FP32 projection, in tiles to bound transient GPU memory.
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision('highest')
            logits = project(state, self.head)
        finally:
            torch.set_float32_matmul_precision(precision)
        result, tail = shared_scores(logits)
        self.maximum = max(self.maximum, tail)
        return result

    def objective(self, teacher, student, tokens):
        if not torch.equal(self.batch[self.index:self.index+len(tokens)], tokens):
            raise ValueError('Teacher and student windows diverged')
        ref = None if self.text else self.target(tokens, self.index, False)
        self.index += len(tokens)
        pred = scores(student, tokens)
        return training_loss(pred, tokens, ref, self.text_share)


def train(root, states, size, method, train_tokens, val):
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('high')
    source = root/'base'
    base = read(source/'rate.verify.json')
    if (digest(source/'rate.safetensors') != base['decoded_sha256']
            or digest(source/'rate.zip') != base['zip_sha256']):
        raise ValueError('Changed child base')
    folder = root/f'{method}_{size}'
    folder.mkdir(parents=True, exist_ok=False)
    target = Targets(states, size, train_tokens, val, blend=method == 'blend')
    student = model()
    student.config._attn_implementation = 'eager'
    validation = [(x, target.target(x, 2*i, True)) for i, x in enumerate(val[:8].split(2))]
    config = SimpleNamespace(source=source, dir=folder, lr=.00015, reg=.05, interval=128, last=True)
    torch.manual_seed(17)
    generator = method != 'direct'
    readout = Readouts(RANKS[method], read_features(source/'spikes.bin') if generator else None)
    # The original sweep held the LR fixed. The renderer control changes
    # only the correction step size for the 4x rank model.
    readout.lr = .0006*(4/88)**.5 * (.5 if method == 'half_lr' else 1.)
    print('Training', size, method, flush=True)
    fit(config, 'rate', None, student, train_tokens.view(STEPS, 2, -1), validation, target.objective, readout)
    report = read(folder/'rate-train.json')
    if report['selected'] != STEPS or target.index != len(train_tokens):
        raise ValueError('Incomplete training')
    report.update(size=size, method=method, train_sha256=token_hash(train_tokens), seed=17,
                  selection='last_step', base_sha256=base['decoded_sha256'], targets_sha256=target.sha,
                  top_weight=TOP_WEIGHT, text_share=target.text_share, max_extra_mass=target.maximum)
    (folder/'training.json').write_text(json.dumps(report, indent=2)+'\n', newline='\n')


def pack(root, name, exe):
    folder = root/name
    source = root/'base'
    training = read(folder/'training.json')
    if training['base_sha256'] != digest(source/'rate.safetensors'):
        raise ValueError('Training base changed')
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        d = Path(scratch).resolve()
        for key in files(MODE):
            parent = folder if key in ('adapter.bin', 'rate-kl.bf16') else source
            shutil.copyfile(parent/key, d/key)
        subprocess.run([exe, 'recover', '--dir', d, '--mode', 'rate', '--distilled', '1', '--adapter', '1'],
                       check=True)
        verify_trial(d, source)
        bundle(d, MODE, exe.resolve(), deflate_layout=True)
        check_size(training['method'], (source/'rate.zip').stat().st_size, training['adapter_bytes'],
                   (d/(MODE+'.zip')).stat().st_size)
        for ext in ('.zip', '.verify.json'):
            (d/(MODE+ext)).replace(folder/(MODE+ext))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/donors'))
    p.add_argument('--states', type=Path, default=Path('out/donors'))
    p.add_argument('--base', type=Path, default=Path('out/generator/base/chat'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--sizes', nargs='+', choices=TRIALS, default=TRIALS)
    p.add_argument('--methods', nargs='+', choices=RANKS, default=['spike'])
    p.add_argument('--stage', choices=['all', 'prepare', 'train', 'pack'], default='all')
    args = p.parse_args()
    if args.stage in ('prepare', 'all'):
        prepare(args.dir, args.base, args.exe)
    if args.stage in ('train', 'all'):
        data = windows('train', STEPS*2)
        validation = windows('validation', 64, seed=287)
        for size in args.sizes:
            for method in args.methods:
                train(args.dir, args.states, size, method, data, validation)
                gc.collect()
                torch.cuda.empty_cache()
    if args.stage in ('pack', 'all'):
        for size in args.sizes:
            for method in args.methods:
                pack(args.dir, f'{method}_{size}', args.exe)
