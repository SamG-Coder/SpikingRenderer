"""Protect the two Qwen chat markers in the chosen base without changing the learned updates."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np
from tokenizers import Tokenizer

from bundle import bundle, digest, files
from distill import ORIGINAL
from family_report import evaluate
from generator import LIMIT, read
from transfer import DONOR
from transfer_report import effect


def marker_rows(path, ids):
    with path.open('rb') as f:
        layout = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
        t = layout['model.embed_tokens.weight']
        start = f.tell()+t['data_offsets'][0]
        rows, width = t['shape']
        if t['dtype'] != 'BF16' or any(i is None or not 0 <= i < rows for i in ids):
            raise ValueError('Invalid embedding or marker IDs')
        result = {}
        for i in ids:
            offset = start+2*i*width
            f.seek(offset)
            data = f.read(2*width)
            if len(data) != 2*width:
                raise ValueError('Short embedding row')
            result[i] = (offset, data)
        return result


def protect(source, destination, original):
    rows = marker_rows(source, original)
    shutil.copyfile(source, destination)
    with destination.open('r+b') as f:
        for i, (_, data) in original.items():
            if len(data) != len(rows[i][1]):
                raise ValueError('Embedding dimensions differ')
            f.seek(rows[i][0])
            f.write(data)


def prepare(root, exe, markers):
    src = root/'base'/'small'
    if digest(src/'rate.safetensors') != read(src/'rate.verify.json')['decoded_sha256']:
        raise ValueError('Changed base model')
    folder = root/'base'/'chat'
    folder.mkdir(exist_ok=False)
    for name in ('plan.bin', 'network.bin'):
        shutil.copyfile(src/name, folder/name)
    target = folder/'targets.safetensors'
    protect(src/'rate.safetensors', target, markers)
    subprocess.run([exe, 'rate', '--dir', folder, '--network', folder/'network.bin',
                    '--targets', target, '--color', 'tensor'], check=True)


def pack(root, exe, markers, name, dest):
    folder = root/dest
    folder.mkdir(exist_ok=False)
    base = root/'base'/'chat'
    trial = root/name
    mode = 'rate-kl-adapter'
    for member in files(mode):
        src = trial if member in ('adapter.bin', 'rate-kl.bf16') else base
        shutil.copyfile(src/member, folder/member)
    # Construct the expected result by modifying exactly two rows of the
    # verified student. bundle() must reproduce it from the new ZIP alone.
    checkpoint = mode+'.safetensors'
    if digest(trial/checkpoint) != read(trial/(mode+'.verify.json'))['decoded_sha256']:
        raise ValueError('Changed student checkpoint')
    protect(trial/checkpoint, folder/checkpoint, markers)
    bundle(folder.resolve(), mode, exe.resolve(), deflate_layout=True)
    if (folder/(mode+'.zip')).stat().st_size >= LIMIT:
        raise ValueError('Exceeded the archive cap')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/generator'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--stage', choices=['all', 'prepare', 'pack', 'score'], default='all')
    args = p.parse_args()
    root = args.dir
    tok = Tokenizer.from_file('models/tokenizer.json')
    ids = {k: tok.token_to_id(k) for k in ('<|im_start|>', '<|im_end|>')}
    markers = marker_rows(ORIGINAL, ids.values())
    pairs = [('spike_small_640_top', 'spike_chat'), ('direct_small_640_top', 'direct_chat')]
    if (root/'direct_small_640_top_last/rate-kl-adapter.verify.json').is_file():
        pairs.append(('direct_small_640_top_last', 'direct_last_chat'))
    if args.stage in ('all', 'prepare'):
        prepare(root, args.exe, markers)
    if args.stage in ('all', 'pack'):
        for name, dest in pairs:
            pack(root, args.exe, markers, name, dest)
    if args.stage not in ('all', 'score'):
        return
    paths = dict(large=DONOR/'model.safetensors', original=ORIGINAL)
    for pair in pairs:
        for key in pair:
            paths[key] = root/key/'rate-kl-adapter.safetensors'
    report, picks, truth = evaluate(paths, root, args.source, reuse=True)
    report['marker_ids'] = ids
    report['unprotected_nonzero'] = {}
    for key in ('tiny', 'small', 'medium', 'large'):
        rows = marker_rows(root/'base'/key/'rate.safetensors', ids.values())
        report['unprotected_nonzero'][key] = {token: int(np.count_nonzero(
            np.frombuffer(rows[i][1], '<u2') & 0x7fff)) for token, i in ids.items()}
    report['changes'] = {}
    for name, dest in pairs:
        for member in ('adapter.bin', 'rate-kl.bf16', 'network.bin', 'layout.bin', 'seed.txt'):
            if digest(root/name/member) != digest(root/dest/member):
                raise ValueError('Unrelated member changed')
        with zipfile.ZipFile(root/dest/'rate-kl-adapter.zip') as z:
            layout = z.getinfo('layout.bin')
            saved = layout.file_size-layout.compress_size
        prior = report['models'][name]['checkpoint']
        info = report['models'][dest]['checkpoint']
        cost = info['payload_bytes']-prior['payload_bytes']
        if info['zip_bytes'] >= LIMIT or info['zip_bytes']-prior['zip_bytes'] != cost-saved:
            raise ValueError('Bad protected archive size')
        report['changes'][dest] = dict(control=name, marker_cost=cost, layout_saving=saved,
                                       top_tokens_changed=int((picks[dest] != picks[name]).sum()))
    report['contrasts'] = {}
    controls = [(dest, 'spike_chat') for _, dest in pairs if dest.startswith('direct')]
    for control, name in pairs+controls:
        report['contrasts'][name+'_vs_'+control] = {
            key: effect(picks[name], picks[control], ref)
            for key, ref in [('agreement', picks['large']), ('accuracy', truth)]}
    (root/'chat.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
