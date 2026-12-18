"""Recover an augmented child ZIP and predict a next token without any teacher cache."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from safetensors.torch import load_file, safe_open
from tokenizers import Tokenizer
import torch

from bundle import digest, files
from donor_train import MODE
from dynamic import ARMS, picks
from dynamic_capture import capture
from render_probe import init

MEMBER = 'dynamic.safetensors'


def pack(source, path, extra):
    shutil.copyfile(source, path)
    with zipfile.ZipFile(path, 'a') as z:
        z.write(extra, MEMBER, compress_type=zipfile.ZIP_STORED)


def restore(path, exe):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(path) as z:
            if sorted(z.namelist()) != sorted(files(MODE)+[MEMBER]):
                raise ValueError('Unexpected dynamic bundle')
            z.extractall(root)
        subprocess.run([exe.resolve(), 'recover', '--dir', '.', '--mode', 'rate',
                        '--distilled', '1', '--adapter', '1'], cwd=root, check=True)
        child = root/(MODE+'.safetensors')
        with safe_open(root/MEMBER, framework='pt') as f:
            meta = f.metadata() or {}
        if (meta.get('version') != '1' or meta.get('arm') not in ARMS
                or meta.get('child') != digest(child)):
            raise ValueError('Readout and child differ')
        state = load_file(root/MEMBER, device='cuda')
        net = init(load_file(child, device='cuda'))
        return net, state, meta['arm']


@torch.no_grad()
def predict(net, state, arm, tokens):
    data = capture(net, tokens)
    return picks(data, net.lm_head.weight, state, arm)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--prompt', required=True, help='Raw prefix, 1 to 128 tokens')
    a = p.parse_args()
    torch.set_float32_matmul_precision('highest')
    tokenizer = Tokenizer.from_file('models/tokenizer.json')
    ids = tokenizer.encode(a.prompt).ids
    if not 1 <= len(ids) <= 128:
        p.error('Supply between 1 and 128 tokens')
    net, state, arm = restore(a.archive, a.exe)
    prediction = predict(net, state, arm, torch.tensor([ids], device='cuda'))
    winner = int(prediction[0, -1])
    print(arm, 'next token', winner, repr(tokenizer.decode([winner], skip_special_tokens=False)))
