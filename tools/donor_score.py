"""Independently recover the small ZIPs and score identical prefixes and layer probes."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import numpy as np
from safetensors.torch import safe_open
from tokenizers import Tokenizer
import torch
from transformers import Qwen2Config

from bundle import digest, files
from distill import model, restore, windows
from donor_stream import blocks, forward, measure, token_hash
from donor_train import LIMIT, MODE, TRIALS
from replies import generate, PROMPTS
from transfer_report import read, test_data

CHILDREN = ['base', *['spike_'+s for s in TRIALS], 'direct_14', 'direct_32', 'wide_14', 'wide_32']


BLENDS = ['blend_14', 'blend_32']
RENDER_CONTROLS = ['half_lr_14', 'half_lr_32']


def archive(folder):
    mode = 'rate' if folder.name == 'base' else MODE
    path = folder/(mode+'.zip')
    info = read(folder/(mode+'.verify.json'))
    if (digest(path) != info['zip_sha256'] or path.stat().st_size != info['zip_bytes']
            or (not folder.name.startswith(('wide_', 'half_lr_')) and info['zip_bytes'] >= LIMIT)
            or info['mode'] != mode):
        raise ValueError('Changed archive '+str(path))
    with zipfile.ZipFile(path) as z:
        if (sorted(z.namelist()) != sorted(files(mode)) or z.testzip() is not None
                or sum(i.file_size for i in z.infolist()) != info['payload_bytes']
                or any(i.compress_type != (zipfile.ZIP_DEFLATED if i.filename == 'layout.bin'
                                          else zipfile.ZIP_STORED) for i in z.infolist())):
            raise ValueError('Unexpected archive members')
    return path, info


@torch.inference_mode()
def evaluate(folder, exe, val, test, hashes):
    path, info = archive(folder)
    torch.set_float32_matmul_precision('highest')
    mode = info['mode']
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        scratch = Path(tmp).resolve()
        with zipfile.ZipFile(path) as z:
            z.extractall(scratch)
        command = [exe.resolve(), 'recover', '--dir', '.', '--mode', 'rate']
        if mode == MODE:
            command.extend(['--distilled', '1', '--adapter', '1'])
        subprocess.run(command, cwd=scratch, check=True)
        decoded = scratch/(mode+'.safetensors')
        if digest(decoded) != info['decoded_sha256']:
            raise ValueError('Native recovery hash differs')
        cfg = Qwen2Config.from_json_file('models/config.json')
        with safe_open(decoded, framework='pt') as f:
            tokens = torch.cat([val, test])
            states, head, grams = forward(cfg, blocks(cfg, [f]), tokens, 0)
            picks, stats = measure(states[len(val):], head, test)
            np.save(folder/'test.npy', picks)
            np.save(folder/'grams.npy', grams.cpu().numpy())
            del states, head, grams
        torch.cuda.empty_cache()
        # Chat termination is a separate check, following the earlier FP32 protocol.
        net = model()
        restore(net, decoded)
        replies = generate(net, Tokenizer.from_file('models/tokenizer.json'), 256)
        finished = [r[-1] == net.config.eos_token_id for r in replies]
        (folder/'replies.json').write_text(json.dumps(replies)+'\n')
    result = dict(checkpoint=info, input_sha256=hashes, val_sha256=token_hash(val),
                  picks_sha256=digest(folder/'test.npy'), grams_sha256=digest(folder/'grams.npy'),
                  replies_sha256=digest(folder/'replies.json'), chat_prompts=len(PROMPTS), completed=sum(finished),
                  **stats)
    (folder/'measurement.json').write_text(json.dumps(result, indent=2)+'\n', newline='\n')
    print('Scored', folder.name, stats, 'completed', sum(finished), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/donors'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--names', nargs='+', choices=CHILDREN+BLENDS+RENDER_CONTROLS, default=CHILDREN)
    a = p.parse_args()
    test, _, hashes = test_data(a.source)
    val = windows('validation', 64, seed=287)
    for name in a.names:
        evaluate(a.dir/name, a.exe, val, test, hashes)
        torch.cuda.empty_cache()
