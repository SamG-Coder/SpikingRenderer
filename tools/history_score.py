"""Package LRS1 children, decode in isolation, verify every weight, then score fixed prefixes."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import numpy as np
import torch
from safetensors.torch import load_file, safe_open
from transformers import Qwen2Config

from bundle import digest, files
from distill import windows
from donor_score import archive
from donor_stream import forward, blocks, measure, token_hash
from donor_train import MODE
from history_train import METHODS
from render_probe import validation_picks
from spike_update import verify_trial
from transfer_report import read, test_data


def pack(root, source, size, training):
    original = source/('spike_'+size)
    info = read(original/'measurement.json')['checkpoint']
    for name, key in [('rate-kl.bf16','vectors_sha256'), ('adapter.bin','adapter_sha256')]:
        if digest(root/name) != training[key]:
            raise ValueError('Parameters changed after training')
    path = root/(MODE+'.zip')
    with zipfile.ZipFile(path, 'w') as z:
        for k in files(MODE):
            folder = root if k in ('adapter.bin', 'rate-kl.bf16') else source/'base'
            z.write(folder/k, k, compress_type=zipfile.ZIP_DEFLATED if k == 'layout.bin' else zipfile.ZIP_STORED)
    with zipfile.ZipFile(path) as z:
        total = sum(i.file_size for i in z.infolist())
    if total != info['payload_bytes'] or path.stat().st_size != info['zip_bytes']:
        raise ValueError('Control and trained archive differ in size')
    return dict(mode=MODE, files=files(MODE), payload_bytes=total, zip_bytes=path.stat().st_size,
                zip_sha256=digest(path))


@torch.inference_mode()
def score(a, size, method, val, test, hashes, val_ref, ref):
    root = a.dir/size/method
    training = read(root/'training.json')
    inputs = training['inputs']
    if (inputs['size'] != size or training['method'] != method or
            digest(root.parent/'train.safetensors') != inputs['state_sha256']):
        raise ValueError('Unmatched training run')
    data = load_file(root.parent/'train.safetensors')
    train = data['tokens'].cuda()
    if token_hash(train) != inputs['train_sha256']:
        raise ValueError('Different training inputs')
    info = pack(root, a.children, size, training)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp).resolve()
        with zipfile.ZipFile(root/(MODE+'.zip')) as z:
            z.extractall(work)
        subprocess.run([a.exe.resolve(), 'recover', '--dir', '.', '--mode', 'rate', '--distilled', '1',
                        '--adapter', '1'], cwd=work, check=True)
        verify_trial(work, a.children/'base')
        decoded = work/(MODE+'.safetensors')
        info['decoded_sha256'] = digest(decoded)
        (root/(MODE+'.verify.json')).write_text(json.dumps(info, indent=2)+'\n', newline='\n')
        archive(root)
        cfg = Qwen2Config.from_json_file('models/config.json')
        with safe_open(decoded, framework='pt') as f:
            tokens = torch.cat([val, test, train])
            states, head, _ = forward(cfg, blocks(cfg, [f]), tokens, 0)
            v, t, s = states.split([len(val),len(test),len(train)])
            picks, stats = measure(t, head, test)
            val_picks, _ = measure(v, head, val)
            seen, _ = measure(s, head, train)
    np.save(root/'test.npy', picks)
    np.save(root/'seen.npy', seen)
    result = dict(method=method, checkpoint=info, input_sha256=hashes, val_sha256=token_hash(val),
                  picks_sha256=digest(root/'test.npy'), seen_sha256=digest(root/'seen.npy'),
                  val_matches=int((val_picks == val_ref).sum()), matches=int((picks == ref).sum()),
                  correct=int((picks == test[:,1:].cpu().numpy()).sum()),
                  seen_matches=int((seen == data['ids'][...,0].numpy()).sum()), **stats)
    (root/'measurement.json').write_text(json.dumps(result, indent=2)+'\n', newline='\n')
    print('Scored', size, method, result['seen_matches'], result['val_matches'], result['matches'],
          result['correct'], flush=True)


def run(a):
    torch.set_float32_matmul_precision('highest')
    test, _, hashes = test_data(a.source)
    val = windows('validation', 64, seed=287)
    for size in a.sizes:
        state = a.states/size
        meta = read(state/'reference.json')
        if meta['input_sha256'] != hashes or digest(state/'test.npy') != meta['picks_sha256']:
            raise ValueError('Changed donor test reference')
        val_ref = validation_picks(state, val).cpu().numpy()
        ref = np.load(state/'test.npy')
        torch.cuda.empty_cache()
        for method in a.methods:
            score(a, size, method, val, test, hashes, val_ref, ref)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/history'))
    p.add_argument('--children', type=Path, default=Path('out/donors'))
    p.add_argument('--states', type=Path, default=Path('out/donors'))
    p.add_argument('--exe', type=Path, default=Path('build/SpikingRenderer.exe'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--sizes', nargs='+', choices=['14','32'], default=['32','14'])
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    run(p.parse_args())
