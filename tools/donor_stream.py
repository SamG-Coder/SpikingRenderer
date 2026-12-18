"""Run pinned, full Qwen2.5 donors one block at a time on the same token windows."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from safetensors.torch import safe_open, save_file
import torch
from torch.nn import functional as F
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding

from bundle import digest
from distill import ORIGINAL, windows
from transfer import DONOR, HASH
from transfer_report import read, test_data

MANIFEST = read(Path(__file__).with_name('donors.json'))
SMALL = 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
CONTROLS = {'0.5': (ORIGINAL, SMALL), '1.5': (DONOR/'model.safetensors', HASH)}
CONFIGS = {'0.5': '18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45',
           '1.5': '98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670'}
TOKENIZER = 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
WIDTH = 151936
STEPS = 640


def token_hash(x):
    return hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()


def obtain(folder, size, name, wait):
    path = folder/name
    if not path.exists() and wait:
        end = time.monotonic()+wait
        while time.monotonic() < end and not path.exists():
            time.sleep(2)
        if not path.exists():
            raise TimeoutError('Waiting for '+name)
    if not path.exists():
        revision = MANIFEST[size]['revision']
        url = f'https://huggingface.co/Qwen/Qwen2.5-{size}B-Instruct/resolve/{revision}/{name}'
        tmp = folder/(name+'.part')
        subprocess.run(['curl', '--location', '--retry', '5', '--fail', '--show-error',
                        '--silent', '--output', tmp, url], check=True)
        tmp.replace(path)
    return path


def metadata(folder, size, wait):
    if digest(Path('models/tokenizer.json')) != TOKENIZER:
        raise ValueError('Child tokenizer differs')
    if size in CONTROLS:
        path, _ = CONTROLS[size]
        if digest(path.parent/'config.json') != CONFIGS[size] or digest(path.parent/'tokenizer.json') != TOKENIZER:
            raise ValueError('Unexpected control metadata')
        return path.parent/'config.json', None
    folder.mkdir(exist_ok=True, parents=True)
    for name, expected in MANIFEST[size]['metadata'].items():
        path = obtain(folder, size, name, wait)
        raw = path.read_bytes()
        if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest() != expected:
            raise ValueError('Metadata mismatch for '+name)
    if digest(folder/'tokenizer.json') != digest(Path('models/tokenizer.json')):
        raise ValueError('Tokenizer differs from the child')
    index = read(folder/'model.safetensors.index.json')['weight_map']
    if set(index.values()) != set(MANIFEST[size]['weights']):
        raise ValueError('Donor shard index differs')
    return folder/'config.json', index


def stream(folder, size, index, wait, consume):
    """Yield one open shard at a time. Layers crossing a file boundary stay on GPU."""
    if index is None:
        path, checksum = CONTROLS[size]
        sources = {path.name: checksum}
    else:
        sources = MANIFEST[size]['weights']
    for name, expected in sources.items():
        if index is not None:
            path = obtain(folder, size, name, wait)
        if digest(path) != expected:
            raise ValueError('Incorrect weights for '+name)
        print('Verified', size, name, flush=True)
        with safe_open(path, framework='pt') as file:
            if index is not None and set(file.keys()) != {k for k, v in index.items() if v == name}:
                raise ValueError('Shard map mismatch')
            yield file
        del file
        if consume and index is not None:
            if path.is_symlink() or path.resolve().parent != folder.resolve():
                raise ValueError('Expected regular scratch shard')
            path.unlink()
            torch.cuda.empty_cache()


def kernel(states):
    # Linear CKA on identical validation tokens, independent of hidden width.
    # Center the Gram matrix and normalize its Frobenius norm.
    x = states.flatten(0, 1).float()
    x = x-x.mean(0)
    gram = x@x.T
    return gram/gram.norm().clamp_min(1.e-12)


def required(config):
    yield ['model.embed_tokens.weight']
    for i in range(config.num_hidden_layers):
        with torch.device('meta'):
            layer = Qwen2DecoderLayer(config, i)
        yield [f'model.layers.{i}.'+k for k in layer.state_dict()]
    yield ['model.norm.weight']+([] if config.tie_word_embeddings else ['lm_head.weight'])


def blocks(config, shards, device='cuda'):
    """Resolve split layers in tensor order without holding whole shards in RAM."""
    wanted = iter(required(config))
    keys = next(wanted)
    pending = {}
    for shard in shards:
        available = set(shard.keys())
        while keys:
            for key in keys:
                if key in available:
                    tensor = shard.get_tensor(key)
                    if tensor.dtype != torch.bfloat16 or key in pending:
                        raise ValueError('Unexpected tensor '+key)
                    pending[key] = tensor.to(device)
                    del tensor
                    available.remove(key)
            if len(pending) != len(keys):
                break
            yield pending
            pending = {}
            keys = next(wanted, None)
        del shard
        if available:
            raise ValueError('Out-of-order donor tensors '+str(sorted(available)[:3]))
    if keys or pending:
        raise ValueError('Incomplete donor')


@torch.inference_mode()
def forward(config, tensors, tokens, val_start, batch=32):
    if config.use_sliding_window or config.vocab_size < WIDTH:
        raise ValueError('Unsupported donor configuration')
    config._attn_implementation = 'sdpa'
    embedding = next(tensors)['model.embed_tokens.weight']
    x = F.embedding(tokens[:, :-1], embedding)
    if not config.tie_word_embeddings:
        del embedding
    positions = torch.arange(128, device=x.device)[None, :]
    rotary = Qwen2RotaryEmbedding(config, device=x.device)(x, positions)
    grams = []
    for i in range(config.num_hidden_layers):
        state = {name.split('.', 3)[3]: w for name, w in next(tensors).items()}
        with torch.device('meta'):
            layer = Qwen2DecoderLayer(config, i)
        layer.load_state_dict(state, assign=True)
        layer.eval()
        for part in x.split(batch):
            part.copy_(layer(part, position_embeddings=rotary))
        grams.append(kernel(x[val_start:val_start+2]))
        del state, layer
        if (i+1)%4 == 0:
            torch.cuda.synchronize()
            print('Block', i+1, '/', config.num_hidden_layers, flush=True)
    final = next(tensors)
    if next(tensors, None) is not None:
        raise ValueError('Excess tensor blocks')
    norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    norm.load_state_dict({'weight': final['model.norm.weight']}, assign=True)
    for part in x.split(batch):
        part.copy_(norm(part))
    head = embedding if config.tie_word_embeddings else final['lm_head.weight']
    return x, head, torch.stack(grams)


def project(states, head):
    # Keep the wide BF16 head resident. Upcast one tile at a time for the FP32 product.
    if head.shape[0] == WIDTH:
        return F.linear(states, head.float())
    return torch.cat([F.linear(states, part.float()) for part in head.split(16384)], -1)


@torch.inference_mode()
def measure(states, head, tokens):
    choices = []
    loss = torch.zeros((), device='cuda', dtype=torch.float64)
    tail = 0.
    for x, y in zip(states.split(4), tokens.split(4), strict=True):
        logits = project(x.float(), head)
        scores = logits.log_softmax(-1)
        loss -= scores.gather(-1, y[:, 1:, None]).double().sum()
        choices.append(logits.argmax(-1))
        if head.shape[0] > WIDTH:
            tail = max(tail, float(scores[..., WIDTH:].exp().sum(-1).max()))
        del logits, scores
    picks = torch.cat(choices)
    nll = float(loss)/picks.numel()
    if not math.isfinite(nll):
        raise ValueError('Nonfinite donor NLL')
    return picks.cpu().numpy(), dict(nll=nll, max_extra_mass=tail, extra_picks=int((picks >= WIDTH).sum()))


@torch.inference_mode()
def run(args, size):
    root, cache = args.dir/size, args.cache/size
    root.mkdir(parents=True, exist_ok=True)
    if (root/'reference.json').exists():
        raise FileExistsError('Reference already exists for '+size)
    torch.set_float32_matmul_precision('highest')
    config_path, index = metadata(cache, size, args.wait)
    config = Qwen2Config.from_json_file(str(config_path))
    train = windows('train', STEPS*2)
    val = windows('validation', 64, seed=287)
    test, _, hashes = test_data(args.source)
    tokens = torch.cat([train, val, test])
    count = len(train)+len(val)
    shards = stream(cache, size, index, args.wait, args.consume)
    x, head, grams = forward(config, blocks(config, shards), tokens, len(train))
    if head.shape != (config.vocab_size, config.hidden_size):
        raise ValueError('Invalid head')
    print('Scoring', size, flush=True)
    picks, stats = measure(x[count:], head, test)
    np.save(root/'test.npy', picks)
    np.save(root/'grams.npy', grams.cpu().numpy())
    # Save no test states. The only supervision is from the train split.
    path = root/'targets.safetensors'
    save_file({'train': x[:len(train)].cpu(), 'val': x[len(train):count].cpu(), 'head': head.cpu()}, path)
    meta = dict(size=size, source=MANIFEST[size]['revision'] if index else CONTROLS[size][1],
                input_sha256=hashes, train_sha256=token_hash(train), val_sha256=token_hash(val),
                train_positions=train.shape[0]*128, validation_positions=val.shape[0]*128,
                steps=STEPS, depth=config.num_hidden_layers, width=config.hidden_size, vocab=config.vocab_size,
                targets_sha256=digest(path), picks_sha256=digest(root/'test.npy'),
                grams_sha256=digest(root/'grams.npy'), **stats)
    (root/'reference.json').write_text(json.dumps(meta, indent=2)+'\n', newline='\n')
    print('Finished', size, stats, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/donors'))
    p.add_argument('--cache', type=Path, default=Path('out/donors/cache'))
    p.add_argument('--source', type=Path, default=Path('out/rate'))
    p.add_argument('--sizes', nargs='+', required=True, choices=[*CONTROLS, *MANIFEST])
    p.add_argument('--wait', type=int, default=0, help='Seconds to wait per file supplied by an external download')
    p.add_argument('--consume', action='store_true', help='Remove each verified 14B/32B shard after use in a scratch cache')
    a = p.parse_args()
    for size in a.sizes:
        run(a, size)
        torch.cuda.empty_cache()
