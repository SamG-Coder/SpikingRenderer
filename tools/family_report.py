"""Evaluate decoded family models, including independent 1.5B and 0.5B controls."""
import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from bundle import digest
from distill import ORIGINAL, model, restore
from replies import generate, PROMPTS
from transfer import DONOR, teacher
from transfer_replies import matches
from transfer_report import compare, effect, read, score, test_data


def checkpoint(name, path):
    sha = digest(path)
    info = dict(decoded_sha256=sha)
    if name not in ('large', 'original'):
        info = read(path.with_suffix('.verify.json'))
        if (info['decoded_sha256'] != sha or info['zip_sha256'] != digest(path.with_suffix('.zip'))
                or info['zip_bytes'] != path.with_suffix('.zip').stat().st_size):
            raise ValueError(f'Unexpected checkpoint or ZIP for {name}')
    return info


@torch.inference_mode()
def evaluate(paths, root, source, reuse, *, parent_trials=()):
    torch.set_float32_matmul_precision('highest')
    tok = Tokenizer.from_file('models/tokenizer.json')
    eos = tok.token_to_id('<|im_end|>')
    tokens, groups, hashes = test_data(source)
    truth = tokens[:, 1:].cpu().numpy()
    cache = root/'measurements'
    cache.mkdir(exist_ok=True)
    report = dict(primary_reference='large', input_sha256=hashes, prompts=PROMPTS, limit=256, models={})
    picks, replies = {}, {}
    student, parent = None, None
    for name, path in paths.items():
        info = checkpoint(name, path)
        stamp = dict(decoded_sha256=info['decoded_sha256'], input_sha256=hashes, prompts=PROMPTS, limit=256)
        log, ids = cache/(name+'.json'), cache/(name+'.npy')
        if reuse and log.is_file() and ids.is_file() and read(log)['stamp'] == stamp:
            record = read(log)
            if record['picks_sha256'] != digest(ids):
                raise ValueError(f'Cache mismatch for {name}')
            picks[name], nll, replies[name] = np.load(ids), record['nll'], record['replies']
        else:
            if name in ('large', 'quantized_large') or name in parent_trials:
                student = None
                if parent is None or name == 'large':
                    parent = None
                    torch.cuda.empty_cache()
                    parent = teacher()
                net = parent
            else:
                parent = None
                # All small trials have the same architecture. Reload all
                # weights without repeatedly initializing 494M parameters.
                if student is None:
                    student = model()
                net = student
            if name != 'large':
                restore(net, path)
            picks[name], nll = score(net, tokens)
            replies[name] = generate(net, tok, 256)
            del net
            gc.collect()
            torch.cuda.empty_cache()
            np.save(ids, picks[name])
            record = dict(stamp=stamp, nll=nll, picks_sha256=digest(ids), replies=replies[name])
            log.write_text(json.dumps(record)+'\n')
        report['models'][name] = dict(checkpoint=info, nll=nll)
        print('Scored', name, nll, flush=True)
    for name, chosen in picks.items():
        info = report['models'][name]['checkpoint']
        nll = report['models'][name]['nll']
        seq = replies[name]
        result = dict(checkpoint=info, positions=truth.size, correct=int((chosen == truth).sum()),
                      accuracy_percent=float((chosen == truth).mean()*100), nll=nll, perplexity=math.exp(nll),
                      large=compare(chosen, picks['large'], groups), small=compare(chosen, picks['original'], groups),
                      parent_exact=matches(seq, replies['large'], eos),
                      small_exact=matches(seq, replies['original'], eos), completed=sum(s[-1] == eos for s in seq))
        report['models'][name] = result
        print(name, result['large']['percent'], result['small']['percent'], result['accuracy_percent'],
              result['perplexity'], result['parent_exact'], result['completed'], flush=True)
    return report, picks, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('out/family'))
    parser.add_argument('--source', type=Path, default=Path('out/rate'))
    parser.add_argument('--transfer', type=Path, default=Path('out/transfer'))
    parser.add_argument('--reuse', action='store_true', help='Reuse verified local choices for unchanged weights and inputs')
    parser.add_argument('--adapters', nargs='*', default=[])
    args = parser.parse_args()
    root = args.dir
    paths = dict(large=DONOR/'model.safetensors', original=ORIGINAL,
                 baseline=args.source/'rate.safetensors',
                 large_teacher=args.transfer/'donor/rate-kl.safetensors',
                 control=root/'control/rate-kl.safetensors', aligned=root/'aligned/rate-kl.safetensors',
                 quantized_large=root/'independent/large/rate.safetensors')
    for trial in args.adapters:
        if trial in paths or not trial.isidentifier():
            parser.error('Invalid adapter name')
        paths[trial] = root/trial/'rate-kl-adapter.safetensors'
    report, picks, truth = evaluate(paths, root, args.source, args.reuse)
    with np.load(args.transfer/'picks.npz') as prior:
        for key in ('large', 'original', 'baseline', 'large_teacher'):
            if not np.array_equal(picks[key], prior[key]):
                raise ValueError(f'{key} predictions differ from previous experiment')
    report['contrasts'] = {}
    contrasts = [('aligned', 'control'), ('quantized_large', 'large')]
    contrasts += [(trial, ref) for trial in args.adapters for ref in ('aligned', 'control')]
    contrasts += [(name, ref) for name in ('control', 'aligned', *args.adapters)
                  for ref in ('baseline', 'original', 'large_teacher')]
    if 'aligned_adapter' in paths and 'adapter' in paths:
        contrasts.append(('aligned_adapter', 'adapter'))
    if 'self_adapter' in paths and 'adapter' in paths:
        contrasts.append(('adapter', 'self_adapter'))
    for name, ref in contrasts:
        report['contrasts'][name+'_vs_'+ref] = {
            key: effect(picks[name], picks[ref], target) for key, target in [
                ('parent_agreement', picks['large']), ('accuracy', truth), ('small_agreement', picks['original'])]}
    (root/'scores.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
