"""Combine matched probe runs, check sample identity, and count actual recovery bytes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bundle import files


def load(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('out/dual'))
    p.add_argument('--probes', nargs='+')
    args = p.parse_args()
    root = args.dir
    names = args.probes or ['held-out.json']
    if args.probes is None and (root/'held-out-extra.json').exists():
        names.append('held-out-extra.json')
    probes = [load(root / name) for name in names]
    scores = {}
    for probe in probes:
        if any(probe[k] != probes[0][k] for k in ('split','windows','input_sha256')):
            raise ValueError('Test inputs differ')
        for name, result in probe['modes'].items():
            if name in scores and scores[name] != result:
                raise ValueError(f'Conflicting scores for {name}')
            if sum(result['matches_by_window']) != result['agreement']:
                raise ValueError(f'Inconsistent window counts for {name}')
            scores[name] = result
    raw = load(root/'recovery.json')
    tuned = load(root/'distilled.json')
    if raw['probe_sha256'] != tuned['probe_sha256']:
        raise ValueError('Inconsistent short probes')
    table = []
    modes = ['dual'] + [f'{kind}{bits}' for bits in range(4,9) for kind in ('pair','flat')]
    for base in modes:
        for mode in ([base] if base=='dual' else [base, base+'-kl']):
            stats = (raw if mode==base else tuned)[mode]
            weights = stats['weights']['all']
            size = sum((root/name).stat().st_size for name in files(mode))
            score = scores[mode]
            table.append(dict(mode=mode, payload_bytes=size, bits_per_weight=8*size/weights['values'],
                              exact_bf16=weights['exact'], values=weights['values'],
                              matrix_relative_l2=stats['weights']['matrix']['relative_l2'],
                              short_agreement=stats['behavior']['agreement'],
                              **{k:v for k,v in score.items() if k!='matches_by_window'}))
    with (root/'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    # Resample whole windows jointly to preserve local correlations and matched inputs.
    n = probes[0]['windows']
    draws = np.random.default_rng(17).integers(n, size=(10000,n))
    comparisons = []
    for bits in range(4,9):
        for a,b in [(f'flat{bits}-kl',f'pair{bits}-kl'), (f'pair{bits}-kl',f'pair{bits}')]:
            delta = np.subtract(scores[a]['matches_by_window'],scores[b]['matches_by_window'])
            factor = 100/scores[a]['tokens']
            lo,hi = np.percentile(delta[draws].sum(axis=1)*factor,[2.5,97.5])
            summary = dict(first=a, second=b, difference_pp=float(delta.sum()*factor),
                           bootstrap_95_pp=[float(lo),float(hi)])
            comparisons.append(summary)
            print(f'{a} minus {b}   {delta.sum()*factor:.3f} pp   [{lo:.3f}, {hi:.3f}]')
    output = {**probes[0], 'modes':scores, 'paired_comparisons':comparisons}
    (root/'combined.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    main()
