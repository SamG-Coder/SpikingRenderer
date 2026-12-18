"""Size, weight and paired behavioral comparisons across the two text samples."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bundle import files


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=Path, default=Path('out/adaptive'))
    root = parser.parse_args().dir
    old = Path('out/dual')
    first = read(root/'held-out.json')
    before = read(old/'combined.json')
    assert first['input_sha256']==before['input_sha256']
    assert first['modes']['original']==before['modes']['original']
    first['modes'].update(before['modes'])
    second = read(root/'replication.json')
    assert second['input_sha256']!=first['input_sha256']
    assert second['excluded_original_windows']==first['windows']
    modes = ['pair8-kl','flat8-kl'] + [f'{name}{rate}-kl' for rate in (7,8,9) for name in ('spatial','scalar')]
    weights = read(root/'recovery.json')
    replies = read(root/'replies.json')
    old_weights = read(old/'distilled.json')
    old_replies = read(old/'replies.json')
    assert replies['prompts']==old_replies['prompts'] and replies['limit']==old_replies['limit']
    rows = []
    for mode in modes:
        base = mode.removesuffix('-kl')
        new = mode in weights
        selected = read(root/(base+'-train.json'))['selected'] if new else None
        bundle_name = base if selected==0 else mode
        if selected==0:
            assert (root/'vectors.bf16').read_bytes()==(root/(mode+'.bf16')).read_bytes()
        path = root if new else old
        payload = sum((path/name).stat().st_size for name in files(bundle_name))
        stats = (weights if new else old_weights)[mode]['weights']
        replies_for_mode = (replies if new else old_replies)['modes'][mode]
        index_bytes = ''
        if new:
            with (path/(base+'-cells.csv')).open() as f:
                index_bytes = sum(int(row['index_bytes']) for row in csv.DictReader(f))
        row = dict(mode=bundle_name,bytes=payload,bpw=payload*8/stats['all']['values'],
                   index_bytes=index_bytes,identical=stats['all']['exact_fraction'],
                   matrix_relative_error=stats['matrix']['relative_l2'],
                   exact_generations=replies_for_mode['exact'],complete_exact=replies_for_mode['complete_exact'])
        for report in [first,second]:
            s=report['modes'][mode]
            assert s['tokens']==128*report['windows'] and sum(s['matches_by_window'])==s['agreement']
            row.update({f"{k}_{s['tokens']}":s[k] for k in ['agreement','percent','mean_kl','correct','nll']})
        rows.append(row)
        print(f"{bundle_name:12} {payload/1e6:7.2f} MB  {row['bpw']:.3f} bpw  "
              f"{row['percent_8192']:.3f}%  {row['percent_32768']:.3f}%  {row['exact_generations']}/24")
    with (root/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    comparisons=[]
    for sample in [first,second]:
        n=sample['windows']
        draws=np.random.default_rng(17).integers(n,size=(10000,n))
        for rate in [7,8,9]:
            a=f'spatial{rate}-kl'
            for b in [f'scalar{rate}-kl','flat8-kl','pair8-kl']:
                delta=np.subtract(sample['modes'][a]['matches_by_window'],sample['modes'][b]['matches_by_window'])
                factor=100/(128*n)
                lo,hi=np.percentile(delta[draws].sum(axis=1)*factor,[2.5,97.5])
                comparisons.append(dict(windows=n,first=a,second=b,difference_pp=float(delta.sum()*factor),
                                        bootstrap_95_pp=[float(lo),float(hi)]))
                if n==256:
                    print(f'{a} minus {b}   {delta.sum()*factor:.3f} pp   [{lo:.3f}, {hi:.3f}]')
    (root/'intervals.json').write_text(json.dumps(comparisons,indent=2)+'\n')


if __name__=='__main__':
    main()
