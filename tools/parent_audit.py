"""Recount token decisions and inspect the five released experiment manifests."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from bundle import digest
from parent_pack import METHODS, location
from parent_vq import LIMIT, members
from transfer_report import test_data, read


def audit(root, source, candidates=None):
    if candidates is None:
        candidates = {m: (location(root, m), m) for m in METHODS}
    scores = read(root/'scores.json')
    tokens, _, hashes = test_data(source)
    if hashes != scores['input_sha256']:
        raise ValueError('Test data changed')
    actual = tokens[:, 1:].cpu().numpy()
    cache = root/'measurements'
    ref = np.load(cache/'large.npy')
    original = np.load(cache/'original.npy')
    replies = read(cache/'large.json')['replies']
    report = {}
    for name, model in scores['models'].items():
        info = model['checkpoint']
        data = read(cache/(name+'.json'))
        path = cache/(name+'.npy')
        picks = np.load(path)
        if (digest(path) != data['picks_sha256'] or picks.shape != actual.shape
                or data['stamp']['input_sha256'] != hashes
                or data['stamp']['decoded_sha256'] != info['decoded_sha256']):
            raise ValueError('Cache changed for '+name)
        totals = dict(positions=actual.size, correct=int((actual == picks).sum()),
                      parent_matches=int((ref == picks).sum()), small_matches=int((original == picks).sum()),
                      completed=sum(r[-1] == 151645 for r in data['replies']),
                      parent_exact=sum(r == y and r[-1] == 151645
                                       for r, y in zip(data['replies'], replies, strict=True)))
        for k, v in totals.items():
            expected = {'parent_matches': model['large']['matches'],
                        'small_matches': model['small']['matches']}.get(k, model.get(k))
            if v != expected:
                raise ValueError(f'Count differs for {name}/{k}')
        ids, counts = np.unique(picks, return_counts=True)
        report[name] = dict(**totals, distinct_tokens=len(ids), most_frequent_id=int(ids[counts.argmax()]),
                            most_frequent_count=int(counts.max()), picks_sha256=data['picks_sha256'])
        if name in candidates:
            checkpoint, mode = candidates[name]
            archive = checkpoint.with_suffix('.zip')
            if (digest(checkpoint) != info['decoded_sha256'] or digest(archive) != info['zip_sha256']
                    or not archive.stat().st_size == info['zip_bytes'] < LIMIT):
                raise ValueError('Checkpoint or size changed for '+name)
            with zipfile.ZipFile(archive) as z:
                if (sorted(z.namelist()) != sorted(members(mode)) or z.testzip() is not None
                        or any(i.compress_type != zipfile.ZIP_STORED for i in z.infolist())
                        or {i.filename: i.file_size for i in z.infolist()} != info['files']):
                    raise ValueError('Bad archive contents for '+name)
            if int(np.ceil(.98*actual.size))-totals['parent_matches'] != model['shortfall_98']:
                raise ValueError('Incorrect shortfall for '+name)
        print(name, totals, flush=True)
    if not set(candidates).issubset(report):
        raise ValueError('Missing model scores')
    (root/'audit.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('out/parent'))
    parser.add_argument('--source', type=Path, default=Path('out/rate'))
    args = parser.parse_args()
    audit(args.dir, args.source)
