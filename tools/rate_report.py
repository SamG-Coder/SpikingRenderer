"""Verify all rate archives, sample offsets, per-window counts, and byte savings."""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np

from bundle import digest, files
from distill import corpus, starts
from hierarchy_report import statistics
from probe import replication


def read(path):
    return json.loads(path.read_text())


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(folder,mode):
    manifest=read(folder/(mode+'.verify.json'))
    archive=folder/(mode+'.zip')
    assert manifest['zip_bytes']==archive.stat().st_size
    assert manifest['zip_sha256']==digest(archive)
    assert manifest['decoded_sha256']==digest(folder/(mode+'.safetensors'))
    with zipfile.ZipFile(archive) as z:
        assert z.namelist()==files(mode) and z.testzip() is None
        assert sum(x.file_size for x in z.infolist())==manifest['payload_bytes']
    return manifest


def check_fit(folder):
    trials=records(folder/'learning.csv')
    losses=[int(t['bytes']) for t in trials]
    assert len(losses)==11
    assert [int(t['best_bytes']) for t in trials]==np.minimum.accumulate(losses).tolist()
    links=records(folder/'matches.csv')
    count=sum(int(m['kept']) for m in links)
    stages=records(folder/'rate-stages.csv')
    decisions=sum(int(t['decisions']) for t in stages)
    wrong=sum(int(t['wrong']) for t in stages)
    errors=np.fromfile(folder/'rate.errors',dtype='<u2')
    matrix=errors[errors!=65535]
    assert int(matrix.sum())==wrong and matrix.max()<=2048
    assert sum(int(t['positions']) for t in stages)==matrix.size*2048
    return dict(first_bytes=losses[0],min_bytes=min(losses),best=trials[losses.index(min(losses))],
                matched_rows=count,reassigned_rows=sum(int(m['non_identity']) for m in links),
                route_bytes=sum(int(m['route_bytes']) for m in links),
                decisions=decisions,wrong=wrong)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/rate'))
    root=p.parse_args().dir
    reports={}
    for k in ['direct','baseline/bits','bits','tuned','rate','rate-kl','quality/rate']:
        path=root/k
        reports[k]=verify(path.parent,path.name)
    assert all(reports[k]['decoded_sha256']==reports['rate']['decoded_sha256']
               for k in ('direct','baseline/bits','bits','tuned'))
    assert digest(root/'targets.safetensors')==reports['rate']['decoded_sha256']
    assert digest(root/'quality/targets.safetensors')==reports['quality/rate']['decoded_sha256']
    fit=check_fit(root)
    quality=check_fit(root/'quality')
    assert fit['min_bytes']==(root/'tuned.nrn').stat().st_size
    legacy=read(root/'legacy.json')
    groups=['held-out','replication','confirmation','fresh','reserved']
    offsets=starts(corpus('test'),64).tolist()
    for group in groups[1:]:
        n=512 if group=='fresh' else 256
        _,sample=replication(n,confirmation=group=='confirmation',fresh=group=='fresh',reserved=group=='reserved')
        if group in ('fresh','reserved'):
            data=read(root/(group+'.json'))
            assert data['offsets']==sample and data['excluded_original_windows']==len(offsets)
        offsets.extend(sample)
    assert np.diff(np.sort(offsets)).min()>=129
    sizes={k:r['zip_bytes'] for k,r in reports.items()}
    checks={}
    for name in ('rate','rate-kl','quality/rate'):
        folder=(root/name).parent
        suffix='-kl' if name.endswith('-kl') else ''
        counts=[]
        by_group={}
        for group in groups:
            if group in legacy:
                entry=legacy[group]['modes'][name]
            else:
                data=read(folder/(group+suffix+'.json'))
                assert data['input_sha256']==read(root/(group+'.json'))['input_sha256']
                entry=data['modes'][Path(name).name]
            window=entry['matches_by_window']
            assert sum(window)==entry['agreement'] and len(window)*128==entry['tokens']
            counts.extend(window)
            by_group[group]=statistics(window)
        assert len(counts)==len(offsets)
        combined=statistics(counts)
        checks[name]=dict(zip_bytes=sizes[name],combined=combined,by_group=by_group,
                          original_1088_windows=statistics(counts[:1088]),
                          passed=sizes[name]<300_000_000 and combined['percent']>=98)
        if name!='rate-kl':
            replies=read(folder/'replies.json')
            checks[name].update(exact_replies=replies['modes']['rate']['complete_exact'],
                                prompts=len(replies['prompts']))
        print(name,sizes[name],combined)
    result=dict(passed=any(x['passed'] for x in checks.values()),checks=checks,
                bytes=sizes,fit=fit,quality_fit=quality,
                savings_over_direct=sizes['direct']-sizes['rate'],
                savings_over_previous_codec=sizes['baseline/bits']-sizes['rate'],
                tuning_savings=sizes['bits']-sizes['tuned'],
                link_savings=sizes['tuned']-sizes['rate'])
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
