"""Audit the archives, reconstructed weights, bit corrections and four disjoint text samples."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import zipfile

import numpy as np

from bundle import digest, files
from distill import corpus, starts


def read(path):
    return json.loads(path.read_text())


def archive(root, name, expected):
    info = read(root/(name+'.verify.json'))
    path = root/(name+'.zip')
    assert info['decoded_sha256']==expected==digest(root/(name+'.safetensors'))
    assert info['zip_bytes']==path.stat().st_size and info['zip_sha256']==digest(path)
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==files(name) and z.testzip() is None
        assert sum(z.getinfo(member).file_size for member in z.namelist())==info['payload_bytes']
    row = dict(mode=name, zip_bytes=info['zip_bytes'], payload_bytes=info['payload_bytes'],
               coded_bytes=0, overhead_bytes=0, branching_bits=0, wrong_bits=0, split_decisions=0)
    if name=='direct':
        with (root/'direct-packets.csv').open() as f:
            row['coded_bytes']=sum(int(r['exceptions']) for r in csv.DictReader(f))
    else:
        with (root/(name+'.nrn')).open('rb') as f:
            size,checksum=struct.unpack('<II',f.read(8))
            magic,cross=struct.unpack('<II',f.read(8))
            assert magic==0x31544942 and cross==(name=='bits')
            f.seek(8+size)
            while header:=f.read(12):
                length=struct.unpack('<III',header)[1]
                row['coded_bytes']+=length
                f.seek(length,1)
            assert f.tell()==(root/(name+'.nrn')).stat().st_size
        with (root/(name+'-stages.csv')).open() as f:
            stages=list(csv.DictReader(f))
        for key,column in [('branching_bits','decisions'),('wrong_bits','wrong'),
                           ('split_decisions','conditioned')]:
            row[key]=sum(int(stage[column]) for stage in stages)
        if name=='bits':
            errors=np.fromfile(root/'bits.errors',dtype='<u2')
            matrix=errors[errors!=65535]
            assert int(matrix.sum())==row['wrong_bits'] and matrix.max()<=2048
            assert sum(int(stage['positions']) for stage in stages)==matrix.size*2048
    row['overhead_bytes']=row['zip_bytes']-row['coded_bytes']
    return row


def statistics(counts):
    x=np.array(counts)
    # Whole windows retain the local dependence among token decisions.
    rng=np.random.default_rng(17)
    sample=np.concatenate([rng.choice(x,(250,len(x))).mean(axis=1) for _ in range(40)])
    interval=np.percentile(sample*(100/128),[2.5,97.5])
    return dict(positions=len(x)*128,matches=int(x.sum()),percent=float(x.mean()*100/128),
                window_bootstrap_95_percent=interval.tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir',type=Path,default=Path('out/hierarchy'))
    root=parser.parse_args().dir
    expected=digest(root/'targets.safetensors')
    rows=[archive(root,name,expected) for name in ('direct','local','bits')]
    with (root/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    ids=corpus('test')
    checks={}
    offsets=[]
    counts=[]
    for sample,n in [('held-out',64),('replication',256),('confirmation',256),('fresh',512)]:
        data=read(root/(sample+'.json'))
        result=data['modes']['bits']
        assert data['split']=='test' and n==data['windows']
        if sample=='held-out':
            offsets.extend(starts(ids,n).tolist())
        else:
            assert data['excluded_original_windows']==len(offsets)
            offsets.extend(data['offsets'])

        tokens=ids[np.array(offsets[-n:])[:,None]+np.arange(129)]
        assert hashlib.sha256(tokens.tobytes()).hexdigest()==data['input_sha256']
        previous=Path('out/neuron')/(sample+'.json')
        if previous.exists() and sample!='fresh':
            assert read(previous)['input_sha256']==data['input_sha256']
        counts.extend(result['matches_by_window'])
        entry=statistics(result['matches_by_window'])
        assert entry['matches']==result['agreement'] and entry['positions']==result['tokens']==128*n
        checks[sample]=dict(**entry,mean_kl=result['mean_kl'])
    assert np.diff(np.sort(offsets)).min()>=129
    pooled=statistics(counts)
    tuned=read(root/'targets-train.json')
    if tuned['selected']==0:
        assert (root/'targets-kl.bf16').read_bytes()==(root/'vectors.bf16').read_bytes()
    control=read(root/'rounding'/'fresh.json')
    assert control['input_sha256']==data['input_sha256']
    assert (root/'plan.bin').read_bytes()==(root/'rounding'/'plan.bin').read_bytes()
    responses=read(root/'replies.json')
    recovery=read(root/'recovery.json')['bits']
    final=rows[-1]
    summary=dict(passed=final['zip_bytes']<350_000_000 and all(v['percent']>=98 for v in checks.values()),
                 archive=final,decoded_sha256=expected,zip_savings_over_direct=rows[0]['zip_bytes']-final['zip_bytes'],
                 zip_savings_over_local=rows[1]['zip_bytes']-final['zip_bytes'],samples=checks,combined=pooled,
                 fresh_rounding_only=statistics(control['modes']['targets']['matches_by_window']),
                 vectors='original',exact_replies=responses['modes']['bits']['complete_exact'],
                 prompts=len(responses['prompts']),weight_audit=recovery['weights']['all'])
    print(json.dumps(summary,indent=2))
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
