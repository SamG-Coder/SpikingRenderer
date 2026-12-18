"""Audit full archive sizes, channel coverage, index hits and held-out agreement."""
import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np

from bundle import digest,files


def json_read(path):
    return json.loads(path.read_text())


def pack_stats(root,mode):
    with (root/(mode+'-packets.csv')).open() as f:
        packets=list(csv.DictReader(f))
    def total(field):
        return sum(int(p[field]) for p in packets)
    count,hits=total('weights'),total('hits')
    name=mode+'-kl'
    manifest=json_read(root/(name+'.verify.json'))
    size=sum((root/f).stat().st_size for f in files(name))
    assert size==manifest['payload_bytes']
    archive=root/(name+'.zip')
    assert digest(archive)==manifest['zip_sha256'] and manifest['zip_bytes']==archive.stat().st_size
    return dict(mode=mode,payload_bytes=size,zip_bytes=manifest['zip_bytes'],matrix_weights=count,
                correct_predictions=hits,non_predicted_indices=count-hits,hit_percent=100*hits/count,
                flag_bytes=total('flags'),index_bytes=total('exceptions'),
                overhead_bytes=size-total('flags')-total('exceptions'),decoded_sha256=manifest['decoded_sha256'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/neuron'))
    a=p.parse_args()
    root=a.dir
    rows=[pack_stats(root,m) for m in ('direct','neuron','static','pulse')]
    assert len({r['decoded_sha256'] for r in rows})==1
    assert digest(root/'pulse-kl.safetensors')==rows[-1]['decoded_sha256']
    with (root/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    cloud=np.fromfile(root/'pulse.hits',dtype=np.uint8)
    keep=cloud!=255
    assert int(keep.sum())*128==rows[-1]['matrix_weights']
    assert int(cloud[keep].sum())==rows[-1]['correct_predictions']
    with (root/'pulse.nrn').open('rb') as f:
        magic,kind,n,seed=struct.unpack('<4I',f.read(16))
        assert kind==4 and magic==0x314e524e
        gates=np.frombuffer(f.read(424),dtype='u1').reshape(8,53)
        by_gain=np.zeros(5,dtype=np.int64)
        for _ in range(n):
            r,c,g=struct.unpack('<III',f.read(12))
            a=np.frombuffer(f.read(r),dtype='i1')
            b=np.frombuffer(f.read(c),dtype='i1')
            f.seek(96+(r+1)//2,1)
            rr,nr=np.unique(a,return_counts=True)
            cc,nc=np.unique(b,return_counts=True)
            idx=gates[g,np.clip(rr[:,None]+cc,-28,24)+28]
            np.add.at(by_gain,idx,nr[:,None]*nc)
    assert by_gain.sum()==rows[-1]['matrix_weights']
    checks=[]
    for report in ['held-out.json','replication.json','confirmation.json']:
        data=json_read(root/report)
        result=data['modes']['pulse-kl' if report=='confirmation.json' else 'neuron-kl']
        if report=='confirmation.json':
            assert data['excluded_original_windows']==320
            old=json_read(root/'replication.json')['offsets']
            assert np.diff(np.sort(data['offsets']+old)).min()>=129
        prev=Path('out/adaptive')/report
        if prev.exists():
            reference=json_read(prev)
            assert data['input_sha256']==reference['input_sha256']
            assert data['modes']['original']==reference['modes']['original']
        window=np.array(result['matches_by_window'])
        assert window.sum()==result['agreement']
        draws=np.random.default_rng(17).choice(window,(10000,len(window)))
        ci=np.percentile(draws.mean(axis=1)*100/128,[2.5,97.5]).tolist()
        checks.append(dict(tokens=result['tokens'],agreement=result['agreement'],percent=result['percent'],
                           bootstrap_95_percent=ci,mean_kl=result['mean_kl'],input_sha256=data['input_sha256']))
    generations=json_read(root/'replies.json')['modes']['neuron-kl']
    summary=dict(passed=bool(rows[-1]['zip_bytes']<400_000_000 and all(x['percent']>=98 for x in checks)),
                 seed=seed,zip_bytes=rows[-1]['zip_bytes'],samples=checks,
                 bitwise_equivalent_modes=[r['mode']+'-kl' for r in rows],weights_per_gain=by_gain.tolist(),
                 hit_percent=rows[-1]['hit_percent'],exact_sequences=generations['exact'],
                 ended_exact_sequences=generations['complete_exact'])
    print(json.dumps(summary,indent=2))
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
