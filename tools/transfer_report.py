"""Compare cross-model transfer on identical token windows and complete ZIPs."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from bundle import digest
from distill import ORIGINAL, model, restore, scores, corpus, starts
from probe import replication
from transfer import teacher


def read(path):
    return json.loads(path.read_text())


def test_data(source):
    ids=corpus('test')
    offsets=starts(ids,64).tolist()
    groups={'held-out':64,'replication':256,'confirmation':256,'fresh':512,'reserved':256}
    for k,n in list(groups.items())[1:]:
        _,extra=replication(n,confirmation=k=='confirmation',fresh=k=='fresh',reserved=k=='reserved')
        offsets.extend(extra)
    assert np.diff(np.sort(offsets)).min()>=129
    data=ids[np.asarray(offsets)[:,None]+np.arange(129)]
    hashes={}
    pos=0
    for k,n in groups.items():
        ref=read(source/(k+'.json')) if k in ('fresh','reserved') else read(source/'legacy.json')[k]
        hashes[k]=hashlib.sha256(data[pos:pos+n].tobytes()).hexdigest()
        assert hashes[k]==ref['input_sha256']
        pos+=n
    return torch.from_numpy(data).cuda(),groups,hashes


def compare(picks,reference,groups):
    by_window=(picks==reference).sum(1)
    result=dict(matches=int(by_window.sum()),positions=picks.size,percent=float(by_window.mean()*100/128))
    result['samples']={}
    i=0
    for key,n in groups.items():
        result['samples'][key]=dict(matches=int(by_window[i:i+n].sum()),positions=n*128)
        i+=n
    return result


def effect(picks,control,ref):
    # Resample windows as pairs to preserve correlation between the two models.
    delta=(picks==ref).sum(1)-(control==ref).sum(1)
    rng=np.random.default_rng(8958)
    draws=np.concatenate([rng.choice(delta,(250,len(delta))).mean(1) for _ in range(40)])
    return dict(matches_delta=int(delta.sum()),percentage_points=float(delta.mean()*100/128),
                paired_95_percentile_interval_pp=np.percentile(draws*100/128,[2.5,97.5]).tolist())


@torch.inference_mode()
def score(net,tokens):
    chosen=[]
    loss=torch.zeros((),device='cuda',dtype=torch.float64)
    for b in tokens.split(2):
        values=scores(net,b)
        loss-=values.gather(-1,b[:,1:,None]).double().sum()
        chosen.append(values.argmax(-1))
        del values
    nll=float(loss)/tokens[:,1:].numel()
    if not math.isfinite(nll):
        raise RuntimeError('Non-finite model score')
    return torch.cat(chosen).cpu().numpy(),nll


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/transfer'))
    p.add_argument('--source',type=Path,default=Path('out/rate'))
    args=p.parse_args()
    src,root=args.source,args.dir
    torch.set_float32_matmul_precision('highest')
    tokens,groups,hashes=test_data(src)
    truth=tokens[:,1:].cpu().numpy()
    results=dict(primary_reference='large',input_sha256=hashes,archives={},models={})
    modes={'baseline':src/'rate','same_teacher':src/'rate-kl',
           'large_teacher':root/'teacher/rate-kl','donor':root/'donor/rate'}
    for name,path in modes.items():
        info=read(path.with_suffix('.verify.json'))
        assert digest(path.with_suffix('.safetensors'))==info['decoded_sha256']
        assert digest(path.with_suffix('.zip'))==info['zip_sha256']
        assert path.with_suffix('.zip').stat().st_size==info['zip_bytes']
        results['archives'][name]=info
    assert results['archives']['donor']['decoded_sha256']==results['archives']['baseline']['decoded_sha256']
    picks={}
    for name in ['large','original','baseline','same_teacher','large_teacher']:
        if name=='large':
            net=teacher()
        else:
            net=model()
            restore(net,ORIGINAL if name=='original' else modes[name].with_suffix('.safetensors'))
        picks[name],nll=score(net,tokens)
        results['models'][name]=dict(nll=nll,correct=int((picks[name]==truth).sum()),positions=truth.size)
        print(name,results['models'][name],flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    for name in picks:
        result=results['models'][name]
        result['accuracy_percent']=100*result['correct']/truth.size
        result['perplexity']=math.exp(result['nll'])
        result['accuracy_vs_parent']=effect(picks[name],picks['large'],truth)
        result['accuracy_vs_quantized']=effect(picks[name],picks['baseline'],truth)
        for key,reference in [('large','large'),('small','original')]:
            result[key]=compare(picks[name],picks[reference],groups)
            result['change_vs_baseline_'+key]=effect(picks[name],picks['baseline'],picks[reference])
        result['parent_match_vs_small']=effect(picks[name],picks['original'],picks['large'])
        print(name,'small',result['small']['percent'],'large',result['large']['percent'],flush=True)
    for name,run in [('baseline','rate'),('same_teacher','rate-kl')]:
        ref=read(src/'summary.json')['checks'][run]['combined']
        assert results['models'][name]['small']['matches']==ref['matches']
    # Cache token choices outside version control to permit paired audits.
    np.savez_compressed(root/'picks.npz',**picks)
    (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
