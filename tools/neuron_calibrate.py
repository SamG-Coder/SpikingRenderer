"""Factor the teacher Fisher diagonal into output and input channel sensitivities."""
import argparse
from pathlib import Path

import numpy as np
import torch

from distill import model, restore, ORIGINAL, windows, corpus, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/neuron'))
    p.add_argument('--batches',type=int,default=128)
    a=p.parse_args()
    a.dir.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(392)
    torch.set_float32_matmul_precision('high')
    net=model()
    restore(net,ORIGINAL)
    weights={k:v.requires_grad_() for k,v in net.named_parameters() if v.ndim==2}
    rows={k:torch.zeros(v.shape[0],device='cuda') for k,v in weights.items()}
    cols={k:torch.zeros(v.shape[1],device='cuda') for k,v in weights.items()}
    mass=torch.zeros(net.config.vocab_size,device='cuda')
    for i,b in enumerate(windows('train',2*a.batches,seed=237).split(2)):
        net.zero_grad(set_to_none=True)
        logp=scores(net,b).flatten(0,1)
        with torch.no_grad():
            prob=logp.exp()
            mass.add_(prob.sum(dim=0))
            sample=torch.multinomial(prob,1)
            del prob
        logp.gather(1,sample).sum().backward()
        with torch.no_grad():
            for k,w in weights.items():
                g=w.grad.square()
                rows[k]+=g.mean(dim=1)
                cols[k]+=g.mean(dim=0)
        if (i+1)%16==0:
            print(i+1,'batches',flush=True)
    arrays={}
    for k in weights:
        for key,data in (('out',rows[k]),('in',cols[k])):
            v=(data/(256*a.batches)).cpu().numpy()
            assert v.mean()>0 and np.isfinite(v).all()
            arrays[k+'.'+key]=v
    arrays['frequency']=np.bincount(corpus('train'),minlength=len(mass))
    arrays['probability']=mass.cpu().numpy()
    np.savez(a.dir/'channels.npz',**arrays)
    print('Calibration matrices',len(weights),'text tokens',arrays['frequency'].sum())


if __name__=='__main__':
    main()
