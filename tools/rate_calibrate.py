"""Collect sensitivity of the top-two logit margin on training text only."""
import argparse
from pathlib import Path

import torch
import numpy as np
from distill import model, restore, ORIGINAL, windows, corpus


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/rate'))
    p.add_argument('--windows',type=int,default=1024)
    a=p.parse_args()
    a.dir.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(724)
    torch.set_float32_matmul_precision('high')
    net=model()
    restore(net,ORIGINAL)
    matrices={k:w.requires_grad_() for k,w in net.named_parameters() if w.ndim==2}
    row={k:torch.zeros(x.shape[0],device='cuda') for k,x in matrices.items()}
    col={k:torch.zeros(x.shape[1],device='cuda') for k,x in matrices.items()}
    mass=torch.zeros(net.config.vocab_size,device='cuda')
    top=mass.clone()
    for i,b in enumerate(windows('train',a.windows,seed=376).split(4)):
        net.zero_grad(set_to_none=True)
        logits=net(b[:,:-1],use_cache=False).logits.flatten(0,1)
        with torch.no_grad():
            mass+=logits.softmax(dim=1).sum(0)
            values,picks=logits.topk(2,dim=1)
            # Emphasize close decisions while retaining gradients for easy ones.
            gaps=values[:,0]-values[:,1]
            weight=(.15+(-gaps/.6).exp()).sqrt()
            weight*=torch.empty_like(weight).bernoulli_().mul_(2).sub_(1)
            top.scatter_add_(0,picks.flatten(),weight.square().repeat_interleave(2))
        pair=logits.gather(1,picks)
        ((pair[:,0]-pair[:,1])*weight).sum().backward()
        del pair,logits
        with torch.no_grad():
            for key,x in matrices.items():
                g=x.grad.square()
                row[key]+=g.mean(1)
                col[key]+=g.mean(0)
        if (i+1)%32==0:
            print(4*(i+1),'windows',flush=True)
    arrays={'frequency':np.bincount(corpus('train'),minlength=len(mass)),
            'probability':mass.cpu().numpy(),'top_mass':top.cpu().numpy()}
    for name in matrices:
        for suffix,data in (('.in',col),('.out',row)):
            v=data[name].cpu().numpy()/(a.windows*128)
            if not np.isfinite(v).all() or v.mean()<=0:
                raise ValueError(name)
            arrays[name+suffix]=v
    np.savez(a.dir/'margins.npz',**arrays)


if __name__=='__main__':
    main()
