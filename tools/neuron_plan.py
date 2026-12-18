"""Fit a row/column precision plan on training data. No evaluation text is used."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from distill import ORIGINAL, model, restore, windows, scores, kl


def plan(root, smoothing, floor):
    cal = np.load(root/'channels.npz')
    weights = load_file(ORIGINAL)
    with open(ORIGINAL,'rb') as f:
        layout = json.loads(f.read(int.from_bytes(f.read(8),'little')))
    order = sorted((t['data_offsets'][0],k) for k,t in layout.items()
                   if k!='__metadata__' and len(t['shape'])==2)
    freq,prob = (cal[key].astype(float) for key in ('frequency','probability'))
    freq,prob = freq/freq.mean(),prob/prob.mean()
    for _,key in order:
        r,c = cal[key+'.out'].astype(float),cal[key+'.in'].astype(float)
        mu = r.mean()
        r,c = r/mu,c/c.mean()
        if key=='model.embed_tokens.weight':
            # Pool rare observations with the teacher's full output mass.
            # The matrix is shared by the input embedding and output projection.
            r = np.maximum(floor, .5*freq+.3*prob+.2*r)
        else:
            r = np.maximum(.005,r)**smoothing
        c = np.maximum(.005,c)**smoothing
        # One integer increment corresponds to 1/4 bit of precision.
        row=np.rint(2*np.log2(r*mu/.0002)).clip(-40,40).astype('i1')
        col=np.rint(2*np.log2(c)).clip(-32,32).astype('i1')
        yield key,weights[key],row,col


def tags(row,col):
    return (torch.from_numpy(row).cuda().int()[:,None]+torch.from_numpy(col).cuda().int()).clamp(-28,24)


def quantize(x,row,col,base):
    delta=base*torch.exp2(-.25*tags(row,col))
    return ((x.cuda().float()/delta).round()*delta).bfloat16()


@torch.no_grad()
def preview(items,base):
    teacher=model()
    restore(teacher,ORIGINAL)
    student=model()
    restore(student,ORIGINAL)
    params=dict(student.named_parameters())
    for key,x,row,col in items:
        for i in range(0,len(x),4096):
            sl=slice(i,i+4096)
            params[key][sl].copy_(quantize(x[sl],row[sl],col,base))
    divergence=[]
    agree=0
    for b in windows('validation',32,seed=155).split(2):
        target,pred=scores(teacher,b),scores(student,b)
        agree+=int((target.argmax(-1)==pred.argmax(-1)).sum())
        divergence.append(float(kl(target,pred)))
    print('Validation KL',np.mean(divergence),'matches',agree,'/4096',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/neuron'))
    p.add_argument('--floor',type=float,default=.003)
    p.add_argument('--smoothing',type=float,default=.95)
    p.add_argument('--step',type=float)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--name',default='plan.bin')
    a=p.parse_args()
    torch.set_float32_matmul_precision('highest')
    items=list(plan(a.dir,a.smoothing,a.floor))
    total=0
    logstep=0.
    with (a.dir/a.name).open('wb') as f:
        for key,x,row,col in items:
            assert tuple(x.shape)==(len(row),len(col)) and x.shape[1]%128==0
            f.write(row.tobytes()+col.tobytes())
            rms=x.float().std().item()
            logstep+=x.numel()*(math.log2(4.133*rms)+.25*(float(row.mean())+float(col.mean())))
            total+=x.numel()
    base=a.step or 2**(logstep/total-6.36)
    print('Plan',a.name,'bytes', (a.dir/a.name).stat().st_size,'estimated step',base,flush=True)
    if a.preview:
        preview(items,base)


if __name__=='__main__':
    main()
