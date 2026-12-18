"""Build fixed reconstruction targets for all of the rate experiments."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from distill import ORIGINAL, model, restore, windows, scores, kl
from hierarchy_targets import moments, shared, compensate
from neuron_plan import plan, quantize


def norm(a):
    a=a.astype(np.float64)
    return a/a.mean()


def allocation(root,cut,embed_offset,mlp_offset):
    cal=np.load(root/'margins.npz')
    for k,x,r,c in plan(root,.95,.003):
        rows=cal[k+'.out'].astype(float)
        cols=norm(cal[k+'.in'])
        if 'embed_tokens' in k:
            freq=norm(cal['frequency'])
            prob=norm(cal['probability'])
            top=norm(cal['top_mass'])
            # Protect observed or likely tokens. Retain a sparse approximation
            # of little-used rows, including all vocabulary entries.
            mass=.57*freq+.21*prob+.18*top+.04*norm(rows)
            rare=(freq==0)&(top==0)&(prob<cut)
            row=np.rint(2*np.log2(np.maximum(.001,mass)*2.47)+embed_offset).clip(-19,24)
            row[rare]=-25
            col=np.rint(2*np.log2(np.maximum(.005,cols))*.8).clip(-5,12)
            print('Sparse embedding rows',int(rare.sum()),flush=True)
        else:
            # Geometric blend of token-Fisher and margin sensitivities.
            tag=2*np.log2(np.maximum(.003,norm(rows))**.96*rows.mean()/.000217)
            row=.25*r+.75*tag
            col=.25*c+.75*(1.92*np.log2(np.maximum(.003,cols)))
            # Use fewer bits where output error is strongly compensated.
            if 'self_attn' in k:
                row-=1.2
            if 'gate_proj' in k or 'up_proj' in k:
                row+=mlp_offset
            if 'down_proj' in k:
                row-=.25
            row=np.rint(row).clip(-40,40)
            col=np.rint(col).clip(-32,32)
        yield k,x,row.astype('i1'),col.astype('i1')


def embedding(x,r,c,step):
    # Use the same per-channel grid as the native entropy coder. Make sure
    # rounding never collapses a complete row into the zero vector.
    target=quantize(x,r,c,step)
    empty=(target==0).all(1).nonzero().flatten()
    if len(empty):
        source=x.cuda()[empty].float()
        best=source.abs().argmax(dim=1)
        sign=source.gather(1,best[:,None]).squeeze(1).sign()
        target[empty,best]=(sign*.046875).bfloat16()
    print('Rows needing one retained coefficient',len(empty),flush=True)
    return target


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/rate'))
    p.add_argument('--step',type=float,default=.00094)
    p.add_argument('--cut',type=float,default=0.)
    p.add_argument('--embed-offset',type=float,default=-.45)
    p.add_argument('--mlp-offset',type=float,default=.3)
    p.add_argument('--damp',type=float,default=.035)
    p.add_argument('--windows',type=int,default=1024)
    p.add_argument('--reuse-core',action='store_true')
    a=p.parse_args()
    if min(a.step,a.damp,a.windows)<=0 or a.cut<0:
        p.error('Bad calibration parameters')
    torch.manual_seed(545)
    torch.set_float32_matmul_precision('highest')
    net=model()
    restore(net,ORIGINAL)
    path=a.dir/'targets.safetensors'
    settings={k:v for k,v in vars(a).items() if k not in ('dir','reuse_core')}
    if a.reuse_core:
        old=json.loads((a.dir/'targets.json').read_text())
        if any(old[k]!=settings[k] for k in ('step','mlp_offset','damp','windows')):
            raise ValueError('Cannot reuse projections with changed settings')
    else:
        grams=moments(net,a.windows)
        shutil.copyfile(ORIGINAL,path)
    start=time.perf_counter()
    with path.open('r+b') as dst,(a.dir/'plan.bin').open('wb') as table:
        header=json.loads(dst.read(int.from_bytes(dst.read(8),'little')))
        offset=dst.tell()
        for i,(key,x,row,col) in enumerate(allocation(a.dir,a.cut,a.embed_offset,a.mlp_offset)):
            table.write(row.tobytes()+col.tobytes())
            if 'embed_tokens' in key:
                target=embedding(x,row,col,a.step)
            elif a.reuse_core:
                continue
            else:
                target=compensate(x,row,col,a.step,grams[shared(key)],a.damp)
            target.masked_fill_(target==0,0)
            if not torch.isfinite(target).all():
                raise ValueError('Non-finite weights')
            dst.seek(offset+header[key]['data_offsets'][0])
            dst.write(target.contiguous().view(torch.int16).cpu().numpy().tobytes())
            if i%28==0:
                print(i,key,round(time.perf_counter()-start,2),'seconds',flush=True)
    if not a.reuse_core:
        del grams
    student=model()
    restore(student,path)
    errors=[]
    diffs=[]
    divergences=[]
    for b in windows('validation',128,seed=155).split(2):
        teacher,pred=scores(net,b),scores(student,b)
        top,picks=teacher.topk(2,dim=-1)
        diffs.append((pred.gather(-1,picks)-top).diff(dim=-1).abs().flatten())
        errors.append(int((teacher.argmax(-1)!=pred.argmax(-1)).sum()))
        divergences.append(float(kl(teacher,pred)))
    gaps=torch.cat(diffs)
    settings.update(validation_positions=len(gaps),matches=len(gaps)-sum(errors),
                    validation_kl=float(np.mean(divergences)),gap_median=float(gaps.median()),
                    gap_mean=float(gaps.mean()))
    print(settings,flush=True)
    (a.dir/'targets.json').write_text(json.dumps(settings,indent=2)+'\n')


if __name__=='__main__':
    main()
