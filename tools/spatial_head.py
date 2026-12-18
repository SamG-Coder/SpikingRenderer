"""Fit a shared spatial decoding head against teacher distributions with frozen symbol assignments."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from distill import ORIGINAL, kl, model, restore, scores, windows


def read_cells(path):
    # The exact FP16 point, grid hash and FP32 step are in each ASD1 record.
    coords, hashes, steps = [], [], []
    with path.open('rb') as f:
        magic,spatial,count,rows,route = struct.unpack('<5I',f.read(20))
        assert magic == 0x31445341 and spatial == 1
        f.seek(rows,1)
        for _ in range(count):
            x,y,z,lo,hi,step,grid,_,n,size = struct.unpack('<3e3f4I',f.read(34))
            coords.append([x,y,z])
            steps.append(step)
            hashes.append(grid)
            f.seek(4*n+size,1)
        assert f.tell()==path.stat().st_size
    x = torch.tensor(coords,device='cuda')
    return torch.asinh(x/.015),torch.tensor(steps,device='cuda'),route,hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir',type=Path,default=Path('out/adaptive'))
    parser.add_argument('--mode',choices=['spatial7','spatial8','spatial9'],default='spatial7')
    parser.add_argument('--distilled', action='store_true')
    parser.add_argument('--steps',type=int,default=64)
    args=parser.parse_args()
    torch.manual_seed(432)
    torch.set_float32_matmul_precision('highest')
    root=args.dir
    name=args.mode+('-kl' if args.distilled else '')
    xyz,step,route,hashes=read_cells(root/(args.mode+'.asd'))
    mapping=np.memmap(root/(args.mode+'.ids'),dtype='u1',mode='c')
    layout=json.loads((root/'layout.bin').read_bytes()[8:])
    train=windows('train',args.steps*2,seed=432).split(2)
    val=windows('validation',8).split(2)
    teacher=model()
    restore(teacher,ORIGINAL)
    net=model()
    restore(net,root/(name+'.safetensors'))
    fields=[]
    for key,param in net.named_parameters():
        if param.ndim!=2:
            continue
        a,b=layout[key]['data_offsets']
        ids=torch.from_numpy(mapping[a//2:b//2]).cuda()
        assert int(ids.max()) < len(xyz)
        fields.append((param.requires_grad_(),param.detach().flatten().bfloat16(),ids))

    # Freeze the spiking factors. Learn a single function of XYZ, evaluated
    # once per occupied cell and baked to a pair of affine coefficients.
    head=nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,2),nn.Tanh()).cuda()
    nn.init.zeros_(head[2].weight)
    nn.init.zeros_(head[2].bias)
    optimizer=torch.optim.Adam(head.parameters(),lr=.005)

    def params():
        output=head(xyz)
        return 1+0.008*output[:,0],step*0.15*output[:,1]

    def blocks():
        for w,base,ids in fields:
            for i in range(0,len(ids),8*1024**2):
                sl=slice(i,i+8*1024**2)
                yield w.flatten()[sl],base[sl].float(),ids[sl].long(),None if w.grad is None else w.grad.flatten()[sl]

    @torch.no_grad()
    def apply():
        gain,bias=params()
        for w,base,ids,_ in blocks():
            w.copy_((base*gain[ids]+bias[ids]).bfloat16())

    @torch.no_grad()
    def assess():
        return sum(float(kl(scores(teacher,t),scores(net,t))) for t in val)/len(val)

    @torch.no_grad()
    def bake():
        gain,bias=params()
        return struct.pack('<III',0x31444853,len(hashes),route)+b''.join(
            struct.pack('<Iff',h,a,b) for h,a,b in zip(hashes,gain.tolist(),bias.tolist()))

    best=assess()
    best_step=0
    data=bake()
    history=[dict(step=0,validation_kl=best)]
    print(name,history[0],flush=True)
    for i,t in enumerate(train,1):
        optimizer.zero_grad(set_to_none=True)
        net.zero_grad(set_to_none=True)
        with torch.no_grad():
            ref=scores(teacher,t)
        pred=scores(net,t)
        loss=kl(ref,pred)
        loss.backward()
        del pred,ref,loss
        # Chain rule through the shared affine head, straight through BF16.
        # Accumulate per-cell gradients in blocks to bound temporary storage.
        with torch.no_grad():
            dg,db=torch.zeros_like(step),torch.zeros_like(step)
            for _,base,ids,grad in blocks():
                dg.scatter_add_(0,ids,grad*base)
                db.scatter_add_(0,ids,grad)
        net.zero_grad(set_to_none=True)
        torch.autograd.backward(params(),(dg,db))
        optimizer.step()
        apply()
        if i in (1,4,8) or i%16==0 or i==len(train):
            score=assess()
            history.append(dict(step=i,validation_kl=score))
            print(name,history[-1],flush=True)
            if score < best:
                best,best_step,data=score,i,bake()
    (root/(name+'.head')).write_bytes(data)
    report=dict(mode=name,selected=best_step,bytes=len(data),training_positions=len(train)*256,
                validation_positions=1024,history=history)
    (root/(name+'-head.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(name,'selected',best_step,flush=True)


if __name__=='__main__':
    main()
