"""Score native recovered weights on independent disjoint WikiText test windows."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import numpy as np
from distill import ORIGINAL, model, restore, scores, windows, corpus, starts


def replication(n,confirmation=False,fresh=False,reserved=False):
    fresh=fresh or reserved
    ids = corpus('test')
    first = starts(ids,64)
    candidates = np.arange(0,len(ids)-128,129)
    safe = candidates[(np.abs(candidates[:,None]-first)>128).all(axis=1)]
    chosen = np.random.default_rng(7401).choice(safe,256 if confirmation or fresh else n,replace=False)
    if confirmation or fresh:
        first = np.concatenate([first,chosen])
        safe = np.setdiff1d(safe,chosen)
        chosen = np.random.default_rng(87129).choice(safe,256 if fresh else n,replace=False)
        if fresh:
            first = np.concatenate([first,chosen])
            safe = np.setdiff1d(safe,chosen)
            chosen = np.random.default_rng(499287).choice(safe,512 if reserved else n,replace=False)
            if reserved:
                first = np.concatenate([first,chosen])
                chosen = np.random.default_rng(270817).choice(np.setdiff1d(safe,chosen),n,replace=False)
    assert np.diff(np.sort(np.concatenate([chosen,first]))).min() >= 129
    return torch.from_numpy(ids[chosen[:,None]+np.arange(129)]).cuda(),chosen.tolist()


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dir',type=Path,default=Path('out/dual'))
    parser.add_argument('--windows',type=int,default=64)
    parser.add_argument('--modes',nargs='+',required=True)
    parser.add_argument('--report',default='held-out.json')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--reserved',action='store_true',help='Exclude all 1,088 previous windows')
    group.add_argument('--replicate',action='store_true')
    group.add_argument('--fresh',action='store_true',help='Exclude all 576 previously tested windows')
    group.add_argument('--confirm',action='store_true',help='Exclude both prior samples of 64 and 256 windows')
    args=parser.parse_args()
    torch.set_float32_matmul_precision('highest')
    if args.replicate or args.confirm or args.fresh or args.reserved:
        tokens,offsets=replication(args.windows,args.confirm,args.fresh,args.reserved)
    else:
        tokens=windows('test',args.windows)
    batches=tokens.split(2)
    digest=hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest()
    report=dict(split='test', windows=len(tokens), input_sha256=digest, modes={})
    if args.replicate or args.confirm or args.fresh or args.reserved:
        report.update(offsets=offsets,excluded_original_windows=1088 if args.reserved else 576 if args.fresh else 320 if args.confirm else 64)
    net=model()
    teacher=[]
    reference=None
    if args.windows>64:
        # Keep memory bounded on long probes. Recompute teacher logits per batch.
        reference=model()
        restore(reference,ORIGINAL)
    for name in ['original',*args.modes]:
        if name=='original':
            path=ORIGINAL
        elif name=='protected':
            path=Path('out/learned/protected.safetensors')
        elif name.startswith(('flat','pair')) and args.replicate:
            path=Path('out/dual')/f'{name}.safetensors'
        else:
            path=args.dir/f'{name}.safetensors'
        restore(net,path)
        n=agree=correct=0
        kl_sum=nll=0.
        matched=[]
        for j,batch in enumerate(batches):
            student=scores(net,batch)
            if name=='original':
                if reference is None:
                    teacher.append(student.cpu())
                ref=student
            elif reference is not None:
                ref=scores(reference,batch)
            else:
                ref=teacher[j].cuda()
            assert torch.isfinite(student).all()
            truth=batch[:,1:]
            picks=student.argmax(-1)
            matches=(picks==ref.argmax(-1))
            matched.extend(matches.sum(-1).tolist())
            n+=truth.numel()
            agree+=int(matches.sum())
            correct+=int((picks==truth).sum())
            nll-=float(student.gather(-1,truth.unsqueeze(-1)).double().sum())
            kl_sum+=float((ref.exp()*(ref-student)).sum(-1).double().sum())
            del student,ref
        summary=dict(tokens=n,agreement=agree,percent=100*agree/n,correct=correct,
                     mean_kl=kl_sum/n,nll=nll/n)
        print(name,summary,flush=True)
        report['modes'][name]={**summary,'matches_by_window':matched}
        (args.dir/args.report).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
