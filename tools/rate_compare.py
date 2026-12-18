"""Score the same 576 legacy windows on three native recovered checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from distill import ORIGINAL, model, restore, windows, scores
from probe import replication


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/rate'))
    a=p.parse_args()
    torch.set_float32_matmul_precision('highest')
    student=model()
    samples={'held-out':windows('test',64),'replication':replication(256)[0],
             'confirmation':replication(256,confirmation=True)[0]}
    labels=['original','rate','rate-kl','quality/rate']
    report={}
    reference={}
    for name in labels:
        restore(student,ORIGINAL if name=='original' else a.dir/(name+'.safetensors'))
        for group,data in samples.items():
            digest=hashlib.sha256(data.cpu().numpy().tobytes()).hexdigest()
            saved=Path('docs/results/hierarchy')/(group+'.json')
            if saved.exists() and json.loads(saved.read_text())['input_sha256']!=digest:
                raise RuntimeError('Different test input for '+group)
            entry=report.setdefault(group,dict(input_sha256=digest,modes={}))
            picks=torch.cat([scores(student,b).argmax(-1) for b in data.split(2)])
            if name=='original':
                reference[group]=picks
            matches=(picks==reference[group]).sum(-1)
            entry['modes'][name]=dict(tokens=picks.numel(),agreement=int(matches.sum()),
                                      matches_by_window=matches.tolist())
            print(name,group,int(matches.sum()),'/',picks.numel(),flush=True)
    (a.dir/'legacy.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
