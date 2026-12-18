"""Reproduce the adaptive experiment from the project root. Requires the paired reference files."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',type=Path,default=Path('out/adaptive-repeat'))
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    root=args.dir
    if not args.dry_run:
        for name in ('combined.json','distilled.json','replies.json','flat8-kl.safetensors','pair8-kl.safetensors'):
            if not (Path('out/dual')/name).is_file():
                raise FileNotFoundError(f'Run the paired reference experiment first. Missing out/dual/{name}')
        root.mkdir(parents=True,exist_ok=False)

    def run(*cmd):
        command=list(map(str,cmd))
        print(subprocess.list2cmdline(command),flush=True)
        if not args.dry_run:
            subprocess.run(command,check=True)

    def script(name,*options):
        run(sys.executable,'tools/'+name+'.py','--dir',root,*options)

    def native(action,*options):
        run('build/SpikingRenderer.exe',action,'--dir',root,*options)

    raw=[f'{kind}{b}' for b in (9,8,7) for kind in ('spatial','scalar')]
    selected=[m+'-kl' for m in raw]
    script('sensitivity')
    native('adaptive','--controls',1,'--color','tensor','--angle',126,'--zoom',.95,'--exposure',.78)
    native('render','--allocation','spatial8','--width',1800,'--height',740,'--color','tensor',
           '--angle',126,'--zoom',.95,'--exposure',.82)
    for name in raw:
        native('recover','--mode',name)
    script('distill','--modes',*raw)
    for name in raw:
        native('recover','--mode',name,'--distilled',1)
    script('probe','--modes',*raw,*selected)
    script('evaluate','--modes',*raw,*selected)
    script('replies','--modes',*selected)
    script('probe','--replicate','--windows',256,'--modes','flat8-kl',*selected,'pair8-kl',
           '--report','replication.json')
    script('adaptive_report')
    modes=[]
    for name in raw:
        if name=='scalar7':
            continue
        tuned=name=='spatial7' if args.dry_run else json.loads((root/(name+'-train.json')).read_text())['selected']
        modes.append(name+'-kl' if tuned else name)
    script('bundle','--modes',*modes)
    native('recover','--mode','spatial7','--distilled',1,'--export-cells',1)
    script('spatial_head','--distilled')
    native('recover','--mode','spatial7','--distilled',1,'--head',1)
    script('probe','--modes','spatial7-kl-head','--report','head-probe.json')


if __name__=='__main__':
    main()
