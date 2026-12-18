"""Rebuild and measure the self-contained spiking index archives on Qwen."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from bundle import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir',type=Path,default=Path('out/neuron-repeat'))
    parser.add_argument('--dry-run', action='store_true')
    args=parser.parse_args()
    root=args.dir
    if not args.dry_run:
        root.mkdir(parents=True,exist_ok=False)

    def run(*argv):
        cmd=list(map(str,argv))
        print(subprocess.list2cmdline(cmd),flush=True)
        if not args.dry_run:
            subprocess.run(cmd,check=True)

    def tool(name,*params):
        run(sys.executable,'tools/'+name+'.py','--dir',root,*params)

    def native(action,*params):
        run('build/SpikingRenderer.exe',action,'--dir',root,*params)

    tool('neuron_calibrate')
    tool('neuron_plan')
    native('neuron','--controls',1,'--quantum',.00036,'--color','tensor','--angle',126,
           '--zoom',.88,'--exposure',.78)
    native('render','--allocation','pulse','--color','tensor','--width',1800,'--height',740,
           '--angle',126,'--zoom',.82,'--exposure',.84)
    native('recover','--mode','neuron')
    tool('distill','--modes','neuron','--lr',.00008,'--steps',128)
    modes=['neuron','direct','static','pulse']
    for mode in modes:
        if mode!='neuron' and not args.dry_run:
            shutil.copyfile(root/'neuron-kl.bf16',root/(mode+'-kl.bf16'))
        native('recover','--mode',mode,'--distilled',1)
    tuned=[m+'-kl' for m in modes]
    if not args.dry_run and len({digest(root/(m+'.safetensors')) for m in tuned})!=1:
        raise RuntimeError('Prediction changed the decoded weights')
    tool('bundle','--modes',*tuned)
    tool('probe','--modes','neuron','neuron-kl')
    tool('probe','--replicate','--windows',256,'--modes','neuron','neuron-kl','--report','replication.json')
    tool('evaluate','--modes','neuron','neuron-kl')
    tool('replies','--modes','neuron','neuron-kl')
    tool('probe','--confirm','--windows',256,'--modes','pulse-kl','--report','confirmation.json')
    tool('neuron_report')


if __name__=='__main__':
    main()
