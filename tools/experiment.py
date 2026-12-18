"""Run the two-network CUDA experiment and all controlled evaluations from the project root."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, default=Path('out/paired-repeat'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = args.dir
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=False)

    def run(*cmd):
        argv = list(map(str, cmd))
        print(subprocess.list2cmdline(argv), flush=True)
        if not args.dry_run:
            subprocess.run(argv, check=True)

    def tool(name, *options):
        run(sys.executable, f'tools/{name}.py', '--dir', root, *options)

    def native(name, *options):
        run('build/SpikingRenderer.exe', name, '--dir', root, *options)

    modes = [f'{kind}{bits}' for bits in range(4,9) for kind in ('pair','flat')]
    tuned = [mode+'-kl' for mode in modes]
    native('pair','--controls',1,'--color','tensor','--angle',126,'--zoom',.95,'--exposure',.78)
    native('render','--compare',1,'--color','tensor','--angle',126,'--zoom',.9,'--exposure',.72,
           '--width',1800,'--height',700)
    for name in ['dual', *modes]:
        native('recover','--mode',name)
    tool('evaluate','--modes','dual',*modes)
    tool('distill','--modes',*modes)
    for name in modes:
        native('recover','--mode',name,'--distilled',1)
    tool('evaluate','--modes',*tuned,'--report','distilled.json')
    previous = ['protected'] if Path('out/learned/protected.safetensors').exists() else []
    tool('probe','--modes',*previous,'dual',*modes,*tuned)
    tool('report')
    tool('replies','--modes','pair7-kl','flat7-kl','pair8','pair8-kl','flat8-kl')
    tool('ablate')
    tool('bundle','--modes','pair7-kl','pair8-kl','flat8-kl')


if __name__ == '__main__':
    main()
