"""Run one or all released folds, using each fold's original training settings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

TRAIN = Path(__file__).resolve().parent
REPO = TRAIN.parent.parent


def main():
    p = argparse.ArgumentParser(
        prog='train.sh',
        description='Train the task and method named by the directory containing this script. '
                    'Each fold uses its own foldN/run_config.json.',
        epilog='Set PYTHON to the Python executable for your training environment. '
               'With no fold option, only fold 0 is trained.',
    )
    p.add_argument('--task', required=True, choices=['kcat', 'Km', 'kcat_over_Km'],
                   help=argparse.SUPPRESS)
    p.add_argument('--method', required=True,
                   choices=['CataPro-v2', 'dual-residual', 'lambdarank', 'single-stream'],
                   help=argparse.SUPPRESS)
    folds = p.add_mutually_exclusive_group()
    folds.add_argument('--fold', type=int, choices=range(10), default=0,
                       help='train one fold (default: 0)')
    folds.add_argument('--all-folds', action='store_true',
                       help='train folds 0 through 9 in order')
    p.add_argument('--device', default='cuda:0', help='PyTorch device, e.g. cuda:0 or cpu (default: cuda:0)')
    p.add_argument('--output-root', type=Path, default=TRAIN.parent / 'runs',
                   help='save to PATH/<task>/<method>/foldN (default PATH: finetune/runs)')
    p.add_argument('--dependency-root', type=Path, default=TRAIN,
                   help='kcat_over_Km only: read same-fold kcat and Km CataPro-v2 checkpoints from PATH '
                        '(default PATH: finetune/train)')
    a = p.parse_args()
    for fold in range(10) if a.all_folds else [a.fold]:
        config_path = TRAIN / a.task / a.method / f'fold{fold}' / 'run_config.json'
        if not config_path.is_file():
            p.error(f'No released configuration: {config_path}')
        cfg = json.loads(config_path.read_text())
        for key in ('cache', 'data_csv', 'pretrained_abs', 'activity_abs'):
            if cfg.get(key):
                cfg[key] = str(REPO / cfg[key])
        for key, task in [('kcat_ckpt', 'kcat'), ('Km_ckpt', 'Km')]:
            if cfg.get(key):
                cfg[key] = str(a.dependency_root.resolve() / task / 'CataPro-v2' / f'fold{fold}' / 'model.pth')
        cfg['outdir'] = str(a.output_root.resolve() / a.task / a.method / f'fold{fold}')
        cfg['device'] = a.device
        cmd = [sys.executable, '-m', 'common.train']
        for key, value in cfg.items():
            if key in ('promoted_from', 'canonical_seed') or value is None:
                continue
            if isinstance(value, bool):
                value = int(value)
            cmd += ['--' + key, str(value)]
        print(f'Training {a.task} / {a.method} / fold {fold} on {a.device}', flush=True)
        print(f'  Configuration: {config_path}\n  Output: {cfg["outdir"]}', flush=True)
        subprocess.run(cmd, cwd=TRAIN, check=True)


if __name__ == '__main__':
    main()
