"""Portable training and frozen-checkpoint evaluation for the paper model."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent

def main():
    if '--evaluate' in sys.argv:
        from src import model
        if not model._HAS_BAYES:
            raise RuntimeError('Install bayesian-torch; deterministic fallback is not permitted.')
        model.run_checkpoint_evaluation([x for x in sys.argv[1:] if x!='--evaluate'])
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/train.json')
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='NEW run directory; checkpoint goes into output/')
    p.add_argument('--device',choices=['cpu','cuda'],default=None)
    p.add_argument('--check-only',action='store_true',help='Validate data/config without training or creating a run.')
    a=p.parse_args()
    cfg=json.loads(a.config.read_text(encoding='utf8'))
    data=a.data_dir.resolve();run=a.output.resolve()
    files={k:data/f'marmousi2_crop_{k}4d{suffix}.mat' for k,suffix in [('stack','_35hz'),('mod','')]}
    for path in files.values():
        if not path.is_file():p.error(f'Missing input: {path}')
    from src import model
    if not model._HAS_BAYES:
        p.error('bayesian-torch is required for the published Bayesian network.')
    argv=list(cfg['argv'])
    if a.device:argv[argv.index('--device')+1]=a.device
    argv+=['--stack',str(files['stack']),'--mod',str(files['mod']),'--out',str(run/'output')]
    if a.check_only:
        from scipy.io import whosmat
        print(json.dumps(dict(status='CONFIG_CHECK_PASS',inputs={k:whosmat(v) for k,v in files.items()},argv=argv),indent=2))
        return
    if run.exists():p.error('Run directory already exists; choose a new output path.')
    run.mkdir(parents=True)
    versions={name:importlib.metadata.version(name) for name in ['torch','numpy','scipy','matplotlib','scikit-learn','tqdm','bayesian-torch']}
    (run/'effective_run_config.json').write_text(json.dumps(dict(effective_argv=['src/model.py']+argv,
        source_sha256=hashlib.sha256((ROOT/'src/model.py').read_bytes()).hexdigest(),environment=versions),indent=2),encoding='utf8')
    sys.argv=['src/model.py']+argv
    model.main()

if __name__=='__main__':main()
