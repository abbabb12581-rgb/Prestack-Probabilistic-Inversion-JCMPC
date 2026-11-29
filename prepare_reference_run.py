"""Arrange the bundled unchanged checkpoint in the evaluator's documented layout."""
import argparse
from pathlib import Path
import shutil

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parent
    if a.output.exists():p.error('Output already exists; choose a new run directory.')
    (a.output/'output').mkdir(parents=True)
    shutil.copy2(root/'checkpoints/best_bnn_with_physics.pt',a.output/'output/best_bnn_with_physics.pt')
    shutil.copy2(root/'reference/effective_run_config.json',a.output/'effective_run_config.json')
    print(a.output.resolve())

if __name__=='__main__':main()
