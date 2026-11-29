"""Print installed dependency versions and CUDA availability without training."""
import importlib.metadata
import json
import platform

def main():
    names=['torch','numpy','scipy','matplotlib','scikit-learn','tqdm','bayesian-torch','pandas','openpyxl']
    versions={}
    for name in names:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='MISSING'
    import torch
    print(json.dumps(dict(python=platform.python_version(),packages=versions,
        pytorch_cuda_runtime=torch.version.cuda,cuda_available=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),indent=2))
    if 'MISSING' in versions.values():raise SystemExit('Install missing dependencies before running.')

if __name__=='__main__':main()
