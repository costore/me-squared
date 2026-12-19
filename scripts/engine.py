"""Prefer the machine's ROCm PyTorch and provision an independent CPU worker if needed."""
import os
import sys
import shutil
import subprocess
import fcntl
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def ready(python):
    code="""import torch, torchvision, numpy, safetensors, PIL
from transformers import DepthAnythingForDepthEstimation,Dinov2Model
from torchvision.models.optical_flow import raft_small,raft_large
assert float(torch.arange(3) @ torch.arange(3))==5
"""
    try:
        return subprocess.run([python,'-c',code],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL,timeout=85,check=False).returncode==0
    except (OSError,subprocess.TimeoutExpired):
        return False


def install(base):
    root=base/'.tools'
    root.mkdir(exist_ok=True)
    directory=root/'torch-cpu'
    py=directory/'bin/python'
    with (root/'cpu-setup.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not py.is_file():
            subprocess.run(['uv','venv','--python','3.11',directory],check=True)
        subprocess.run(['uv','pip','install','--python',py,'-r',base/'requirements-cpu.lock'],check=True)
        shutil.copyfile(base/'requirements-cpu.lock',directory/'.portrait-versions')


def choose(base,environment,probe=ready,provision=install):
    override=environment.get('PORTRAIT_TORCH_PYTHON')
    system=override or '/usr/bin/python3'
    if probe(system):
        return override
    candidate=base/'.tools/torch-cpu/bin/python'
    print('No usable Torch worker at',system,'using private CPU environment.',file=sys.stderr)
    if not candidate.is_file() or not probe(candidate):
        provision(base)
        if not probe(candidate):
            raise RuntimeError('Could not start the CPU PyTorch worker')
    return str(candidate)


if __name__=='__main__':
    if not any(x in sys.argv[1:] for x in ['--list','--help','-h']):
        worker=choose(ROOT,os.environ)
        if worker:
            os.environ['PORTRAIT_TORCH_PYTHON']=worker
    from .pipeline import main
    main()
