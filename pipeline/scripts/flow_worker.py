"""Isolated offline inference with strict TorchVision state loading. Inputs are local NumPy arrays."""
import os
os.environ.update(HF_HUB_OFFLINE='1',DO_NOT_TRACK='1',HF_HUB_DISABLE_TELEMETRY='1')
import time,sys
from pathlib import Path
import numpy as np
import torch
import torchvision as tv
from .common import ROOT,MODELS,read,digest,write


def run(work,backend):
    info=read(work/'request.json')
    cfg=info['options']
    path=MODELS/'raft'/cfg['url'].split('/')[-1]
    if digest(path)!=cfg['sha256']:
        raise ValueError('Unrecognized RAFT weights')
    gpu=backend=='HIP' and torch.version.hip and torch.cuda.is_available()
    device='cuda' if gpu else 'cpu'
    torch.set_num_threads(min(10,torch.get_num_threads()))
    t0=time.monotonic()
    builders={'Raft_Small_Weights.C_T_V2':tv.models.optical_flow.raft_small,
              'Raft_Large_Weights.C_T_V2':tv.models.optical_flow.raft_large}
    net=builders[cfg['model']](weights=None,progress=False)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    net.eval().to(device)
    result=dict(model=cfg['model'],checkpoint=cfg['sha256'],torch=torch.__version__,
                torchvision=tv.__version__,hip=torch.version.hip,
                device=torch.cuda.get_device_name(0) if gpu else 'CPU')
    with torch.inference_mode():
        for case in info['cases']:
            out=work/(case+'.flow.npy')
            if out.is_file():
                continue
            frames=np.load(work/(case+'.input.npy'))
            images=torch.from_numpy(frames).permute(0,3,1,2).contiguous().to(device)
            images=images.mul(2.).sub_(1.)
            response=net(images,images.flip(0),num_flow_updates=cfg['rounds'])[-1]
            flow=response.permute(0,2,3,1).contiguous().cpu().numpy()
            if flow.shape[:3]!=frames.shape[:3] or not np.isfinite(flow).all():
                raise ValueError('Invalid correspondence data')
            np.save(out,flow)
            print(case,flow.shape,'elapsed',round(time.monotonic()-t0,2),flush=True)
            del frames,images,response,flow
    if gpu:
        result.update(peak_torch_bytes=torch.cuda.max_memory_allocated())
    write(work/'inference.json',result)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
