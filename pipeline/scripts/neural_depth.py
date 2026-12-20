"""Runs in the torch interpreter, using only local safetensors and arrays."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',
                  DO_NOT_TRACK='1',TOKENIZERS_PARALLELISM='false')
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DepthAnythingForDepthEstimation
from scripts.common import MODELS,CONFIG,write


def run(folder,prefer):
    torch.set_num_threads(min(12,torch.get_num_threads()))
    gpu=prefer!='CPU' and torch.version.hip is not None and torch.cuda.is_available()
    device='cuda' if gpu else 'cpu'
    path=MODELS/'dav2'
    model=DepthAnythingForDepthEstimation.from_pretrained(path,local_files_only=True,
                    use_safetensors=True,trust_remote_code=False).to(device).eval()
    meta=dict(name='Depth-Anything-V2-Small-hf',device=torch.cuda.get_device_name(0) if gpu else 'CPU',
              hip=torch.version.hip,torch=torch.__version__,shapes=[])
    print(meta,flush=True)
    specs=CONFIG['depth']
    with torch.no_grad():
        mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
        for tag in ['source','render']:
            rgb=np.load(folder/(tag+'.npy'))
            h,w=rgb.shape[:2]
            image=torch.from_numpy(rgb).to(device).permute(2,0,1).unsqueeze(0).float()/255.
            maps=[]
            for short in specs['short_edges']:
                shape=[round(n*short/min(h,w)/14)*14 for n in (h,w)]
                data=F.interpolate(image,size=shape,mode='bicubic',align_corners=False,antialias=True)
                x=(data.clamp_(0.,1.)-mean)/std
                y=model(pixel_values=x).predicted_depth.float()
                up=F.interpolate(y.unsqueeze(1),size=(h,w),mode='bicubic',align_corners=False)[0,0]
                maps.append(up.cpu().numpy())
                print(tag,shape,float(up.min()),float(up.max()),flush=True)
                if tag=='source':
                    meta['shapes'].append(shape)
            stack=np.stack(maps)
            if not np.isfinite(stack).all():
                raise ValueError('Non-finite depth predicted')
            np.save(folder/(tag+'_disparity.npy'),stack)
    if gpu:
        meta['peak_torch_bytes']=torch.cuda.max_memory_allocated()
    write(folder/'network.json',meta)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
