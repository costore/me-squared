"""Local DINOv2 patch distances on prepared face arrays. Never persist descriptors."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',
                  DO_NOT_TRACK='1',TOKENIZERS_PARALLELISM='false')
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Dinov2Model
from scripts.common import MODELS,read,write


def main(work,backend):
    opt=read(work/'settings.json')
    torch.set_num_threads(min(12,max(2,torch.get_num_threads())))
    gpu=backend!='CPU' and torch.version.hip is not None and torch.cuda.is_available()
    device='cuda' if gpu else 'cpu'
    model=Dinov2Model.from_pretrained(MODELS/'dinov2',local_files_only=True,
                    use_safetensors=True,trust_remote_code=False).to(device).eval()
    norm=read(MODELS/'dinov2/preprocessor_config.json')
    meta=dict(name=opt['repository'],hip=torch.version.hip,torch=torch.__version__,
              device=torch.cuda.get_device_name(0) if gpu else 'CPU',shapes=[])
    with torch.inference_mode():
        mean=torch.tensor(norm['image_mean'],device=device)[None,:,None,None]
        std=torch.tensor(norm['image_std'],device=device)[None,:,None,None]
        for size in opt['sizes']:
            for start in range(0,opt['count']+1,opt['bundle']):
                labels=list(range(start,min(opt['count']+1,start+opt['bundle'])))
                array=np.stack([np.load(work/f'{size}_{k}.npy') for k in labels])
                pixels=torch.from_numpy(array).permute(0,3,1,2).contiguous().to(device)
                outputs=model(pixel_values=(pixels-mean)/std,output_hidden_states=True)
                levels=torch.stack([outputs.hidden_states[k][:,1:] for k in opt['blocks']],axis=1)
                vectors=F.normalize(levels.float(),dim=-1)
                if start==0:
                    reference=vectors[0].clone()
                    meta['shapes'].append(list(pixels.shape[2:]))
                distance=1.-(vectors*reference[None]).sum(-1).clamp(-1.,1.)
                h,w=(n//opt['stride'] for n in pixels.shape[2:])
                for k,field in zip(labels,distance.cpu().numpy()):
                    if k:
                        np.save(work/f'{size}_{k}_distance.npy',field.reshape(len(opt['blocks']),h,w))
                    elif np.max(abs(field))>1.e-4:
                        raise ValueError('Nonzero self-distance')
                print(size,labels,flush=True)
    if gpu:
        meta['peak_torch_bytes']=torch.cuda.max_memory_allocated()
    write(work/'inference.json',meta)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
