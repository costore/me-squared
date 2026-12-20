"""Local functional FBCNN inference, colour model, flexible blind setting.

Adapted from the network design in Jiang, Zhang & Timofte (ICCV 2021),
https://github.com/jiaxi-jiang/FBCNN/blob/54d1831927506b3247e2d4d245abb4f4dab1a1cd/models/network_fbcnn.py
Apache 2.0. See licenses/FBCNN-Apache.txt. This version uses the official
tensors directly with functional operators, validates their names and size,
and only runs inference on local, aligned patches. No model code is downloaded.
"""
import sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .common import MODELS,read,digest,write
from .codec_prior import join


def load(path,device):
    params=torch.load(path,map_location='cpu',weights_only=True)
    if (len(params)!=184 or sum(t.numel() for t in params.values())!=71921796 or
           not all(t.dtype==torch.float32 for t in params.values())):
        raise ValueError('Unknown FBCNN colour network')
    return {k:t.to(device) for k,t in params.items()}


def run(weights,image):
    def parameters(k):
        return weights[k+'.weight'],weights[k+'.bias']
    def conv(key,data):
        return F.conv2d(data,*parameters(key),padding=1)
    def residual(data,key,start=0,gain=None,bias=None):
        for i in range(start,start+4):
            op=key+'.'+str(i)+'.res.'
            value=conv(op+'2',F.relu(conv(op+'0',data)))
            data=data+(value if gain is None else gain*value+bias)
        return data
    def linear(key,x):
        return F.linear(x,*parameters(key))
    h,w=image.shape[-2:]
    x=F.pad(image,(0,(-w)%8,0,(-h)%8),mode='replicate')
    x=conv('m_head',x)
    stage=[x]
    for level in '123':
        key='m_down'+level
        x=F.conv2d(residual(x,key),*parameters(key+'.4'),stride=2)
        stage.append(x)
    mid=residual(x,'m_body_encoder')
    q=F.adaptive_avg_pool2d(residual(mid,'qf_pred'),1).flatten(1)
    q=F.relu(linear('qf_pred.6',q))
    q=F.relu(linear('qf_pred.8',q))
    severity=linear('qf_pred.10',q).sigmoid()
    context=severity
    for k in '024':
        context=F.relu(linear('qf_embed.'+k,context))
    x=residual(mid,'m_body_decoder')
    for level in '321':
        gain=linear('to_gamma_'+level+'.0',context).sigmoid()[:,:,None,None]
        offset=linear('to_beta_'+level+'.0',context).tanh()[:,:,None,None]
        key='m_up'+level
        x=F.conv_transpose2d(x+stage[int(level)],*parameters(key+'.0'),stride=2)
        x=residual(x,key,1,gain,offset)
    return conv('m_tail',x+stage[0])[:,:,:h,:w],1.-severity


def main(folder,backend):
    job=folder/'inference_request.json'
    request=read(job)
    rgb=np.load(folder/'context.npy',allow_pickle=False)
    path=MODELS/'fbcnn'/request['weights']['name']
    if request['model']!=digest(path):
        raise ValueError('Unverified pretrained network')
    torch.set_num_threads(request['threads'])
    hip=backend=='HIP' and torch.version.hip and torch.cuda.is_available()
    device='cuda' if hip else 'cpu'
    with torch.inference_mode():
        state=load(path,device)
        pieces=[]
        report=[]
        for i,(x,y,r,b) in enumerate(request['tiles']):
            image=rgb[y:b,x:r].copy()
            start=time.monotonic()
            inputs=torch.from_numpy(image).permute(2,0,1)[None].to(device,dtype=torch.float32)/255.
            restored,quality=run(state,inputs)
            result=restored[0].permute(1,2,0).cpu().numpy()
            q=float(quality)
            if (not np.isfinite(result).all() or np.mean(abs(result-image.astype('f')/255.))>.15 or
                    not 0.<q<=1.):
                raise ValueError('Unexpected codec estimate')
            pieces.append(result)
            report.append(dict(index=i,quality=q,seconds=time.monotonic()-start))
            print(report[-1],flush=True)
    merged=join(pieces,request['tiles'],rgb.shape,request['halo'])
    out=folder/'estimated.npy'
    np.save(out,merged)
    write(folder/'inference.json',dict(sha=digest(out),request_sha=digest(job),
        device=torch.cuda.get_device_name() if hip else 'CPU',torch=torch.__version__,
        hip=torch.version.hip,gpu_peak_bytes=torch.cuda.max_memory_allocated() if hip else 0,
        quality=np.median([r['quality'] for r in report]),tiles=report))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
