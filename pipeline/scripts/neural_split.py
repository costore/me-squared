"""Optional research-only SPLiT adapter. No network access or unpickled code from model checkpoints."""
import sys,os,time,json
from pathlib import Path
import numpy as np
import torch


def run(cache,folder,device):
    sys.path.insert(0,str(cache))
    from models.intrinsic_networks import I2ANNet,IAN2DSNet
    torch.set_num_threads(min(12,os.cpu_count()))
    gpu=(device!='cpu' and torch.cuda.is_available())
    device=torch.device('cuda' if gpu else 'cpu')
    start=time.monotonic()
    models=[]
    for key,network in [('AN',I2ANNet),('DS',IAN2DSNet)]:
        model=network(base_filters=48)
        state=torch.load(cache/('intrinsic_decom_f_'+key+'.pth'),map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'],strict=True)
        model.to(device).eval()
        models.append(model)
        del state
    req=json.loads((folder/'requests.json').read_text())
    records=[]
    for request in req:
        name=request['key']
        out=folder/(name+'.npz')
        meta=folder/(name+'.json')
        if out.is_file() and meta.is_file() and json.loads(meta.read_text())==request:
            records.append(dict(input=name,cache=True))
            continue
        data=np.load(folder/(name+'.npy'))
        tensor=torch.from_numpy(data.transpose(2,0,1).copy()[None]).float().to(device)
        inputs=dict(face=tensor[:,:3],mask=tensor[:,3:])
        with torch.inference_mode():
            first=models[0](inputs)
            second=models[1]({**inputs,**first})
            estimates={key:a[0].permute(1,2,0).cpu().numpy().astype('f') for key,a in {**first,**second}.items()}
        if not all(np.isfinite(a).all() and a.shape==data[:,:,:3].shape for a in estimates.values()):
            raise ValueError('Invalid output tensor')
        np.savez(out,**estimates)
        meta.write_text(json.dumps(request))
        records.append(dict(input=name,cache=False,elapsed=round(time.monotonic()-start,2)))
        print(name,records[-1],flush=True)
    info=dict(device=torch.cuda.get_device_name(0) if gpu else 'CPU',architecture='SPLiT AN + DS',
            weights_only=True,torch=torch.__version__,hip=torch.version.hip,records=records,
            total_seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated() if gpu else 0)
    (folder/'network.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
