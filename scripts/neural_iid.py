"""Offline-only Marigold IID lighting inference in the local Torch interpreter."""
import os,sys,json,time,hashlib
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline


def run(target,work,device):
    start=time.perf_counter()
    conf=json.loads((Path(__file__).resolve().parents[1]/'configs/pipeline.json').read_text())
    if __package__:
        from .vision_tasks import traits
    else:
        from vision_tasks import traits
    task,channels=traits(target.name)
    normals=task=='normals'
    opts=conf[task]
    gpu=device!='cpu' and torch.cuda.is_available()
    device='cuda' if gpu else 'cpu'
    dtype=torch.float16 if gpu else torch.float32
    torch.set_num_threads(min(os.cpu_count(),int(os.getenv('PORTRAIT_INFERENCE_THREADS','12'))))
    print('Computing intrinsic decomposition',device,dtype,flush=True)
    cls=MarigoldNormalsPipeline if normals else MarigoldIntrinsicsPipeline
    pipe=cls.from_pretrained(
        str(target),torch_dtype=dtype,variant='fp16',
        use_safetensors=True,local_files_only=True).to(device)
    pipe.set_progress_bar_config(disable=True)
    def progress(module,inputs):
        print('Running',module.__class__.__name__,tuple(inputs[0].shape) if inputs else '-',round(time.perf_counter()-start,2),flush=True)
    for layer in (pipe.unet,pipe.vae.encoder,pipe.vae.decoder):
        layer.register_forward_pre_hook(progress)
    stats=[]
    for k in ('observed','rendered'):
        image=Image.open(work/(k+'.png')).convert('RGB')
        sha=hashlib.sha256((work/(k+'.png')).read_bytes()).hexdigest()
        for i,size in enumerate(opts['resolutions']):
            seed=conf['seed']+i
            filename=k+'_'+str(i)
            path=work/(filename+'.npy')
            p=work/(filename+'.json')
            request=dict(index=i,size=size,seed=seed,steps=opts['steps'],image_sha=sha)
            if (path.exists() and p.exists() and json.loads(p.read_text())==request):
                stats.append(dict(key=k,index=i,cache=True))
                continue
            t=time.perf_counter()
            with torch.inference_mode():
                raw=pipe(image,processing_resolution=size,batch_size=1,
                         num_inference_steps=opts['steps'],output_type='np',
                         generator=torch.Generator(device=device).manual_seed(seed)).prediction
            pred=raw.astype(np.float32)
            if not np.isfinite(pred).all() or pred.shape!=(channels,image.height,image.width,3):
                raise ValueError('Nonfinite or unexpected IID result')
            if np.std(pred[0])<.006:
                raise ValueError('Flat response')
            np.save(path,pred.astype(np.float16))
            p.write_text(json.dumps(request))
            stats.append(dict(key=k,index=i,cache=False,elapsed_s=time.perf_counter()-t,
                         median=np.median(pred,axis=(1,2)).tolist()))
            print(stats[-1],flush=True)
    report=dict(inputs=stats,model=target.name,backend=torch.cuda.get_device_name(0) if gpu else 'CPU',
        hip=torch.version.hip,torch=torch.__version__,gpu_peak_bytes=torch.cuda.max_memory_allocated() if gpu else None,
        seconds=time.perf_counter()-start)
    (work/'network.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
