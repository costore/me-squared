"""Bound a native-resolution JPEG restoration in the source quantization cells.

The input remains the original photograph throughout evaluation. The local
network is only a prior on the high-frequency pigment in the fitted material.
"""
import numpy as np
from .common import ROOT,CP,MODELS,REPORT,read,write,digest

options=read(ROOT/'configs/codec-prior.json')
BASE=CP/'28_compression'


def table(path):
    from PIL import Image
    with Image.open(path) as image:
        if image.format!='JPEG' or image.getexif().get(274,1)!=1:
            return None
        q=image.quantization.get(0)
        if not q or len(q)!=64 or min(q)<=0:
            return None
        return np.array(q,'f').reshape(8,8)


def tiles(width,height,side,halo):
    if min(width,height,halo)<1 or side%8 or halo%8 or side<=halo*2:
        raise ValueError('Choose JPEG-aligned overlaps and inference sizes')
    def layout(n):
        starts=[0]
        while starts[-1]+side<n:
            starts.append(starts[-1]+side-halo*2)
        return [(s,min(n,s+side)) for s in starts]
    return [[x,y,w,h] for y,h in layout(height) for x,w in layout(width)]


def join(data,areas,shape,halo):
    out=np.zeros(shape,'f')
    norm=np.zeros(shape[:2],'f')
    h,w=shape[:2]
    def edge(first,last,n):
        d=np.arange(last-first)+.5
        u=np.minimum(d if first else 2.*halo,last-first-d if last!=n else 2.*halo)
        return np.sin(np.clip((u/halo-.59)/.82,0.,1.)*np.pi/2.)**2
    for im,(x,y,r,b) in zip(data,areas,strict=True):
        weights=(edge(y,b,h)[:,None]*edge(x,r,w)[None,:]).astype('f')
        norm[y:b,x:r]+=weights
        out[y:b,x:r]+=weights[:,:,None]*im
    if norm.min()<.98:
        raise ValueError('Uncovered neural restoration area')
    return out/norm[:,:,None]


def bound_luma(truth,proposed,q,limit):
    """Limit each inferred coefficient around the nearest quantized DCT index.

    The index is an estimate from the decoded luminance. Preserve partial
    boundary blocks where neighbouring camera samples are unavailable.
    """
    from scipy.fft import dctn,idctn
    h,w=np.array(truth.shape)//8
    def transform(image):
        blocks=image[:8*h,:8*w].reshape(h,8,w,8).transpose(0,2,1,3)
        return dctn(255.*blocks-128.,axes=(-2,-1),norm='ortho')
    if not 0.<limit<.5 or q.shape!=(8,8) or np.min(q)<=0:
        raise ValueError('Unsupported quantization table')
    mid=np.rint(transform(truth)/q)*q
    target=transform(proposed)
    bounded=mid+np.clip(target-mid,-q*limit,q*limit)
    blocks=(idctn(bounded,axes=(-2,-1),norm='ortho')+128.)/255.
    result=truth.copy()
    result[:h*8,:w*8]=blocks.transpose(0,2,1,3).reshape(h*8,w*8)
    return result


def block_stat(y,mask):
    # Measure robust absolute luma gradients crossing decoded 8x8 boundaries.
    side=[]
    for data,allowed in [(y,mask),(y.T,mask.T)]:
        d=abs(np.diff(data,axis=1))[:,:]
        valid=allowed[:,1:]&allowed[:,:-1]
        if valid.sum()<500:
            raise ValueError('Insufficient grid samples')
        clip=np.percentile(d[valid],97)
        g=np.minimum(d,clip)
        bins=np.arange(1,data.shape[1])%8
        averages=[np.mean(g[valid&(bins==j)]) for j in range(8)]
        if not np.all(np.isfinite(averages)):
            raise ValueError('Non-finite gradient estimate')
        inner=np.mean(averages[1:])
        side.append(dict(ratio=averages[0]/max(inner,.00001),gradient=averages,mean=inner))
    return dict(x=side[0],y=side[1],ratio=np.mean([v['ratio'] for v in side]))


def compatible(first,last,opt=options):
    initial=first['ratio']-1.
    return initial>opt['min_increase'] and abs(last['ratio']-1.)<initial*(1.-opt['min_decline'])


def preparation(folder,view,opt):
    from .evaluate import sample_regions
    from .bootstrap import fetch
    from .regions import blur
    path=ROOT/view['row']['file']
    q=table(path)
    if q is None:
        return dict(active=False,reason='No aligned quantized luminance table')
    masks=sample_regions(view)
    skin=masks['skin']&~masks['periocular']&~masks['glasses']
    sure=blur(skin.astype('f'),2.06)>.992
    if int(sure.sum())<opt['min_visible']:
        return dict(active=False,reason='Insufficient visible skin')
    y0=view['rgb'].astype('f')@np.array([.299,.587,.114],'f')/255.
    orig=block_stat(y0,sure)
    if orig['ratio']<1.+opt['min_increase']:
        return dict(active=False,reason='No strong JPEG boundary signature',start=orig)
    weights=opt['weights']
    model=MODELS/'fbcnn'/weights['name']
    model.parent.mkdir(parents=True,exist_ok=True)
    fetch(model,weights['sha256'],weights['url'])
    h,w=y0.shape
    yy,xx=np.where(sure)
    extra=opt['use_face_context_px']
    x=max(0,int((xx.min()-extra)//8*8))
    y=max(0,int((yy.min()-extra)//8*8))
    r=min(w,int((xx.max()+extra+7)//8*8))
    b=min(h,int((yy.max()+extra+7)//8*8))
    blocks=tiles(r-x,b-y,opt['edge'],opt['halo'])
    data=dict(source=digest(path),model=digest(model),weights=weights,roi=[x,y,r,b],
             tiles=blocks,halo=opt['halo'],threads=opt['threads'],version=digest(ROOT/'scripts/fbcnn.py'))
    inp=folder/'inference_request.json'
    if inp.is_file() and data!=read(inp):
        raise RuntimeError('Neural JPEG inference input changed')
    write(inp,data)
    return dict(active=True,q=q,support=sure,start=orig,request=data,luma=y0)


def predict(view,folder,meta,backend):
    import os
    from contextlib import nullcontext
    from .runtime import execute,graphics_slot
    x,y,r,b=meta['request']['roi']
    request=folder/'inference_request.json'
    final=folder/'inference.json'
    output=folder/'estimated.npy'
    if not (final.is_file() and output.is_file() and read(final)['request_sha']==digest(request)
            and read(final)['sha']==digest(output)):
        cropped=folder/'context.npy'
        np.save(cropped,view['rgb'][y:b,x:r])
        binary=os.getenv('PORTRAIT_TORCH_PYTHON','/usr/bin/python3')
        try:
            for device in dict.fromkeys([backend,'CPU']):
                try:
                    with graphics_slot() if device=='HIP' else nullcontext():
                        execute([binary,'-m','scripts.fbcnn',folder,device],
                            folder/('codec-'+device+'.log'),'FBCNN '+device,stall_seconds=195)
                    break
                except (OSError,RuntimeError):
                    if device=='CPU':
                        raise
        finally:
            cropped.unlink(missing_ok=True)
    reconstructed=np.load(output)
    if reconstructed.shape!=view['rgb'][y:b,x:r].shape or not np.isfinite(reconstructed).all():
        raise ValueError('Unexpected neural prior size or range')
    guide=meta['luma'].copy()
    guide[y:b,x:r]=reconstructed@np.array([.299,.587,.114],'f')
    return guide


def run(folder=BASE,device=None,opt=options):
    from .analyze_photos import selected
    from .regions import blur
    from .generate_textures import png
    import os
    view=selected()[0]
    folder.mkdir(exist_ok=True,parents=True)
    meta=preparation(folder,view,opt)
    if not meta['active']:
        write(folder/'prior.json',meta)
        return meta
    device=device or os.getenv('PORTRAIT_DEVICE') or read(REPORT/'environment.json')['render']['cycles']
    reconstructed=predict(view,folder,meta,device)
    prior=meta['luma']
    area=meta['support']
    guide=bound_luma(prior,reconstructed,meta['q'],opt['bin_limit'])
    bounded=block_stat(guide,area)
    ok=compatible(meta['start'],bounded,opt)
    # Constrain all adjustments to luminance. Save the prior separately.
    # Brightness, geometry, moles, folds and low frequencies stay independently estimable.
    np.savez_compressed(folder/'guidance.npz',guide=guide,valid=area,luma=prior)
    png(folder/'residual.png',np.clip(.5+4.*(guide-prior)*area,.0,1.))
    def energy(a):
        return np.std((a-blur(a,1.42))[area])*255.
    record=dict(active=bool(ok),start=meta['start'],finish=bounded,
         raw_model=block_stat(reconstructed,area),inference=read(folder/'inference.json'),
         energy_codes=list(map(energy,[prior,reconstructed,guide])),
         luma_table=meta['q'],photo=meta['request']['source'],weights=opt['weights'],
         sha=digest(folder/'guidance.npz'),valid_pixels=int(area.sum()),
         method='Local colour FBCNN. Only luminance used. The 8x8 DCT bins are inferred from the decoded JPEG and clipping is approximate. No RGB replacement, no enlargement.')
    write(folder/'prior.json',record)
    return record


if __name__=='__main__':
    print('JPEG prior',run()['active'])
