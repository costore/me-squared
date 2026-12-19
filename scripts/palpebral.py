"""Audit the perceived lower-lid transition on actual displaced lens paths."""
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/palpebral.json')
WORK=CP/'feedback'


def support(clear,mask):
    from .regions import smooth
    if clear.shape!=mask.shape or clear.ndim!=3 or clear.shape[-1]!=3:
        raise ValueError('Incompatible lid masks')
    head,eye,film=clear.transpose(2,0,1)
    lash=smooth((np.sum(clear-mask,axis=2)-.16)/.49)
    return dict(skin=head,globe=eye,film=film,lash=lash)


def improves(a,b,opt=OPT):
    return all(b[k]<a[k]*opt['guard'][k] for k in ('fit','held','excess','inner','edge','L','R'))


def probe(src,lab,view,key,control):
    from .runtime import blender
    from .waterline import border,window
    size=list(view['rgb'].shape[1::-1])
    rect=window(view['ann']['eyelids'],view['row']['face_width_px']/710.,size,OPT['probe'])
    req=dict(sha=digest(src/'portrait.blend'),version=src.name,options=control,
             size=size,box=rect,limits=border(rect,size),study=key)
    path=lab/'plan.json'
    results=lab/'results.json'
    if path.exists() and read(path)!=req:
        raise ValueError('Changed lid source')
    write(path,req)
    if not results.is_file():
        blender('Lids '+key,'probe_palpebral',lab,file=src/'portrait.blend',log=lab/'cycles.log')
    log=read(results)
    if (len(log)!=len(control.get('steps',[0,1])) or any(
        row['source']!=digest(path) or row['sha']!=digest(lab/f'{i:02d}.png') or row['index']!=i
            for i,row in enumerate(log))):
        raise ValueError('Missing or stale lid proof')
    return log


def capture(src,lab,view,opt=OPT):
    from .waterline import lines,LUMA,load_rgb,sample
    clear=probe(src,lab/'masks',view,'masks',opt['probe'])
    other=probe(src,lab/'illumination',view,'light',opt['light'])
    rgb=view['rgb']
    coords=[lines(v,view['row']['face_width_px']/710.) for v in view['ann']['eyelids']]
    by_side={}
    for side,band in zip('RL',coords,strict=True):
        def fetch(path):
            return sample(load_rgb(path),band['coords'])
        bits=support(*[fetch(lab/f'masks/{i:02d}.png') for i in range(2)])
        frames=np.stack([fetch(lab/f'illumination/{i:02d}.png')@LUMA for i in range(len(other))])
        y=sample(rgb.astype('f')/255.,band['coords'])@LUMA
        w=band['w']*(~band['held'][:,None])*(band['d']>0.)*(band['d']<5.)
        def calc(img):
            return np.average(img,weights=w)
        by_side[side]=dict(support={k:calc(a) for k,a in bits.items()},reference=calc(y),
            study=[dict(gray=calc(a),mae=calc(abs(a-y)),step=c) for c,a in zip(opt['light']['steps'],frames,strict=True)])
    write(lab/'light.json',by_side)
    return by_side
