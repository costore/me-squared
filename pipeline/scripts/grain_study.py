"""Measure reproducible detail and incoherent renderer noise at a physical camera magnification."""
import numpy as np
from .common import ROOT,CP,OUT,digest,read,write
OPT=read(ROOT/'configs/grain-study.json')


def band(a,b,c,d,opt=OPT):
    """Cross-power between independent seeds to avoid scoring a noisy pixel as a pore."""
    dot=lambda x,y:float(np.mean(x*y,dtype='d'))
    def repeat(x,y):
        stable=dot(x,y)
        bound=(dot(x,x)*dot(y,y))**.5
        return stable,stable/max(1.e-18,bound),.5*dot(x-y,x-y)
    ref,correl,s0=repeat(a,b)
    value,quality,s1=repeat(c,d)
    trust=min(correl,quality)>=opt['min_repeatability'] and min(ref,value)>1.e-13
    xy=.5*(dot(a,d)+dot(b,c))
    return dict(stable=bool(trust),reference=ref,signal=value,reference_noise=s0,scatter=s1,
             coherence=quality,reference_coherence=correl,transfer=xy/ref if trust else None,
             relative_power=value/ref if trust else None,noise=s1/ref if trust else None,
             fidelity=xy/(ref*value)**.5 if trust else None)


def spectrum(a,b,c,d,opt=OPT):
    import cv2 as cv
    margin=opt['trim']
    if any(x.shape!=a.shape or x.ndim!=2 or min(x.shape)<2*margin+12 or
           not np.isfinite(x).all() for x in (a,b,c,d)):
        raise ValueError('Missing or unregistered grain data')
    def components(x):
        result=[]
        x=x.astype('d')
        for l,h in opt['bands_px']:
            v=cv.GaussianBlur(x,(0,0),l)-cv.GaussianBlur(x,(0,0),h)
            v=v[margin:-margin,margin:-margin]
            result.append(v-v.mean())
        return result
    return [band(*row,opt) for row in zip(*map(components,(a,b,c,d)),strict=True)]


def expose(scene,folder,opt=OPT):
    from .runtime import blender
    from .production_batches import on
    meta=folder/'plan.json'
    data=dict(scene=digest(scene),config=opt,scripts={f:digest(ROOT/'scripts'/(f+'.py'))
              for f in ['macro_focus','probe_grain_study','plates','render']})
    if not meta.is_file():
        write(meta,data)
    if read(meta)!=data:
        raise ValueError('Changed grain study')
    finished=folder/'done.json'
    if not finished.is_file():
        # Long sequences require identical devices and cannot mix GPU fallback results.
        with on('CPU'):
            blender('Paired macro camera study','probe_grain_study',folder,file=scene,log=folder/'cycles.log')
    return finished


def analyse(folder,opt=OPT):
    import cv2 as cv
    from .transport import LUMA
    from .generate_textures import png
    doc=folder/'plan.json'
    meta=read(folder/'done.json')
    if read(doc)['config']!=opt or meta['plan']!=digest(doc):
        raise ValueError('Different chart or sensor')
    images=[]
    result=[]
    for k,box in enumerate(opt['regions']):
        data={}
        imageset=[]
        for name in opt['observations']:
            pair=[]
            for seed in opt['seeds']:
                path=folder/f'{k}_{name}_{seed}.png'
                receipt=read(path.with_suffix('.json'))
                row=receipt['exposure']
                if (receipt['sha']!=digest(path) or receipt['device']!=meta['device'] or
                       row['seed']!=seed or row['mode']!=name or row['crop']!=box or
                       row['plan']!=digest(doc) or row['sensor']!=opt['width']):
                    raise ValueError('Unmatched macro camera or crop')
                src=cv.imread(str(path),-1)
                if src is None or src.shape!=(box[3]-box[1],box[2]-box[0],3) or src.dtype!=np.uint16:
                    raise ValueError('Invalid 4K crop')
                pair.append(src[:,:,::-1].astype('f')/65535.)
            if len(pair)!=2 or len(set(opt['seeds']))!=2:
                raise ValueError('Need two independent seeds')
            imageset.append(np.mean(pair,axis=0))
            data[name]=[img@LUMA for img in pair]
        images.append(np.hstack(imageset))
        info={name:spectrum(*data['raw'],*pair,opt) for name,pair in data.items()}
        result.append(info)
        print(k,{k:[round(x['transfer'],3) if x['stable'] else None for x in v] for k,v in info.items()})
    png(folder/'exposures.png',np.vstack(images))
    write(folder/'evidence.json',dict(regions=result,plan=digest(doc),outputs=digest(folder/'exposures.png')))
    return result


def study(src,lab,view=None,opt=OPT):
    folder=lab/src.name if lab.name!=src.name else lab
    expose(OUT/'reviews'/src.name/'digital_human.blend',folder,opt)
    return analyse(folder,opt)


if __name__=='__main__':
    import sys
    name=sys.argv[1]
    study(CP/'feedback'/name,CP/'rehearsal/grain')
