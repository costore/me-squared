"""Restrict colour changes to local pigment edges that overshoot the photograph."""
import numpy as np
import cv2 as cv
from .common import ROOT,CP,read,write,digest
from .regions import smooth,blur
from .transport import LUMA

OPT=read(ROOT/'configs/glabella.json')
WORK=CP/'feedback'


class Unsupported(ValueError):
    pass


def chroma(im):
    return np.stack([im[:,:,0]-im[:,:,1],im[:,:,2]-im[:,:,1]],axis=2)


def correct(rgb,step,amount,opt=OPT):
    if (step.shape!=rgb.shape[:2]+(2,) or not 0.<=amount<=1.45 or
          not np.isfinite(step).all()):
        raise ValueError('Expected bounded, registered opponent values')
    val=np.dstack([step[:,:,0],np.zeros_like(step[:,:,0]),step[:,:,1]])*amount
    val-=(val@LUMA)[:,:,None]
    val*=np.minimum(1.,opt['limit']/np.maximum(1.e-8,abs(val).max(2)))[:,:,None]
    return np.clip(rgb+val,0.,1.).astype(rgb.dtype)


def detail(im,px,opt=OPT):
    a,b=opt['filter']
    return blur(im,px*a)-blur(im,px*b)


def unexplained(photo,current,pigment,mask,px,opt=OPT):
    if (current.shape!=photo.shape or photo.shape!=pigment.shape or
          mask.shape!=photo.shape[:2] or px<=.0):
        raise ValueError('Missing registered glabellar samples')
    over=detail(chroma(current)-chroma(photo),px,opt)
    supported=detail(chroma(pigment),px,opt)
    projection=np.sum(over*supported,axis=2)
    reliable=np.sum(supported**2,axis=2)
    # Project the visible residual onto only the excess pigment direction.
    alpha=np.clip(projection/(reliable+opt['noise']**2),0.,opt['fraction'])
    reduction=blur(supported*alpha[:,:,None],.91*px)
    # The band-pass has negative side lobes. Do not add their opposite
    # colour to a neighbour that already matches the photograph.
    raw=blur(chroma(current)-chroma(photo),1.26*px)
    align=np.clip(np.sum(raw*reduction,axis=2)/(np.sum(reduction**2,axis=2)+.17*opt['noise']**2),0.,1.)
    return -((mask*align)[:,:,None]*reduction).astype('f')


def context(src,view,opt=OPT):
    from .skin_phase import extent
    from .feedback import load_rgb
    from .raster import sample
    from .regions import masks,inflate
    from .evaluate import sample_regions
    from .palpebral import map_data
    path=WORK/'p170_uncovered/bare'
    rays=path/'lensless.npz'
    if not rays.is_file():
        raise Unsupported('No registered lensless image')
    ref=WORK/read(path/'source.json')['parent']
    if read(path/'test.json')['footprint']!=digest(rays):
        raise ValueError('Lensless glabella reference changed')
    if digest(src/'delta.npy')!=digest(ref/'delta.npy'):
        raise Unsupported('Different camera surface from the observed pigment')
    box=extent(view,opt['area_px'])
    x,y,r,t=box
    crop=np.s_[y:t,x:r]
    px=view['row']['face_width_px']/710.
    with np.load(rays) as z:
        uv,w=z['uv'][crop],z['weight'][crop]
    ms=masks(view)
    coverage=sample_regions(view)['skin'][crop].astype('f')
    coverage*=1.-inflate(ms['brow'][crop],opt['brow_margin']*px)
    coverage*=1.-inflate(np.maximum(ms['eyes'][crop],ms['frame'][crop]),opt['eye_margin']*px)
    yy,xx=np.mgrid[y:t,x:r]
    cx,cy=view['pts'][1,0],view['pts'][168,1]
    dx,dy=np.array(opt['centre'])*px
    rx,ry=np.array(opt['radii'])*px
    inside=1.-np.hypot((xx-cx-dx)/rx,(yy-cy+dy)/ry)
    anatomical=smooth(inside/opt['feather'])*coverage*w
    gate=blur(anatomical.astype('f'),px*3.4)*anatomical
    if np.sum(gate)<opt['minimum']:
        raise Unsupported('No evidence for an independent glabellar colour check')
    photo=view['rgb'][crop].astype('f')/255.
    now=load_rgb(src/'matched.png')[crop]
    tint=sample(map_data(src/'albedo.png'),uv)
    data=unexplained(photo,now,tint,gate,px,opt)
    # Score the complete patch and the affected colours separately.
    local=gate*smooth(blur(np.linalg.norm(data,axis=2),2.*px)/opt['noise'])
    if np.sum(local)<.2*opt['minimum']:
        raise Unsupported('Too little unambiguous pigment excess')
    return dict(box=box,px=px,ref=photo,current=now,tint=tint,step=data,uv=uv,w=w,weight=gate,
                local=local,projection=digest(rays),abscissa=xx)


def warp(ctx,tex,opt=OPT):
    from . import ray_map
    from .raster import sample
    from .lid_continuity import keep,divisions
    from .generate_textures import load_level
    uv=ctx['uv']
    loc=uv[ctx['weight']>0.]
    x,y=np.maximum(0,np.floor(loc.min(0)-8.)).astype(int)
    r,t=np.minimum(tex.shape[1::-1],np.ceil(loc.max(0)+8.)).astype(int)
    reg=(uv-[x,y]).astype('f')
    pos,w=ray_map.reverse(reg,ctx['w'],(t-y,r-x),reg.shape[:2],ray_map.OPT['uv_edge_texel_limit'])
    err=np.linalg.norm(sample(reg,pos)-np.indices((t-y,r-x),'f')[::-1].transpose(1,2,0),axis=2)
    gate=smooth((w-.64)/.31)*smooth((.52-err)/.36)
    _,_,q,coords=load_level(0,1)
    edges=divisions(q,coords,tex.shape[:2])
    iy,ix=np.nonzero(gate)
    gate[iy,ix]*=keep(np.column_stack([ix+x,iy+y]),edges)
    delta=sample(ctx['step'],pos,cv.INTER_CUBIC)*gate[:,:,None]
    active=np.linalg.norm(delta,axis=2)>.00042
    if np.sum(active)<opt['minimum']:
        raise Unsupported('No reliable texel coverage for the pigment residual')
    return [x,y,r,t],delta,dict(texels=int(active.sum()),error=np.percentile(err[active],[50,95,99.]),
            change_255=255.*np.percentile(np.linalg.norm(delta[active],axis=1),[50,95,99.]))


def chart(src,lab,view,opt=OPT):
    from .palpebral import map_data
    from . import pigment_delta
    from .generate_textures import png
    ctx=context(src,view,opt)
    tex=map_data(src/'albedo.png')
    box,delta,summary=warp(ctx,tex,opt)
    x,y,r,t=box
    original=tex[y:t,x:r].copy()
    trials=[dict(folder=str(src.relative_to(CP)),channels={})]
    for i,a in enumerate(opt['steps'][1:],1):
        tex[y:t,x:r]=correct(original,delta,a,opt)
        d=lab/'variants'/f'{i:02d}'
        proof=pigment_delta.export(src,d,'albedo',tex)
        trials.append(dict(folder=str(d.relative_to(CP)),channels=dict(albedo=proof)))
    png(lab/'map.png',np.vstack([original,tex[y:t,x:r]]))
    png(lab/'mask.png',np.dstack([ctx['local'],ctx['weight']*.6,np.linalg.norm(ctx['step'],axis=2)*60.]))
    doc=dict(source=src.name,projection=ctx['projection'],domain=box,controls=trials,area=ctx['box'],
             summary=summary,settings=opt)
    write(lab/'chart.json',doc)
    return doc


def measure(ctx,image,opt=OPT):
    px=ctx['px']
    d=chroma(image)-chroma(ctx['ref'])
    edges=detail(d,px,opt)
    lum=abs((image-ctx['ref'])@LUMA)
    stripe=(ctx['abscissa']//int(round(px*opt['block'])))%2
    out=[]
    for i in (0,1):
        weight=ctx['local']*(stripe==i)
        if weight.sum()<92.:
            raise Unsupported('Empty interleaved glabellar check')
        def mean(x):
            return float(np.average(x,weights=weight))
        out.append(dict(ripple=255.*np.sqrt(mean(np.sum(edges*edges,axis=2))),
                        colour=255.*mean(np.linalg.norm(d,axis=2)),luma=255.*mean(lum)))
    return out


def relight(ctx,image,opt=OPT):
    # No paired bare reference exists. Assess chromatic variation and retain the measured luminance texture.
    px=ctx['px']
    y=image@LUMA
    coarse=detail(chroma(image),px,opt)
    def rms(x,w):
        return float(255.*np.sqrt(np.average(x,weights=w)))
    return dict(ripple=rms(np.sum(coarse*coarse,axis=2),ctx['local']),
        luminance=255.*np.average(y,weights=ctx['weight']),
        detail=rms(np.square(y-blur(y,px*2.32)),ctx['weight']))


def passes(a,b,both=True,opt=OPT):
    g=opt['gate']
    return all(y['ripple']<x['ripple']*g['error'] and
               y['colour']<=x['colour']*g['ab'] and
               y['luma']<=x['luma']*g['lum']+.0001 for x,y in
               zip(a if both else a[:1],b if both else b[:1],strict=True))


def consistent(a,b,opt=OPT):
    g=opt['gate']
    limits=g['contrast']
    return (b['ripple']<a['ripple']*g['bare'] and
            limits[0]*a['detail']<b['detail']<limits[1]*a['detail'] and
            abs(a['luminance']-b['luminance'])<g['drift'])


def choose(scores,opt=OPT):
    ok=[i for i,b in enumerate(scores) if i and passes(scores[0],b,False,opt)]
    return min(ok,key=lambda i:scores[i][0]['ripple'],default=0)


def second(src,lab,view,rect,tests,opt=OPT,cpu=False):
    from .runtime import blender
    from .production_batches import on
    from .optical_series import check
    from .waterline import border
    from .exposure_cache import retain_cpu
    from .skin_transport import OPT as rig
    wh=list(view['rgb'].shape[1::-1])
    items=[dict(row,index=i,params=[i,True,False],bare=True,hide_brows=False)
           for i,row in enumerate(tests)]
    spec=dict(model=digest(src/'portrait.blend'),trials=items,box=rect,resolution=wh,
           border=border(rect,wh),optics='05 • Spectacles',shift=rig,**opt['repeat'])
    doc=lab/'plan.json'
    if not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Unexpected pigment relight')
    status=lab/'series.json'
    if not status.exists():
        blender('Bare skin check','probe_glabella','lighting',lab,file=src/'portrait.blend',
                log=lab/'cycles.log')
    records=read(status)
    if check(lab,records):
        for t,item in zip(items,records,strict=True):
            g=item['geometry']
            if (not g['bare'] or g['hide_brows'] or t['channels']!=g['channels'] or
                    g['neutral']!=len(rig['lamps'])):
                raise ValueError('Unverified glabellar colour under neutral lights')
        return lab
    if cpu:
        raise ValueError('Mixed processor results on relight')
    retain_cpu(lab)
    with on('CPU'):
        return second(src,lab/'cpu',view,rect,tests,opt,True)


def study(src,lab,view,opt=OPT):
    from . import pigment_delta
    from .feedback import load_rgb
    from .generate_textures import png
    info=chart(src,lab,view,opt)
    ctx=context(src,view,opt)
    trials=info['controls']
    box=ctx['box']
    series=pigment_delta.capture(src,lab/'tests',view,trials,box,opt['seed'],opt['samples'],((False,False),))
    x,y,r,t=box
    im=[load_rgb(series/f'{i:03d}.png')[y:t,x:r] for i in range(len(trials))]
    scores=[measure(ctx,u,opt) for u in im]
    for i,items in enumerate(scores):
        print('Residual colour',i,items,flush=True)
    i=choose(scores,opt)
    pack=dict(selected=i,trial=trials[i],paired=scores,verified=False,control=info['summary'],
        chart=digest(lab/'chart.json'),series=digest(series/'series.json'),
        scope='Second lighting condition tests the local stability of the material without a photo ground truth.')
    png(lab/'matched-set.png',np.vstack([ctx['ref'],*im]))
    if i and passes(scores[0],scores[i],True,opt):
        test=second(src,lab/'alternative',view,box,[trials[0],trials[i]],opt)
        alt=[load_rgb(test/f'{j:03d}.png')[y:t,x:r] for j in range(2)]
        values=[relight(ctx,u,opt) for u in alt]
        print('Under neutral lamps',values,flush=True)
        pack.update(verified=bool(consistent(*values,opt)),change=values,retest=digest(test/'series.json'))
        png(lab/'paired.png',np.vstack([np.hstack([im[0],im[i]]),np.hstack(alt)]))
    write(lab/'solution.json',pack)
    return pack


def proposal(parent,folder,cfg,view):
    """Reduce only unsupported pigment colour changes between the brows. Check both the original photograph and a second, lensless lighting arrangement. Do not change the sculpt or replace the skin texture."""
    from . import pigment_delta
    if not view.get('ann',{}).get('brows'):
        raise Unsupported('No photograph-specific brow landmarks')
    lab=folder/'test'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise Unsupported('The matched and relit colour tests did not agree')
    proof=pigment_delta.adopt(folder,parent,'albedo',result['trial'])
    cfg['native']=dict(glabella=dict(channels=dict(albedo=proof)))
    return dict(strength=OPT['steps'][result['selected']],projection=result['control'],
               change=result['change'],proof=digest(lab/'solution.json'))


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    from .analyze_photos import selected
    proof=read(folder/'prepared.json')['statistics']['channels']['albedo']
    lab=folder/'test'/parent.name
    info=read(lab/'solution.json')
    if (proof['source']!=digest(parent/'albedo.png') or proof['sha']!=digest(folder/'albedo.png') or
              not info['verified'] or info['chart']!=digest(lab/'chart.json')):
        raise ValueError('Unexpected native glabellar material')
    ctx=context(parent,selected()[0])
    x,y,r,t=ctx['box']
    scores=[measure(ctx,load_rgb(k/'matched.png')[y:t,x:r]) for k in (parent,folder)]
    d=consistency(parent,folder,before,after,['skin','brows','nose','eyes','head'])
    g=OPT['gate']
    ok=(passes(*scores) and consistent(*info['change']) and d['dino'][1]<=d['dino'][0]*g['dino']
         and d['aligned'][1]>=d['aligned'][0]-g['aligned'] and
         np.max(d['delta_e'][1,:3]-d['delta_e'][0,:3])<g['delta_e'])
    return bool(ok),dict(matched=scores,bare=info['change'],seams=proof['seams'],**d)


def main():
    from .native_pass import perform
    return perform('skin_phase','glabella','p191_glabella',proposal,criterion,
                   'front bare_face face eye left45 right45',Unsupported)


if __name__=='__main__':
    main()
