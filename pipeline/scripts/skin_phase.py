"""Recover supported pigment phase from local cross spectra in the matched camera."""
import numpy as np
import cv2 as cv
from .common import ROOT,CP,read,write,digest
from .regions import blur,smooth
from .transport import LUMA

OPT=read(ROOT/'configs/skin-phase.json')
WORK=CP/'feedback'


class Unavailable(ValueError):
    pass


def inverse(pigment,fitted,goal,px,opt=OPT):
    """Wiener inverse in overlapping local windows. Inputs are log intensities."""
    from scipy.ndimage import gaussian_filter
    if (pigment.ndim!=2 or fitted.shape!=pigment.shape or goal.shape!=pigment.shape
          or min(goal.shape)<48 or not .0<px<=6. or
          not all(np.isfinite(v).all() for v in (pigment,fitted,goal))):
        raise ValueError('Expected registered finite luminances with a valid scale')
    size=max(40,2*int(round(opt['tile']*px/2)))
    hop=max(8,int(round(px*opt['hop'])))
    cut=size//2
    frequency=np.fft.fftfreq(size)*px
    r=np.hypot(frequency[:,None],frequency[None,:])
    a,b,c,d=opt['attenuation']
    band=smooth((r-a)/(b-a))*smooth((d-r)/(d-c))
    win=np.sqrt(np.outer(np.hanning(size),np.hanning(size)))
    def extended(x):
        return np.pad(x-blur(x,px*3.8),cut,mode='reflect')
    x,y,e=map(extended,(pigment,fitted,goal-fitted))
    weights=np.zeros_like(x,dtype=float)
    out=np.zeros_like(weights)
    def avg(t):
        return gaussian_filter(t,opt['neighbors'],mode='wrap')
    quality=[]
    for i in range(0,goal.shape[0],hop):
        for j in range(0,goal.shape[1],hop):
            ix=np.s_[i:i+size,j:j+size]
            A,B,R=np.fft.fft2([win*v[ix] for v in (x,y,e)])
            # For the transfer B=HA, E[A B*]/E[B B*] estimates 1/H.
            cross=avg(A*B.conjugate())
            source=avg(abs(A)**2)
            observed=avg(abs(B)**2)
            coherence=abs(cross)**2/np.maximum(1.e-10,source*observed)
            lo,hi=opt['coherence']
            gate=smooth((coherence-lo)/(hi-lo))
            denom=observed+opt['regularize']**2*source+.000018
            correction=band*gate*cross/denom*R
            out[ix]+=np.fft.ifft2(correction).real*win
            weights[ix]+=win*win
            quality.append(np.average(coherence,weights=band))
    val=(out/np.maximum(weights,1.e-10))[cut:-cut,cut:-cut]
    limit=opt['max_log']
    val=val-blur(val,3.07*px)
    st=dict(tiles=len(quality),coherence=np.percentile(quality,[10,50,90]),
         before_clip_rms=np.sqrt(np.mean(val**2)),clip=np.mean(abs(val)>limit))
    return np.clip(val,-limit,limit).astype('f'),st


def measure(source,goal,sample,mask,px):
    """Use both the raw photograph and conservative JPEG estimate at native resolution."""
    if mask.shape!=goal.shape or source.shape!=mask.shape or sample.shape!=mask.shape or mask.sum()<100.:
        raise ValueError('Insufficient registered samples')
    def mean(x):
        return float(np.average(x,weights=mask))
    def rms(x):
        return np.sqrt(max(1.e-14,mean(x*x)))
    def components(x):
        q=[blur(x,t*px) for t in [0.,.79,1.57,3.04]]
        return [a-b for a,b in zip(q,q[1:])]
    bands=[]
    for x,y,z in zip(*(components(im) for im in (source,goal,sample))):
        bands.append(dict(corr=mean(x*z)/(rms(x)*rms(z)),source=rms(x),goal=rms(y),
            rendered=rms(z),error=rms(x-z),prior_error=rms(y-z)))
    def high(a):
        return a-blur(a,px*2.28)
    return dict(bands=bands,drift=mean(sample-source),residual=rms(high(source-sample)),
        prior_error=rms(high(goal-sample)),contrast=rms(high(sample))/rms(high(source)),
        spectral=np.mean([abs(np.log(t['rendered']/t['goal'])) for t in bands]))


def better(a,b,opt=OPT):
    g=opt['criteria']
    return bool(b['residual']<=a['residual']*g['residual'] and
          b['prior_error']<=a['prior_error']*g['residual'] and
          b['bands'][0]['corr']>=a['bands'][0]['corr']+g['corr'] and
          b['spectral']<=max(.038,a['spectral']*g['spectral']) and
          g['contrast'][0]<=b['contrast']<=g['contrast'][1] and
          abs(a['drift']-b['drift'])<=g['drift'])


def confidence(valid,px,opt=OPT):
    if valid.ndim!=2 or px<=.0:
        raise ValueError('Invalid camera mask')
    inside=(valid>.78).astype('u1')
    inside[[0,-1],:]=inside[:,[0,-1]]=0
    d=cv.distanceTransform(inside,cv.DIST_L2,5)/px
    return smooth((d-opt['guard_px']*.41)/opt['fade'])


def repaint(rgb,delta,amount,opt=OPT):
    if (rgb.shape!=(*delta.shape,3) or not np.isfinite(amount) or not 0.<=amount<1.8 or
          not np.isfinite(delta).all()):
        raise ValueError('Unsupported log-reflectance step')
    mod=(delta*amount).clip(-opt['max_log'],opt['max_log'])
    return np.clip(rgb*np.exp(mod[:,:,None]),0.,1.).astype(rgb.dtype)


def extent(view,offset):
    h,w=view['rgb'].shape[:2]
    dx,dy,ux,uy=np.array(offset)*view['row']['face_width_px']/710.
    cx=view['pts'][1,0]
    cy=view['pts'][168,1]
    return np.clip(np.rint([cx-dx,cy-dy,cx+ux,cy-uy]),0,[w,h,w,h]).astype(int).tolist()


def inputs(src,view,opt=OPT):
    from .codec_prior import BASE
    from .evaluate import sample_regions
    from .feedback import load_rgb
    path=WORK/'p170_uncovered/bare'
    rays=path/'lensless.npz'
    if not rays.is_file() or not (BASE/'prior.json').is_file():
        raise Unavailable('No unoccluded skin registration or JPEG evidence')
    parent=read(path/'source.json')['parent']
    meta=read(BASE/'prior.json')
    if not meta['active'] or digest(WORK/parent/'delta.npy')!=digest(src/'delta.npy'):
        raise Unavailable('The calibrated sculpt or JPEG prior is unavailable')
    if (read(path/'test.json')['footprint']!=digest(rays) or meta['photo']!=view['row']['sha256'] or
          digest(BASE/'guidance.npz')!=meta['sha']):
        raise ValueError('Unrecognised skin reference')
    rect=extent(view,opt['area_px'])
    a,b,c,d=rect
    crop=np.s_[b:d,a:c]
    px=view['row']['face_width_px']/710.
    with np.load(rays) as z:
        uv,w=z['uv'][crop],z['weight'][crop]
    with np.load(BASE/'guidance.npz') as z:
        photo,guide,sure=[z[k][crop] for k in ('luma','guide','valid')]
    valid=sample_regions(view)['skin'][crop]*w*sure
    fade=confidence(valid,px,opt)
    if (fade>.8).sum()<opt['min_support']:
        raise Unavailable('Limited unoccluded forehead')
    ref=view['rgb'][crop].astype('f')@LUMA/255.
    goal=np.log(np.maximum(.04,ref))+opt['prior']*np.log(np.maximum(.04,guide)/np.maximum(.04,photo))
    render=load_rgb(src/'matched.png')[crop]@LUMA
    return dict(box=rect,uv=uv,w=w,px=px,weight=fade,truth=np.log(np.maximum(.04,ref)),
                goal=goal,fitted=np.log(np.maximum(.04,render)),projection=digest(rays),prior=meta['sha'])


def compensate(goal,px,opt=OPT):
    # A prior crop measured ~0.88 relative fine contrast and ~0.94 at the next octave.
    # Compensate the filtered camera transfer in the inverse target only.
    # Both camera evaluations always use the unchanged input and bounded JPEG prior.
    c=opt.get('fine_transfer')
    if not c:
        return goal.copy()
    if not 0.<=c['gain']<=.29 or c['radius']<=0.:
        raise ValueError('Invalid in-band transfer')
    return goal+c['gain']*(goal-blur(goal,c['radius']*px))


def remap(tex,ctx,opt=OPT):
    from . import ray_map
    from .raster import sample
    from .lid_continuity import keep,divisions
    from .generate_textures import load_level
    uv=ctx['uv']
    px=ctx['px']
    sample_log=np.log(np.maximum(.04,sample(tex,uv)@LUMA))
    delta,statistics=inverse(sample_log,ctx['fitted'],compensate(ctx['goal'],px,opt),px,opt)
    loc=uv[ctx['weight']>0.]
    a,b=np.maximum(0,np.floor(loc.min(0)-8.)).astype(int)
    c,d=np.minimum(tex.shape[1::-1],np.ceil(loc.max(0)+8.)).astype(int)
    reg=(uv-[a,b]).astype('f')
    pos,trust=ray_map.reverse(reg,ctx['w'],(d-b,c-a),reg.shape[:2],ray_map.OPT['uv_edge_texel_limit'])
    err=np.linalg.norm(sample(reg,pos)-np.indices((d-b,c-a),'f')[::-1].transpose(1,2,0),axis=2)
    gate=smooth((trust-.65)/.28)*smooth((.45-err)/.29)*sample(ctx['weight'],pos)
    _,_,q,coords=load_level(0,1)
    edge=divisions(q,coords,tex.shape[:2])
    iy,ix=np.nonzero(gate)
    gate[iy,ix]*=keep(np.column_stack([ix+a,iy+b]),edge)
    if np.sum(gate>0.)<opt['min_support']:
        raise Unavailable('Insufficient reciprocal texel centres')
    edits=gate*sample(delta,pos,cv.INTER_CUBIC)
    edits-=gate*edits.sum()/max(gate.sum(),1.)
    active=gate>.1
    statistics.update(reciprocal=np.percentile(err[active],[50,90,99.5]),
                     texels=int(active.sum()),adjusted=int((abs(edits)>.0005).sum()),
                     mean=edits[active].mean(),rms=np.sqrt(np.mean(edits[active]**2)))
    return [a,b,c,d],edits.astype('f'),statistics


def variants(src,lab,ctx,opt=OPT):
    from .palpebral import map_data
    from . import pigment_delta
    from .generate_textures import png
    albedo=src/'albedo.png'
    tex=map_data(albedo)
    provenance=dict(input=digest(albedo),fit=digest(src/'matched.png'),projection=ctx['projection'],
                    source_guide=ctx['prior'],options=opt,crop=ctx['box'])
    path=lab/'phase.json'
    store=lab/'phase.npz'
    if not path.is_file():
        lab.mkdir(parents=True,exist_ok=True)
        box,delta,info=remap(tex,ctx,opt)
        a,b,c,d=box
        np.savez_compressed(store,domain=box,change=delta)
        region=tex[b:d,a:c]
        png(lab/'uv.png',np.vstack([region,repaint(region,delta,1.,opt)]))
        png(lab/'confidence.png',ctx['weight'])
        write(path,dict(spec=provenance,sha=digest(store),summary=info))
        print('Phase measurement',info,flush=True)
    if read(path)['spec']!=provenance or digest(store)!=read(path)['sha']:
        raise ValueError('Material phase does not match this source')
    with np.load(store) as z:
        a,b,c,d=z['domain']
        delta=z['change']
    original=tex[b:d,a:c].copy()
    rows=[dict(folder=str(src.relative_to(CP)),channels={})]
    for index,amount in enumerate(opt['multiplier'][1:],1):
        tex[b:d,a:c]=repaint(original,delta,amount,opt)
        dest=lab/'variants'/f'{index:02d}'
        proof=pigment_delta.export(src,dest,'albedo',tex)
        rows.append(dict(folder=str(dest.relative_to(CP)),channels=dict(albedo=proof)))
    return rows


def screens(ctx):
    y,x=np.indices(ctx['weight'].shape)
    half=((x//round(39.*ctx['px'])+y//round(43.*ctx['px']))%2).astype('f')
    return [ctx['weight']*(half==j) for j in [0,1]]


def rate(rgb,ctx,weight):
    img=np.log(np.maximum(.04,rgb@LUMA))
    return measure(ctx['truth'],ctx['goal'],img,weight,ctx['px'])


def optics(path,ctx):
    from .feedback import load_rgb
    spec=read(path/'plan.json')
    x,y,r,t=ctx['box']
    scenes=[]
    data=[]
    for i in range(len(spec['trials'])):
        im=load_rgb(path/f'{i:03d}.png')[y:t,x:r]
        scenes.append(im)
        metrics=[rate(im,ctx,m) for m in screens(ctx)]
        row=dict(search=metrics[0],second=metrics[1])
        data.append(row)
        print('Phase test',i,np.round([v['residual'] for v in metrics],6),
           np.round([v['spectral'] for v in metrics],6),np.round([v['contrast'] for v in metrics],6),flush=True)
    return scenes,data


def select(data,opt=OPT):
    a=data[0]['search']
    valid=[i for i,b in enumerate(data) if i and better(a,b['search'],opt)]
    def objective(i):
        b=data[i]['search']
        return (b['residual']/a['residual']+.7*b['prior_error']/a['prior_error']+
              .48*b['spectral']+.12*abs(1.-b['contrast']))
    return min(valid,key=objective,default=0)


def shoot(src,lab,view,opt=OPT):
    from . import pigment_delta
    ctx=inputs(src,view,opt)
    tests=variants(src,lab,ctx,opt)
    return pigment_delta.capture(src,lab/'trials',view,tests,ctx['box'],opt['seed'],opt['samples'],
                conditions=((False,False),))


def confirm(a,b,energy,opt=OPT):
    return bool(better(a,b,opt) and energy[1]<=opt['confirmation']['max_extra_energy']*energy[0])


def proof(src,lab,view,ctx,tests,opt=OPT):
    from . import pigment_delta
    from .feedback import load_rgb
    from .generate_textures import png
    cfg=opt['confirmation']
    shape=[cfg['width'],cfg['height']]
    native=list(view['rgb'].shape[1::-1])
    if abs(shape[0]/shape[1]-native[0]/native[1])>1./shape[1]:
        shape[0]=round(native[0]*shape[1]/native[1])
    box=extent(view,cfg['crop'])
    path=pigment_delta.capture(src,lab/'proof',view,tests,box,cfg['seed'],cfg['samples'],
           conditions=((False,False),),target=shape)
    x,y,r,t=read(path/'plan.json')['box']
    a,b,c,d=ctx['box']
    pad=7
    mask=np.zeros(ctx['weight'].shape,'f')
    l,k,u,v=box
    mask[k-b+pad:v-b-pad,l-a+pad:u-a-pad]=1.
    scores,energy,frames=[],[],[]
    for i in (0,1):
        image=load_rgb(path/f'{i:03d}.png')
        if list(image.shape[1::-1])!=shape:
            raise ValueError('Unexpected full-resolution sensor gate')
        roi=image[y+pad:t-pad,x+pad:r-pad].copy()
        frames.append(roi)
        detail=np.log(np.maximum(.04,roi@LUMA))
        energy.append(float(np.std(detail-blur(detail,.77))))
        native_image=cv.resize(image,tuple(native),interpolation=cv.INTER_AREA)
        scores.append(rate(native_image[b:d,a:c],ctx,mask*ctx['weight']))
    png(lab/'native-4k.png',np.vstack(frames))
    print('4K pigment verification',np.round([m['residual'] for m in scores],6),
                           np.round(energy,6),flush=True)
    return dict(rows=scores,above_input=energy,series=digest(path/'series.json'),
           camera_gate=shape,verified=confirm(*scores,energy,opt))


def study(src,lab,view,opt=OPT):
    from .generate_textures import png
    path=shoot(src,lab,view,opt)
    spec=read(path/'plan.json')
    ctx=inputs(src,view,opt)
    images,data=optics(path,ctx)
    index=select(data,opt)
    row=spec['trials'][index]
    result=dict(selected=index,source=src.name,rows=data,trial=row,verified=False,
        texture=digest(lab/'phase.json'),exposures=digest(path/'series.json'),
        scope='Both spatial subsets informed the material. The second subset tests the strength, not the identity. The 4K pair checks resampling in the same view.')
    a,b,c,d=ctx['box']
    png(lab/'screen.png',np.vstack([view['rgb'][b:d,a:c].astype('f')/255.,*images]))
    if index and better(data[0]['second'],data[index]['second'],opt):
        second=proof(src,lab,view,ctx,[spec['trials'][0],row],opt)
        result.update(confirmation=second,verified=second['verified'])
    write(lab/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Align measured forehead pigmentation using overlapping complex spectra. Bound the transfer with a local JPEG prior, protect other areas and verify at the native sensor and the 4K gate."""
    from . import pigment_delta
    lab=folder/'diagnostic'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise Unavailable('Phase, frequency balance and the second camera resolution did not jointly improve')
    proof_data=pigment_delta.adopt(folder,parent,'albedo',result['trial'])
    cfg['native']=dict(skin_phase=dict(channels=dict(albedo=proof_data)))
    return dict(multiplier=OPT['multiplier'][result['selected']],projection=read(lab/'phase.json')['summary'],
            full_resolution=result['confirmation'],evidence=digest(lab/'solution.json'))


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    from .analyze_photos import selected
    lab=folder/'diagnostic'/parent.name
    result=read(lab/'solution.json')
    spec=read(folder/'prepared.json')['statistics']['channels']['albedo']
    if (not result['verified'] or spec['sha']!=digest(folder/'albedo.png') or
               spec['source']!=digest(parent/'albedo.png')):
        raise ValueError('Unverified pigment transfer')
    ctx=inputs(parent,selected()[0])
    a,b,c,d=ctx['box']
    xy=[rate(load_rgb(k/'matched.png')[b:d,a:c],ctx,ctx['weight']) for k in (parent,folder)]
    detail=consistency(parent,folder,before,after,['forehead','skin','head'])
    g=OPT['criteria']
    ok=(better(*xy) and detail['dino'][1]<=detail['dino'][0]*g['dino'] and
            detail['aligned'][1]>=detail['aligned'][0]-g['aligned'] and
            detail['regional'][1,0]<=detail['regional'][0,0]*g['regional'] and
            detail['delta_e'][1,0]<=detail['delta_e'][0,0]+g['color'])
    return bool(ok),dict(paired=xy,seams=spec['seams'],**detail)


def main():
    from .native_pass import perform
    return perform('brow_separation','skin_phase','p190_phase',proposal,criterion,
                   'front face eye bare_face left45 right45',Unavailable)


if __name__=='__main__':
    main()
