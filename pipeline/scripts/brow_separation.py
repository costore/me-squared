"""Remove narrow residual photographic hair strokes only near the native brow projection."""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,read,write,digest
from .regions import smooth,blur
from .transport import LUMA
from . import skin_isolation
WORK=CP/'feedback'
OPT=read(ROOT/'configs/brow-separation.json')


class Absent(ValueError):
    pass


def intersection(label,hair,visibility,opt=OPT):
    if label.shape!=visibility.shape or label.shape!=hair.shape:
        raise ValueError('Mismatch between the brow mask and strands')
    return label*visibility*smooth((hair-opt['hair_floor'])/opt['hair_span'])


def ramp(x,interval):
    lo,hi=interval
    return smooth((x-lo)/(hi-lo))


def ridges(rgb,weight,unit,opt=OPT):
    """Interpolate across the dominant ridge normal, never along a broad facial fold."""
    if (rgb.shape[:-1]!=weight.shape or rgb.shape[-1]!=3 or unit<=0. or
           np.min(weight)<-.00001 or np.max(weight)>1.0001):
        raise ValueError('Unregistered pigment support')
    tone=rgb@LUMA
    g=blur(tone,unit*opt['gradient'])
    x=cv.Sobel(g,cv.CV_32F,1,0)
    y=cv.Sobel(g,cv.CV_32F,0,1)
    a,b,c=(blur(item,unit*opt['spread']) for item in (x*x,y*y,x*y))
    norm=np.hypot(a-b,2.*c)
    coherence=norm/(a+b+1.e-6)
    theta=.5*np.arctan2(2.*c,a-b)
    yy,xx=np.indices(weight.shape,'f')
    dx=unit*opt['pair_radius']*np.cos(theta)
    dy=unit*opt['pair_radius']*np.sin(theta)
    u,v=(cv.remap(g,xx+t*dx,yy+t*dy,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
         for t in (-1.,1.))
    # Both sides must support a dark stroke. One-sided edges remain intact.
    target=(u+v)*.5
    delta=target-tone
    confidence=ramp(coherence,opt['coherence'])*weight
    dark=ramp(np.minimum(u,v)-tone,opt['dark'])
    light=ramp(tone-np.maximum(u,v),opt['dark'])
    halo=cv.dilate(dark,cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))*light
    return confidence*(dark+halo*opt['halo'])*np.clip(delta,-opt['upper_limit'],opt['upper_limit'])


def apply(rgb,correction,amount):
    if not 0.<=amount<=1. or rgb.shape[:2]!=correction.shape or not np.isfinite(correction).all():
        raise ValueError('Invalid brow correction')
    return (rgb+amount*correction[:,:,None]).clip(0.,1.).astype(rgb.dtype)


def footprint(src,folder,view,opt=OPT):
    from .regions import masks,inflate
    from . import ray_map
    from .generate_textures import load_level,png
    from .raster import sample
    from .lid_continuity import keep,divisions
    from .palpebral import map_data
    recovered=WORK/'p170_uncovered/bare'
    name=recovered/'lensless.npz'
    if not name.exists():
        raise Absent('No geometry-matched unobstructed UV measurement')
    initial=read(recovered/'source.json')['parent']
    if (digest(WORK/initial/'delta.npy')!=digest(src/'delta.npy') or
            read(recovered/'test.json')['footprint']!=digest(name)):
        raise Absent('A different sculpt owns the lensless eyelid projection')
    path=skin_isolation.capture(src,folder,view)
    if not (folder/'analysis.json').is_file():
        skin_isolation.diagnose(src,folder,view)
    items=['fitted','bare','no_brows','uncovered']
    shots=skin_isolation.controls(path,view,items)
    appearance=skin_isolation.separate(*(shots[key]@LUMA for key in items))
    a,b,c,d=skin_isolation.box(view)['box']
    crop=np.s_[b:d,a:c]
    px=view['row']['face_width_px']/710.
    ms=masks(view)
    vicinity=inflate(ms['brow'][crop],px*opt['dilate_px'])
    admit=blur(vicinity,px*4.7)*(1.-inflate(ms['eyes'][crop],px*20.))
    hair=blur(np.maximum(0.,appearance['brows']),opt['extinction_sigma']*px)
    with np.load(name) as z:
        uv,w=z['uv'][crop],z['weight'][crop]
    region=intersection(admit,hair,w,opt)
    if np.sum(region) <opt['minimum_support']:
        raise Absent('No joint brow and pigment support')
    out=map_data(src/'albedo.png')
    shape=out.shape[:2]
    unit=shape[0]/opt['atlas']
    loc=uv[region>.001]
    x,y=np.maximum(0,np.floor(loc.min(0)-18.*unit)).astype(int)
    r,t=np.minimum(shape[::-1],np.ceil(loc.max(0)+18.*unit)).astype(int)
    grid=uv-[x,y]
    pos,trust=ray_map.reverse(grid.astype('f'),w,(t-y,r-x),w.shape,ray_map.OPT['uv_edge_texel_limit'])
    fixed=sample(region,pos)*smooth((trust-.27)/.62)
    fixed*=smooth(cv.distanceTransform(np.uint8(trust>.27),cv.DIST_L2,5)/(unit*opt['valid_margin']))
    _,_,q,texcoords=load_level(0,1)
    # Protect twin UV edges and all corners that share a displaced vertex.
    boundary=divisions(q,texcoords,shape)
    indices=np.nonzero(fixed>0)
    neutral=keep(np.column_stack([indices[1]+x,indices[0]+y]),boundary)
    fixed[indices]*=neutral
    proposal=ridges(out[y:t,x:r],fixed,unit,opt)
    active=abs(proposal)>.0008
    if active.sum()<opt['minimum_support']:
        raise Absent('Too few registered dark brow ridges')
    file=folder/'footprint.npz'
    np.savez_compressed(file,box=np.array([x,y,r,t]),support=fixed,delta=proposal,
        wire=appearance['brows'],region=region,registered=grid.astype('f'),trust=w)
    info=dict(base=digest(src/'albedo.png'),source=src.name,settings=opt,uv=digest(name),data=digest(file),
              domain=[x,y,r,t],updated=active.sum(),coverage=fixed.sum(),
              total_change=np.mean(abs(proposal)[active]),extent=np.percentile(proposal[active],[0.,25.,50.,99.,100.]),
              reference=digest(folder/'analysis.json'))
    write(folder/'footprint.json',info)
    png(folder/'influence.png',np.stack([np.maximum(proposal,0.)*10.,fixed*.55,np.maximum(-proposal,0.)*10.],axis=2))
    png(folder/'proposed.png',np.vstack([out[y:t,x:r],apply(out[y:t,x:r],proposal,1.)]))
    print('Brow influence',info,flush=True)
    return info


def variants(src,lab,view,opt=OPT):
    from .palpebral import map_data
    from . import pigment_delta
    record=lab/'footprint.json'
    if not record.is_file():
        footprint(src,lab,view,opt)
    info=read(record)
    data=lab/'footprint.npz'
    if (info['source']!=src.name or digest(data)!=info['data'] or info['settings']!=opt or
            info['base']!=digest(src/'albedo.png')):
        raise ValueError('Brow evidence differs from the requested parent')
    with np.load(data) as z:
        x,y,r,t=z['box']
        delta=z['delta']
    rgb=map_data(src/'albedo.png')
    old=rgb[y:t,x:r].copy()
    trials=[dict(folder=str(src.relative_to(CP)),channels={})]
    for i,strength in enumerate(opt['rows'][1:],1):
        rgb[y:t,x:r]=apply(old,delta,strength)
        folder=lab/'variants'/f'{i:02d}'
        proof=pigment_delta.export(src,folder,'albedo',rgb)
        trials.append(dict(folder=str(folder.relative_to(CP)),channels=dict(albedo=proof)))
    return trials


def shoot(src,lab,view,opt=OPT):
    from . import pigment_delta
    rows=variants(src,lab,view,opt)
    a,b,c,d=skin_isolation.box(view)['box']
    px=view['row']['face_width_px']/710.
    top=max(b,int(np.floor(np.concatenate(view['ann']['brows'])[:,1].min()-76.*px)))
    return pigment_delta.capture(src,lab/'shots',view,rows,[a,top,c,d],opt['seed'],opt['samples'])


def measure(reference,fitted,uncovered,delta,region,px):
    """Dark pigment left underneath curves. Reserve alternating blocks for final scoring."""
    if (fitted.shape!=reference.shape or uncovered.shape!=reference.shape or
            delta.shape!=reference.shape[:2] or not px>0.):
        raise ValueError('Unregistered pigment evaluation')
    def band(x):
        return blur(x,.45*px)-blur(x,1.91*px)
    peak=np.maximum(0.,band(delta))*region
    reserve=(np.arange(region.shape[1])/max(1.,px*21.)).astype(int)%2
    tone=uncovered@LUMA
    dark=np.maximum(0.,-band(tone))
    unused=region*(1.-smooth(blur(abs(delta),1.85*px)/.0019))
    high=np.abs(tone-blur(tone,px*1.3))
    residual=np.mean(abs(reference-fitted),axis=2)
    def mean(x,w):
        if np.sum(w)<=1.e-4 or (w>1.e-6).sum()<20:
            raise Absent('Insufficient measured brow ridges or untreated skin')
        return float(np.average(x,weights=w))
    return dict(ghost=[mean(dark,peak*(reserve==n)) for n in (0,1)],
        covered=[mean(residual,region*(reserve==n)) for n in (0,1)],
        grain=mean(high,unused),observed=mean((fitted-reference)@LUMA,region),
        support=int((peak>.0003).sum()))


def passes(a,b,opt=OPT,hold=True):
    for i in ([0,1] if hold else [0]):
        if (b['ghost'][i]>=a['ghost'][i]*opt['min_residual'] or
            b['covered'][i]>(a['covered'][i]+1.e-7)*opt['max_captured']):
            return False
    return (abs(b['grain']-a['grain'])<=a['grain']*opt['max_detail_drop'] and
            abs(b['observed']-a['observed'])*255.<=opt['max_brow_change'])


def study(src,lab,view,opt=OPT):
    from .raster import sample
    from .feedback import load_rgb
    path=shoot(src,lab,view,opt)
    spec=read(path/'plan.json')
    a,b,c,d=spec['box']
    x,y,r,t=skin_isolation.box(view)['box']
    with np.load(lab/'footprint.npz') as z:
        crop=np.s_[b-y:d-y,a-x:c-x]
        delta=sample(z['delta'],z['registered'][crop])
        region=z['region'][crop]
    ref=view['rgb'][b:d,a:c].astype('f')/255.
    px=view['row']['face_width_px']/710.
    scores=[]
    for i,fraction in enumerate(opt['rows']):
        args=[load_rgb(path/f'{n:03d}.png')[b:d,a:c] for n in (2*i,2*i+1)]
        scores.append(dict(measure(ref,*args,delta,region,px),fraction=fraction))
        print('Pigment check',i,scores[-1],flush=True)
    initial=scores[0]
    viable=[i for i,s in enumerate(scores) if i and passes(initial,s,opt,False)]
    index=min(viable,key=lambda i:scores[i]['ghost'][0],default=0)
    result=dict(source=src.name,selected=index,trial=spec['trials'][2*index],rows=scores,
              verified=bool(index and passes(initial,scores[index],opt)),
              footprint=digest(lab/'footprint.json'),paired=digest(path/'series.json'),
              note='Training and reserved bands come from the same camera. Hair-free skin is inferred.')
    write(lab/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Find narrow, directional photographic strokes under the recovered eyebrows. Reduce only strokes with two adjacent skin donors. Test a hair-free control and the intact portrait independently."""
    from . import pigment_delta
    if not view.get('ann',{}).get('brows'):
        raise Absent('Missing photograph-specific eyebrow annotations')
    lab=folder/'diagnostic'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise Absent('No decrease in residual strokes that preserves adjacent skin and the visible eyebrows')
    index=result['selected']
    proof=pigment_delta.adopt(folder,parent,'albedo',result['trial'])
    cfg['native']=dict(brow_separation=dict(channels=dict(albedo=proof)))
    return dict(strength=OPT['rows'][index],updated_texels=read(lab/'footprint.json')['updated'],
         before=result['rows'][0],after=result['rows'][index],verification=digest(lab/'solution.json'),
         note='Only the fitted result has a matching photograph. The unoccluded skin is an estimate.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    from .analyze_photos import selected
    d=consistency(parent,folder,before,after,['brows','skin','eyes','head'])
    proof=read(folder/'prepared.json')['statistics']['channels']['albedo']
    lab=folder/'diagnostic'/parent.name
    rec=read(lab/'solution.json')
    if (proof['sha']!=digest(folder/'albedo.png') or proof['source']!=digest(parent/'albedo.png') or
          not rec['verified'] or rec['footprint']!=digest(lab/'footprint.json')):
        raise ValueError('Unverified eyebrow pigment')
    view=selected()[0]
    a,b,c,e=skin_isolation.box(view)['box']
    with np.load(lab/'footprint.npz') as z:
        area=z['region']
    ref=view['rgb'][b:e,a:c].astype('f')/255.
    err=[np.average(abs(load_rgb(k/'matched.png')[b:e,a:c]-ref).mean(2),weights=area)
         for k in (parent,folder)]
    x=rec['rows'][0]
    y=rec['rows'][rec['selected']]
    ok=(passes(x,y) and err[1]<=err[0]*OPT['max_captured'] and
        d['dino'][1]<=d['dino'][0]*OPT['dino'] and d['aligned'][1]>=d['aligned'][0]-OPT['aligned'] and
        d['regional'][1,0]<=d['regional'][0,0]*OPT['local_feature'] and
        d['delta_e'][1,0]<d['delta_e'][0,0]+OPT['max_brow_change'])
    return bool(ok),dict(covered=err,original=x,corrected=y,seams=proof['seams'],**d)


def main():
    from .native_pass import perform
    return perform('frame_retest','brow_separation','p189_separation',proposal,criterion,
                   'front face eye bare_face bare_eye left45 right45',Absent)


if __name__=='__main__':
    main()
