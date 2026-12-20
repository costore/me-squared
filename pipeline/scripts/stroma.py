"""Photo-conditioned iris stroma, limbal transition and physically recessed relief in millimeters."""
import cv2 as cv
import numpy as np
from .common import ROOT,CP,read,write,digest
from .regions import linear,srgb,blur,smooth
from .raster import sample
from .feedback import load_rgb

SETTINGS=read(ROOT/'configs/stroma.json')


def stroma(eye,n,seed):
    """Synthesize unresolved detail, conditioned on iris and pupil radii and measured dark pigment."""
    rng=np.random.default_rng(seed)
    v=np.linspace(-1.035,1.035,n,dtype='f')
    r=np.hypot(v[:,None],v[None,:])
    start=eye['pupil']/eye['iris']
    u=(r-start)/(1.-start)
    theta=np.arctan2(-v[:,None],v[None,:])/(2.*np.pi)
    def layer(angle,length,count):
        field=rng.standard_normal((length+6,count)).astype('f')
        return cv.remap(field,(angle*count).astype('f'),(u*length+3.).astype('f'),
                cv.INTER_CUBIC,borderMode=cv.BORDER_WRAP)
    # Curved radial bundles with changes of direction at the collarette.
    h=layer(theta,1,25)
    angle=theta+.0029*layer(theta,2,18)+.00137*h+.00093*layer(theta,4,46)
    second=angle+.00054*layer(angle,5,69)
    edge=layer(theta,3,38)
    collarette=.315+.049*h+.031*edge+.023*layer(angle,3,81)
    inner=u-collarette
    bundle=layer(angle,3,137)
    narrow=layer(second,5,426)
    wisps=layer(second,9,783)
    broad=layer(angle,3,47)
    # Small excavations have a pigmented floor and a raised, interrupted border.
    field=layer(angle,6,96)*.87+.26*layer(second,11,136)
    f=field-1.018-.365*np.abs(inner)
    holes=smooth((f+.08)/.71)*smooth((.925-u)/.15)*smooth((u-.045)/.11)
    ridge=np.exp(-((inner+.017*bundle)/.079)**2)*(.77+.23*edge)
    interruptions=layer(theta,3,16)
    contraction=np.zeros_like(u)
    # Broken contraction arcs, with unequal radii and wavelength.
    for initial,sigma in [(.653,.024),(.788,.016),(.856,.02)]:
        offset=u-initial+.021*layer(theta,2,14)+.009*interruptions
        contraction-=np.exp(-(offset/sigma)**2)*smooth(.56+.53*layer(angle,3,16))
    fibres=.43*bundle+.33*narrow+.16*wisps+.27*broad
    coarse=blur(fibres,n/412.)
    depression=holes*(-.049)+.022*ridge
    height=.025*coarse+depression+.011*contraction+.011*layer(angle,2,22)
    height=.113*np.tanh(height/.113)*smooth((1.-u)/.11)*smooth((u+.035)/.12)
    brightness=(1.06+.49*ridge+.095*edge+.247*contraction+.58*fibres+.105*h)
    limbus=.168+.832*smooth((1.001-r+.004*edge)/.103)
    frill=.141+.859*smooth((r-start+.008+.009*bundle)/.054)
    body=(brightness*(1.-.86*holes))*limbus*frill
    hue=np.clip(.65*coarse+.79*ridge-.56*inner,-1.32,1.55)
    color=np.asarray(eye['iris_linear'],'f')*np.maximum(.021,body[:,:,None])
    color*=1.+hue[:,:,None]*np.asarray([.098,.035,-.113],'f')
    return np.clip(color,.00004,.281).astype('f'),height.astype('f')


def surface(eye,relief,radial,sectors):
    """Tessellate the stroma between the existing pupil aperture and transparent cap."""
    R=eye['radius']
    radius=eye['iris']
    pupil=eye['pupil']
    limbus=np.sqrt(R**2-radius**2)
    r=np.linspace(pupil*.96,radius*1.035,radial)[:,None]
    u=(r-r.min())/(r.max()-r.min())
    a=np.arange(sectors)*(2.*np.pi/sectors)
    xy=np.stack([r*np.cos(a),r*np.sin(a)],2)
    uv=.5+xy/(2.*radius*1.035)
    # Texture data is in scanline order, UV is measured from the bottom left.
    q=(uv*[1.,-1.]+[0.,1.])*(np.asarray(relief.shape[::-1])-1)
    depth=sample(blur(relief,relief.shape[0]/538.),q)
    z=limbus-.177-.096*(1.-u)**2+depth
    vertices=np.concatenate([xy,z[:,:,None]],2).reshape(-1,3)
    v=np.arange(radial*sectors).reshape(-1,sectors)
    nxt=np.roll(v,-1,axis=1)
    faces=np.stack((v[:-1],v[1:],nxt[1:],nxt[:-1]),2).reshape(-1,4)
    safety={}
    for k,active,profile,sgn in [
            ('pupil',r<=pupil*1.07,limbus-.76+.344*(r/pupil)**2,1.),
            ('cap',r<=radius*1.014,limbus+.03+np.sqrt(7.91**2-r**2)-np.sqrt(7.91**2-radius**2),-1.),
            ('sclera',r>=radius*.989,np.sqrt(R**2-r**2),-1.)]:
        safety[k+'_clearance_mm']=float((sgn*(z-profile))[active[:,0]].min())
    if min(safety.values())<.027:
        raise ValueError('Intersection risk in the optical shell')
    safety['annular_energy_fraction']=np.var(depth.mean(1))/max(1.e-10,np.var(depth))
    safety['relief_rms_um']=np.std(depth)*1000.
    return dict(v=vertices.astype('f'),q=faces.astype('i'),uv=uv.reshape(-1,2)[faces].astype('f')),safety


def limbal(eye,old,opt):
    """Narrow the old smooth limbal tint. Retain fine capillaries instead of overwriting them."""
    limbus=eye['iris']/eye['radius']
    y,x=[np.linspace(-1.,1.,n,dtype='f') for n in old.shape[:2]]
    delta=np.hypot(y[:,None],x[None,:])-limbus
    current=.24+.76*smooth((delta+.017)/.112)
    desired=.329+.671*smooth((delta+.013)/opt['width'])
    change=(desired/current)[:,:,None]*np.asarray(opt['clear'],'f')
    shoulder=smooth((delta-.074)/.185)
    gain=change*(1.-shoulder[:,:,None])+np.asarray(opt['outer'],'f')*shoulder[:,:,None]
    blend=smooth((.963-delta)/.254)*smooth((delta+.04)/.043)
    return np.clip(old*(1.+blend[:,:,None]*(np.minimum(opt['limbal_cap'],gain)-1.)),0.,.94)


def match(source,image,bands):
    """Simultaneous tone, local contrast, shape and color across glint-robust annular bands."""
    scores=[];measurements=[]
    for use in bands:
        if use.sum()<14:
            continue
        a=source[use]
        b=image[use]
        diff=np.percentile(b,[19,49,82],axis=0)-np.percentile(a,[19,49,82],axis=0)
        tone=abs(diff).mean()
        chroma=abs(diff-diff.mean(1,keepdims=True)).mean()
        point=abs(b-a).mean()
        scores.append(.78*tone+.24*chroma+.63*point)
        measurements.append(dict(count=use.sum(),mae=point,quantile_delta=diff))
    if len(scores)<2:
        raise ValueError('No useful bands for visible iris assessment')
    return dict(loss=np.mean(scores),bands=measurements)


def generate(parent,folder,cfg,settings):
    from .generate_textures import png
    out=folder/'tissue'
    out.mkdir(exist_ok=True,parents=True)
    record=cfg['optical_scene'].get('conjunctiva',{}).get('fields')
    if not record:
        raise ValueError('Missing prior conjunctival anatomy')
    values={}
    for k,eye in enumerate(read(CP/'06_features/fit.json')['eyes']):
        side=eye['side']
        directory=out/side
        directory.mkdir(exist_ok=True)
        source=CP/record[side]['file']
        if digest(source)!=record[side]['sha']:
            raise ValueError('Previous scleral field was changed')
        rgb=linear(load_rgb(source))
        texture=limbal(eye,rgb,settings['sclera'])
        png(directory/'sclera.png',srgb(texture),16)
        color,depth=stroma(eye,settings['iris_size'],settings['seed']+k*3721)
        png(directory/'stroma.png',srgb(color),16)
        png(directory/'relief.png',.5+depth/.24,16)
        attr,checks=surface(eye,depth,settings['radial'],settings['sectors'])
        np.savez(directory/'iridial.npz',**attr)
        keys=['iridial.npz','stroma.png','sclera.png','relief.png']
        values[side]=dict(path=directory.relative_to(CP).as_posix(),
            checksums={name:digest(directory/name) for name in keys},verification=checks,
            estimated_rgb=eye['observed_srgb'],base_linear=eye['iris_linear'])
    return dict(data=values,iris=settings['iris'],sclera=settings['sclera'])


def masks_for(view):
    from .regions import masks
    use=masks(view)['eyes']>.618
    y,x=np.ogrid[:use.shape[0],:use.shape[1]]
    held=(x//3+2*(y//3))%5==1
    fields=[];bounds=[]
    for eye in read(CP/'06_features/fit.json')['eyes']:
        cx,cy,r=eye['observed']
        # The reference pupil is occluded superiorly. Offset the radial meter
        # mildly, not as far as the signed limbal-edge estimate.
        cy-=r*.124
        rho=np.hypot(x-cx,y-cy)/r
        limits=[0.,.41,.75,.97,1.19,1.59,2.13,2.7]
        fields.append([(rho>=a)&(rho<b)&use for a,b in zip(limits,limits[1:])])
        bounds.append([cx-r*3.38,cy-r*1.66,cx+r*3.38,cy+r*1.66])
    ext=np.asarray(bounds)
    start=np.maximum(np.floor(ext[:,:2].min(0)),0)
    end=np.minimum(np.ceil(ext[:,2:].max(0)),np.asarray(use.shape[::-1]))
    a,b,c,d=np.r_[start,end].astype('i')
    box=np.s_[b:d,a:c]
    groups=[[part[box] for part in region] for region in fields]
    return groups,[a,b,c,d],held[box]


def inspect(view):
    from .window_fit import compare
    groups,(a,b,c,d),held=masks_for(view)
    box=np.s_[b:d,a:c]
    src=view['rgb'][box].astype('f')/255.
    px=view['row']['face_width_px']/710.
    def examine(path):
        img=load_rgb(path,view['rgb'].shape[1::-1])[box]
        def loss(test):
            rows=[]
            for region in groups:
                bands=[part&test for part in region]
                meter=match(src,img,bands)['loss']
                contrast=compare(src,img,np.maximum.reduce(bands),px)['loss']
                cost=.71*meter+.43*contrast
                rows.append(dict(loss=cost,exposure=meter,highlight=contrast))
            return dict(score=np.mean([a['loss'] for a in rows]),eyes=rows)
        return dict(train=loss(~held),held=loss(held),complete=loss(np.ones_like(held)))
    return examine


def choose(parent,folder,cfg,view,settings=SETTINGS):
    from .runtime import blender
    dst=folder/'goniometer'
    dst.mkdir(parents=True,exist_ok=True)
    request=dst/'plan.json'
    if not request.is_file():
        info=generate(parent,folder,cfg,settings)
        write(request,dict(previous=digest(parent/'portrait.blend'),material=info,cfg=settings,
                   shape=view['rgb'].shape[1::-1],box=masks_for(view)[1]))
    plan=read(request)
    if plan['cfg']!=settings or plan['previous']!=digest(parent/'portrait.blend'):
        raise ValueError('Different iris controls from calibration')
    count=len(settings['alternatives'])+1
    if not (dst/'status.json').exists() or any(not (dst/(f'{i:02d}.png')).is_file() for i in range(count)):
        blender('stroma-study','probe_stroma',dst,file=parent/'portrait.blend',log=folder/'stroma.log')
    state=read(dst/'status.json')
    if digest(request)!=state['input']:
        raise ValueError('Mismatched iris test schedule')
    test=inspect(view)
    rows=[]
    for i in range(count):
        image=dst/f'{i:02d}.png'
        if digest(image)!=state['files'][i]:
            raise ValueError('Mismatched test exposure')
        rows.append(dict(index=i,**test(image)))
    def score(q):
        # Prefer a balanced residual rather than improving only one eye.
        a,b=[t['loss'] for t in q['train']['eyes']]
        return .72*q['train']['score']+.28*max(a,b)
    choice=min(rows[1:],key=score)['index']
    result=dict(material=plan['material'],setting=settings['alternatives'][choice-1],index=choice,measurements=rows)
    write(folder/'ocular.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Replace evenly spaced iris ripples with explicit subject-colored stroma, crypts and irregular partial folds. Preserve the refracting cap and pupil, screen tissue response and pitch in nine new exposures, and test annular regions through the lens."""
    result=choose(parent,folder,cfg,view)
    cfg['quality']=SETTINGS['samples']
    control=dict(**result['material'],active=result['setting'])
    cfg['optical_scene'].setdefault('detailed',{})['stroma']=control
    return dict(setting=control,trial=result['index'],estimation='Color and apparent iris outline constrained by the plate. Stroma microgeometry is synthesized and the pupil size is an estimate.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .periocular import extract
    from .complexion import consistency
    from .lens_attention import Exposure,errors,rgb8
    view=selected()[0]
    assess=inspect(view)
    a,b=[assess(x/'matched.png') for x in (parent,folder)]
    pose=Exposure(view)
    truth=pose(view['rgb'])
    optical=[]
    for p in [parent,folder]:
        points=pose(rgb8(p/'matched.png',view))
        optical.append(errors(truth,points))
    test=[r[0] for r in extract(folder,view)]
    comparison=consistency(parent,folder,before,after,['eyes','periocular'])
    guard=SETTINGS['gate']
    obs=read(folder/'ocular.json')
    records=obs['measurements']
    selected_row=records[obs['index']]
    allowed=(comparison['dino'][1]<comparison['dino'][0]*guard['patch'] and
           comparison['aligned'][1]>comparison['aligned'][0]-guard['identity'])
    valid=all(e['arc']['rmse']<1.49 and .91<e['radius']/e['reference'][2]<1.086 for e in test)
    local=(b['complete']['score']<a['complete']['score'] and b['held']['score']<a['held']['score']
          and selected_row['held']['score']<records[0]['held']['score'])
    aligned=optical[1]['score']<optical[0]['score']+1.6
    return bool(local and valid and allowed and aligned),dict(before=a,current=b,refracted=test,features=comparison,
                                     fixation=optical,exposures=[records[0],selected_row])


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .feedback import WORK
    parent=WORK/read(WORK/'glazing.json')['best']
    reason='' if read(parent/'params.json')['optical_scene'].get('conjunctiva') else 'No validated scleral vessel layer'
    search(sys.modules[__name__],'glazing','stroma','p94_stroma','front bare_eye eye face right45',reason)
