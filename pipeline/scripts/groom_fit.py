"""Calibrate cuticle and shaft scattering together with physical width and strand variation."""
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from .common import CP, ROOT, read, write, digest
from .raster import sample
from .regions import smooth, blur
from .transport import LUMA
from .feedback import load_rgb
from .finesse import GuideFailure

OPT=read(ROOT/'configs/groom-fit.json')


def compose(pair,pale,alpha,vote,noise,style,cap):
    """Morph only visible shafts. All distances and radius limits are in mm."""
    (p,r),(q,u)=pair
    weight=alpha[:,None,None]
    v=p+style['motion']*weight*(q-p)
    scale=1.+(style['length']-1.)*weight
    v=v[:,:1]+(v-v[:,:1])*scale+style['wander']*noise*weight
    t=r+style['motion']*weight[:,:,0]*(u-r)
    t=np.minimum(np.maximum(r,cap),t*(1.+(style['gauge']-1.)*alpha[:,None]))
    pigment=pale+np.clip(alpha*style['silver']*vote,0.,1.)*(1.-pale)
    return [z.astype('f') for z in (v,t,pigment)]


def silver_fraction(response,axes,xy,lo,hi):
    """Assess narrow, paired ridges sustained in the local tangent along each guide."""
    tangent=np.gradient(xy,axis=1)
    d=tangent/np.maximum(.0001,np.linalg.norm(tangent,axis=2,keepdims=True))
    parallel=np.sum(sample(axes,xy)*d,axis=2)**2
    score=(parallel*sample(response,xy)).mean(1)
    return smooth((score-lo)/(hi-lo))


def descriptor(source,img,weight,px):
    """Joint color, directional field and contrast error at the estimated plate resolution."""
    from .shear import pooled
    weight=weight.astype('f')
    if np.sum(weight)<48.:
        raise ValueError('No valid photographic sample')
    a=np.asarray(source,'f')
    b=np.asarray(img,'f')
    weight/=weight.sum()
    y0,y1=a@LUMA,b@LUMA
    def avg(t):
        return np.sum(t*weight)
    def describe(y):
        band=np.stack([y-blur(y,px*k) for k in [.87,1.69,4.32]],axis=2)
        power=np.sqrt(np.einsum('ijk,ij->k',band**2,weight))
        return power,pooled(y,np.ones(y.shape,'f'),px),band[:,:,1]
    (fa,da,ha),(fb,db,hb)=map(describe,[y0,y1])
    trend=blur(b-a,4.9*px)
    broad=avg(abs(trend).mean(2))
    rgb=np.einsum('ijk,ij->k',b-a,weight)
    field=avg(np.linalg.norm(da-db,axis=2))
    color=abs(rgb).mean()
    fine=avg(abs(hb-ha))
    contrast=np.mean(abs(np.log((fb+.003)/(fa+.003))))
    mae=avg(abs(y1-y0))
    loss=2.02*mae+3.13*broad+1.88*color+.132*field+.89*fine+.293*contrast
    return dict(loss=loss,luma_mae=mae,low=broad,structure=field,detail=fine,contrast=contrast,
                profile=[fa,fb],bias=rgb)


def choose(rows):
    """Probe 0 is the control. The winning alternative still faces a real matched render gate."""
    valid=[r for r in rows if r['index'] and r['safe']]
    if not valid:
        raise GuideFailure('No safe shaft candidate')
    return min(valid,key=lambda r:r['train']['loss'])['index']


def candidates(key,parent,folder,cfg,view,options=OPT):
    from .hair_density import geometry
    from .coverage import read_hair
    from .filament_fit import highlights
    from .strand_inverse import support
    from .anchor import Contact, seat

    out=folder/'bracket'
    out.mkdir(exist_ok=True)
    opt=options[key]
    p,r=read_hair(parent,key)
    dst=folder/'strands'/(key+'.npz')
    with np.load(dst) as f:
        q,u=f['positions'],f['radii']
    with np.load(folder/'fit.npz') as f:
        xy=f['origin']
        held=f['held']
        weight=f['weight']
    w,h=weight.shape[::-1]
    x,y=xy
    region=support(view,key)
    train=region.copy()
    train[y:y+h,x:x+w]*=~held
    px=view['row']['face_width_px']/710.
    signals=highlights(view['rgb'].astype('f')@LUMA/255.,train,px)
    cam,depth,normals=geometry(parent)
    roots=cam.project(p[:,0])
    points=cam.project(q)
    n=sample(normals,roots)
    depth_error=np.abs(sample(depth,roots)-cam.depth(p[:,0]))
    to_eye=cam.origin-p[:,0]
    cosine=(n*to_eye).sum(1)/np.linalg.norm(to_eye,axis=1)
    a=smooth((cosine-.062)/.249)*smooth((1.81-depth_error)/1.29)
    alpha=a*sample(region,points).max(1)
    if (alpha>.46).sum()<20:
        raise GuideFailure('Not enough visible guides')
    pigment=np.zeros(len(r),'f')
    prev=cfg['optical_scene'].get('filament',{}).get(key)
    if prev:
        pigment=np.load(CP/prev['file'])
    if len(pigment)!=len(p):
        raise ValueError('Previous pigmentation has different shaft count')
    vote=silver_fraction(*signals,points,*opt['signal'])
    rng=np.random.default_rng(options['seed'])
    # A curl about a fixed root with uncorrelated azimuth. No motion along the normal.
    def tangent():
        v=rng.normal(size=n.shape)
        return v-n*np.einsum('ij,ij->i',n,v)[:,None]
    t=np.linspace(0.,1.,p.shape[1])[None,:,None]
    noise=np.clip(tangent()[:,None,:],-1.81,1.81)*t+.39*np.sin(t*np.pi)*tangent()[:,None,:]
    noise*=np.minimum(1.,np.linalg.norm(p[:,-1]-p[:,0],axis=1)/1.84)[:,None,None]
    surface=Contact.surface(CP/cfg['material']['bake_dir'])
    anchoring=read(ROOT/'configs/anchor.json')[key]
    styles=[None]+[dict(zip(options['columns'],v,strict=True)) for v in opt['probes']]
    rows=[]
    for i,style in enumerate(styles):
        if not i:
            rows.append(dict(index=0,safe=True))
            continue
        xyz,radius,color=compose(((p,r),(q,u)),pigment,alpha,vote,noise,style,opt['cap'])
        xyz,checks=seat(xyz,surface,*anchoring,5)
        length=np.linalg.norm(np.diff(xyz,axis=1),axis=2).sum(1)
        drift=np.linalg.norm(xyz[:,0]-p[:,0],axis=-1)
        safe=not (checks['after']['unattached'] or checks['after']['submerged_tips'])
        if not (np.all(np.isfinite(xyz)) and np.all(radius>0) and np.all((color<=1)&(color>=0))):
            raise ValueError('Nonphysical shaft or pigment')
        state=out/('%02d.npz'%i)
        np.savez(state,p=xyz,r=radius,pigment=color)
        rows.append(dict(index=i,safe=safe,style=style,probes_sha=digest(state),contact=checks,
            drift_mm_max=drift.max(),length_mm=np.percentile(length,[1,50,99]),median_root_um=np.median(radius[:,0])*1000.))
    data=dict(wh=view['rgb'].shape[1::-1],box=[x,y,x+w,y+h],sha=digest(parent/'portrait.blend'),
              source=digest(dst),cfg=options,visible=int((alpha>.5).sum()),bright_support=int(((alpha*vote)>.25).sum()),
              region=key,steps=rows)
    write(out/'request.json',data)
    return read(out/'request.json')


def evaluate_bracket(folder,view):
    data=read(folder/'bracket/request.json')
    x,y,c,d=data['box']
    region=np.s_[y:d,x:c]
    source=view['rgb'][region].astype('f')/255.
    scale=view['row']['face_width_px']/710.
    with np.load(folder/'fit.npz') as f:
        active=f['weight']
        hold=f['held']
    def measure(path):
        image=load_rgb(path,data['wh'])[region]
        return dict(train=descriptor(source,image,active*(~hold),scale),
                    held=descriptor(source,image,active*hold,scale),
                    full=descriptor(source,image,active,scale))
    return measure


def screen(parent,folder,cfg,view,key,options=OPT,selector=choose):
    from .runtime import blender
    out=folder/'bracket'
    path=out/'request.json'
    if path.is_file():
        data=read(path)
        if (data['sha']!=digest(parent/'portrait.blend') or options!=data['cfg'] or data['region']!=key):
            raise ValueError('Changed cuticle study inputs')
    else:
        data=candidates(key,parent,folder,cfg,view,options)
    req=out/'status.json'
    if not req.is_file() or any(not (out/('%02d.png'%e['index'])).exists() for e in data['steps']):
        blender('cuticle-'+key,'probe_groom',out,file=parent/'portrait.blend',log=folder/'bracket.log')
    measured=read(req)
    if measured['sha']!=digest(path):
        raise ValueError('Cuticle exposures out of date')
    inspect=evaluate_bracket(folder,view)
    table=[]
    for row in data['steps']:
        i=row['index']
        image=out/('%02d.png'%i)
        if measured['hashes'][i]!=digest(image):
            raise ValueError('Changed shaft exposure')
        table.append(dict(index=i,safe=row['safe'],**inspect(image)))
    choice=selector(table)
    report=dict(rows=table,selected=choice,condition=data['steps'][choice])
    write(folder/'screen.json',report)
    return report


def fit(key,parent,folder,cfg,view,options=OPT,geometry_data=None,tuning=None,selector=choose):
    from .finesse import optimize
    from .lash_fit import revise
    cv.setNumThreads(5)
    log=folder/'fit_guide.json'
    if not log.exists():
        result=optimize(key,parent,folder,cfg,view,geometry_data,tuning)
        write(log,result)
    stats=read(log)
    survey=screen(parent,folder,cfg,view,key,options,selector)
    condition=survey['condition']
    style=condition['style']
    field=folder/'pigment.npy'
    variant=folder/'bracket'/('%02d.npz'%condition['index'])
    if digest(variant)!=condition['probes_sha']:
        raise ValueError('Cuticle data not identical to probes')
    with np.load(variant) as f:
        p,r=f['p'],f['r']
        np.save(field,f['pigment'])
    def apply(k,x,y):
        if k!=key:
            return x,y,None
        return p,r,condition
    result=revise(parent,folder,cfg,apply)
    cfg['quality']=options['samples']
    cfg['groom']['specular'][key]=style['specular']
    cfg['groom'][key+'_brightness']=style['brightness']
    cfg['optical_scene'].setdefault('filament',{})[key]=dict(
            file=field.relative_to(CP).as_posix(),sha=digest(field),scatter=style['scatter'],
            pigment=options[key]['pigment'],roughness=style['roughness'])
    return dict(key=key,strands=result['manifest'],selection=condition,
        guide_fit=stats['groom']['diagnostics'],settings=options,
        uncertainty='Screened on fitted pixels. Interleaved sites and a higher sample Cycles capture check the gain. Only one viewpoint is available.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    updates=read(folder/'changes.json')['updates']
    key=updates['key']
    region='hair' if key=='scalp' else key
    match=consistency(parent,folder,before,after,[region])
    record=read(folder/'screen.json')
    inspect=evaluate_bracket(folder,selected()[0])
    a,b=[inspect(f/'matched.png') for f in [parent,folder]]
    rows=record['rows']
    gain=rows[record['selected']]['train']['loss']/rows[0]['train']['loss']
    guard=updates['settings']['guards']
    ok=(gain<1.003 and b['full']['loss']<a['full']['loss'] and b['held']['loss']<a['held']['loss'] and
        b['held']['luma_mae']<a['held']['luma_mae']*guard['luma_relative'] and
        match['dino'][1]<match['dino'][0]*guard['dino_global'] and
        match['aligned'][1]>match['aligned'][0]-guard['aligned'] and
        match['delta_e'][1,0]<match['delta_e'][0,0]+guard['color'] and
        match['regional'][1,0]<match['regional'][0,0]*guard['dino_patch'])
    return bool(ok),dict(probe_fraction=gain,comparisons=[a,b],**match)


def main():
    from .surface_pass import search
    for key,prev,record,name,views in [
            ('brows','microsurface','brow_scattering','p89_cuticle','eye bare_eye front left45'),
            ('beard','brow_scattering','beard_scattering','p90_melanin','face bare_face front right45'),
            ('scalp','beard_scattering','cuticle','p91_crew','front bare_front left45 right90')]:
        def update(parent,folder,cfg,view,system=key):
            """Select pigment, cuticle roughness, glints, reflection and physical gauge using nine paired exposures of the actual native strands. Recheck root attachment and the field of directions on sites outside the guide fit."""
            return fit(system,parent,folder,cfg,view)
        search(SimpleNamespace(proposal=update,criterion=criterion),prev,record,name,views,errors=(GuideFailure,))


if __name__=='__main__':
    main()
