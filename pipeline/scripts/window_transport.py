"""Orientation proposals from a measured HDR dome and diffuse plus GGX direct transfer.

The discrete transport matrix ranks rotations. It is never used as final shading.
Selected rotations must be rendered in Cycles with the original floating-point map.
"""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
from .common import ROOT,REPORT,MODELS,CP,OUT,read,write,digest

OPT=read(ROOT/'configs/window-transport.json')
WORK=CP/'rehearsal/daylight'
INDEX=REPORT/'studies/daylight'


def directions(rows,cols):
    if min(rows,cols)<4:
        raise ValueError('Angular grid too small')
    z=1.-(np.arange(rows)+.5)*2./rows
    phi=2.*np.pi*(.5-(np.arange(cols)+.5)/cols)
    nx=np.maximum(1.-z*z,0.)**.5
    return np.stack((np.outer(nx,np.cos(phi)),np.outer(nx,np.sin(phi)),np.repeat(z[:,None],cols,axis=1)),
                 axis=-1).reshape(-1,3)


def radiance(light,rows,cols):
    if (light.ndim!=3 or light.shape[-1]!=3 or min(rows,cols)<4 or light.shape[1]%cols
           or light.shape[0]<rows or not np.isfinite(light).all() or np.min(light)<0.):
        raise ValueError('Expected nonnegative linear equirectangular radiance')
    # Integrate partial pixel rows uniformly in cos(theta) rather than latitude.
    h=light.shape[0]
    z=np.cos(np.pi*np.arange(h+1)/h)
    bands=np.linspace(1.,-1.,rows+1)[:,None]
    high=np.minimum(z[None,:-1],bands[:-1])
    low=np.maximum(z[None,1:],bands[1:])
    overlap=np.maximum(0.,high-low)*(.5*rows)
    means=light.reshape(h,cols,-1,3).mean(2,dtype=float)
    result=(overlap@means.reshape(h,-1)).reshape(rows,cols,3)
    return result


def rotate(grid):
    if grid.ndim!=3 or grid.shape[-1]!=3 or not np.isfinite(grid).all():
        raise ValueError('Invalid environment')
    return np.stack([np.roll(grid,k,axis=1).reshape(-1,3) for k in range(grid.shape[1])],axis=1)


def transfer(rays,normals,sight,clear,roughness):
    if (rays.ndim!=2 or normals.ndim!=2 or normals.shape!=sight.shape or rays.shape[1]!=3
        or normals.shape[1]!=3 or not .1<=roughness<=1 or clear.dtype!=bool
        or clear.shape!=(len(normals),len(rays)) or not clear.size or
        any(not np.allclose(np.linalg.norm(q,axis=1),1.,atol=2e-5) for q in (rays,normals,sight))):
        raise ValueError('Invalid transport basis')
    nl=(normals@rays.T).clip(0.,1.)
    nv=np.sum(normals*sight,axis=1,keepdims=True).clip(0.,1.)
    # Cosine quadrature is exact for constant radiance on an axis-aligned
    # even grid. Solid angle per sample is 4*pi/N.
    diffuse=nl*clear*(4./len(rays))
    vl=(sight@rays.T).clip(-1.,1.)
    vh=np.sqrt(np.maximum(.5*(1.+vl),1.e-9))
    nh=np.clip((nv+nl)/(2.*vh),0.,1.)
    a2=roughness**4
    nd=a2/np.maximum((1.+(a2-1.)*nh**2)**2,1e-10)
    smith=lambda c:2.*c/(c+np.sqrt(a2+(1.-a2)*c*c))
    fresnel=OPT['refl']+(1.-OPT['refl'])*(1.-vh)**5
    specular=clear*nd*smith(nl)*smith(nv)*fresnel/(len(rays)*np.maximum(nv,.04))
    return diffuse,specular


def calibrate(estimates,reference,fit):
    if (estimates.ndim!=3 or estimates.shape[-1]!=3 or reference.shape!=(len(estimates),3)
            or fit.dtype!=bool or fit.shape!=(len(reference),) or min(fit.sum(),(~fit).sum())<12
            or np.min(estimates)<=0 or np.min(reference)<=0 or not np.isfinite(estimates).all()
            or not np.isfinite(reference).all()):
        raise ValueError('Positive matched RGB samples and an independent spatial reserve required')
    ratios=np.log(reference[:,None,:])-np.log(estimates)
    # A single exposure and a single constrained white balance for the entire room.
    target=np.median(ratios[fit],axis=0)
    balance=np.array([.2126,.7152,.0722])
    power=np.clip(np.exp(target@balance),*OPT['gain_limits'])
    limit=OPT['white_limit']
    tint=np.clip(np.exp(target)/power[:,None],1.-limit,1.+limit)
    diff=np.abs(ratios-np.log(power[None,:,None]*tint[None,:,:]))@balance
    rows=[]
    for i in range(len(power)):
        def cost(mask):
            residual=diff[mask,i]
            return float(np.median(residual)*.63+np.quantile(residual,.85)*.37)
        rows.append(dict(bin=i,yaw=float((i/len(power)+.5)%1.-.5)*2.*np.pi,
                   gain=float(power[i]),tint=tint[i].tolist(),fit=cost(fit),held=cost(~fit)))
    return rows


def selection(view):
    import cv2 as cv
    from .evaluate import sample_regions
    area=sample_regions(view)
    supported=cv.erode((area['skin']&~area['glasses']&~area['beard']).astype('uint8'),
                        np.ones((9,9),'uint8'))>0
    y,x=np.nonzero(supported)
    if len(y)<OPT['rays']*3:
        raise ValueError('Insufficient direct skin evidence')
    rng=np.random.default_rng(OPT['seed'])
    k=rng.choice(len(y),size=OPT['rays'],replace=False)
    samples=np.column_stack((x[k],y[k]))
    groups=samples//OPT['block']
    held=(groups[:,0]+groups[:,1]*3)%OPT['reserve_period']==0
    return samples,~held


def trace():
    from .analyze_photos import selected
    from .journal import signature
    from .runtime import blender
    version=read(OUT/'edit.json')
    scene=OUT/version['file']
    if digest(scene)!=version['sha'] or version['version']!='p234_canthus':
        raise ValueError('Run on the registered fit')
    src=selected()[0]
    x,learn=selection(src)
    sphere=directions(OPT['rows'],OPT['columns'])
    values=dict(pixels=x,fit=learn,rays=sphere)
    spec=dict(model=version['sha'],version=version['version'],photo=src['row']['sha256'],
             resolution=list(src['rgb'].shape[1::-1]),extract=digest(ROOT/'scripts/probe_window_transport.py'),
             offset=OPT['offset_m'],minimum=OPT['min_support'])
    key=signature(None,dict(source=spec,coords=x.tolist(),learn=learn.tolist(),grid=sphere.shape,
           sky=[OPT['rows'],OPT['columns']]),[])[:16]
    base=WORK/key
    base.mkdir(exist_ok=True,parents=True)
    inputs=base/'selection.npz'
    if not inputs.exists():
        tmp=base/'temporary.npz'
        np.savez(tmp,**values)
        tmp.replace(inputs)
    with np.load(inputs) as stored:
        if any(not np.array_equal(stored[k],v) for k,v in values.items()):
            raise ValueError('Measured rays changed')
    spec['selection']=digest(inputs)
    plan=base/'request.json'
    if not plan.exists():
        write(plan,spec)
    if read(plan)!=spec:
        raise ValueError('Changed study design')
    result=base/'traced.json'
    if not result.exists():
        blender('Registered face to environment visibility','probe_window_transport',base,
                file=scene,log=base/'intersections.log')
    meta=read(result)
    path=base/'visibility.npz'
    if (meta['request']!=digest(plan) or meta['model']!=version['sha'] or meta['sha']!=digest(path)
           or meta['count']<OPT['min_support'] or meta['max_projection_error_px']>.006):
        raise ValueError('Unverified visibility archive')
    print('Measured',meta['count'],'directions',meta['directions'],'file',path)
    return base,src,version,values


def shortlist(rows,count,minimum_deg):
    selected=[]
    for candidate in sorted(rows,key=lambda v:(v['fit'],v['yaw'])):
        if all(abs(np.angle(np.exp(1j*(candidate['yaw']-q['yaw']))))>=np.deg2rad(minimum_deg)
                    for q in selected):
            selected.append(candidate)
        if len(selected)==count:
            return selected
    raise ValueError('No distinct exposure proposals')


def integrate(rays,normals,sight,visible,albedo,lamps,block=160):
    if (albedo.shape!=normals.shape or len(lamps)!=len(rays) or lamps.shape[2]!=3
            or not np.isfinite(albedo).all() or albedo.min()<0. or block<1):
        raise ValueError('Incompatible transfer observations')
    size=lamps.shape[1]
    light=lamps.reshape(len(rays),-1).astype('f')
    values=[]
    for i in range(0,len(albedo),block):
        part=slice(i,i+block)
        d,s=transfer(rays,normals[part],sight[part],visible[part],OPT['roughness'])
        radiance=(d.astype('f')@light).reshape(-1,size,3)*albedo[part,None,:]
        values.append(radiance+(s.astype('f')@light).reshape(-1,size,3))
    return np.concatenate(values,axis=0)


def evidence(base,src,version,grid):
    import cv2 as cv
    from .regions import linear
    from .common import TEX
    with np.load(base/'visibility.npz') as z:
        keep=z['keep']
        pixel=grid['pixels'][keep]
        active=grid['fit'][keep]
        uv=z['uv']
        normals=z['normal']
        view=z['sight']
        visible=np.unpackbits(z['visible'],count=len(grid['rays']),axis=1).astype(bool)
    calibration=version['camera_response']['effective']
    gamma=calibration['gamma']
    exposure=calibration['exposure']
    photo=src['rgb'].astype('f')/255.
    scene_rgb=linear(np.maximum(photo,.001)**gamma)/(2.**exposure)
    original=cv.GaussianBlur(scene_rgb,(0,0),2.8)[pixel[:,1],pixel[:,0]]
    tex=TEX/'final/base_color.png'
    chart=cv.imread(str(tex),-1)
    if chart is None or chart.shape[2]!=3 or np.min(uv)<0 or np.max(uv)>1:
        raise ValueError('Unexpected skin asset')
    # Integrate the colour within one small texel neighbourhood on each side
    # of the optical footprint. The offline proposal omits subsurface transport.
    size=np.asarray(chart.shape[1::-1],float)
    points=((uv*[1.,-1.]+[0.,1.])*size-.5).astype('f')
    chart=cv.GaussianBlur(chart,(0,0),3.6)
    pigment=cv.remap(chart,points[None,:,:],None,cv.INTER_LINEAR)[0, :, ::-1].astype(float)
    pigment=linear(pigment/np.iinfo(chart.dtype).max)
    accepted=((visible.sum(1)>len(grid['rays'])*.10)&(pigment.min(1)>.012)
               &(original.min(1)>.012)&(original.max(1)<1.85))
    if accepted.sum()<OPT['min_support']:
        raise ValueError('Not enough valid UV and camera correspondences')
    print('Admitted',int(accepted.sum()),'reserve',int(np.sum(~active&accepted)),
          'albedo',np.round(np.quantile(pigment[accepted],.5,axis=0),3))
    core=dict(pixels=pixel,normals=normals,sight=view,visible=visible,albedo=pigment,
              fit=active,reference=original)
    return {k:v[accepted] for k,v in core.items()}


def run():
    import cv2 as cv
    from .common import TEX
    from .journal import signature
    base,src,version,grid=trace()
    config=dict(design=OPT,worker=digest(__file__),pose=digest(OUT/'edit.json'),
        visibility=digest(base/'traced.json'),skin=digest(TEX/'final/base_color.png'))
    directory=base/'angular'/signature(None,config,[])[:12]
    directory.mkdir(exist_ok=True,parents=True)
    result=directory/'observations.json'
    for spec in OPT['rooms'].values():
        if digest(MODELS/'lighting'/spec['file'])!=spec['sha256']:
            raise ValueError('Lighting file checksum mismatch')
    if not result.exists():
        data=evidence(base,src,version,grid)
        trials={}
        for room,spec in OPT['rooms'].items():
            image=cv.imread(str(MODELS/'lighting'/spec['file']),-1)
            if image is None or image.dtype!=np.float32 or np.min(image)<-.0001:
                raise ValueError('Need a real linear HDR dome')
            lobes=radiance(np.maximum(image[:,:,::-1],0.),OPT['rows'],OPT['columns'])
            y=integrate(grid['rays'],data['normals'],data['sight'],data['visible'],
                        data['albedo'],rotate(lobes))
            values=calibrate(np.maximum(y,1.e-6),data['reference'],data['fit'])
            accepted=shortlist(values,OPT['trials_per_room'],OPT['angle_interval_deg'])
            trials[room]=dict(ranking=values,accepted=accepted,ambient=lobes.mean((0,1)).tolist())
            print(room,[(v['bin'],round(v['gain'],4),round(v['fit'],4),round(v['held'],4)) for v in accepted])
            np.savez(directory/(room+'.npz'),predictions=y,lobes=lobes)
        np.savez(directory/'points.npz',**data)
        files={name:digest(directory/(name+'.npz')) for name in ['points',*OPT['rooms']]}
        write(result,dict(inputs=config,rooms=trials,files=files,fit=int(data['fit'].sum()),
                   held=int((~data['fit']).sum()),base=base.relative_to(ROOT)))
    rec=read(result)
    if (rec['inputs']!=config or any(digest(directory/(name+'.npz'))!=v for name,v in rec['files'].items())
        or any(shortlist(x['ranking'],OPT['trials_per_room'],OPT['angle_interval_deg'])!=x['accepted']
          for x in rec['rooms'].values())):
        raise ValueError('Unverified environment proposal')
    write(INDEX/'screen.json',dict(directory=directory.relative_to(ROOT),sha=digest(result),
          observations={k:v['accepted'] for k,v in rec['rooms'].items()},fit=rec['fit'],held=rec['held']))
    return rec


if __name__=='__main__':
    run()
