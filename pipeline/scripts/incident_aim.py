"""Search full physical orientation of one packed HDR room. No material or facial edits."""
from . import incident_light as il,window_transport as wt
from .common import ROOT,CP,OUT,REPORT,digest,read,write
from .journal import signature
import numpy as np
from scipy.spatial.transform import Rotation

OPT=read(ROOT/'configs/incident-aim.json')
PAGE=il.INDEX/'angles'
WORK=CP/'rehearsal/incident-aim'


def sweep(radiance,rotations):
    """Redistribute incident energy in equal areas with continuous polar and azimuthal weights."""
    if (radiance.ndim!=3 or radiance.shape[-1]!=3 or rotations.ndim!=3 or rotations.shape[1:]!=(3,3)
        or not rotations.size or np.min(radiance)<0 or not np.isfinite(radiance).all()
        or not np.allclose(rotations.transpose(0,2,1)@rotations,np.eye(3),atol=1e-6)
        or not np.allclose(np.linalg.det(rotations),1.,atol=1e-6)):
        raise ValueError('Unknown radiance or improper rotation')
    nr,nc,_=radiance.shape
    dirs=wt.directions(nr,nc)
    # Blender mapping is from world to source, so the inverse acts on incident directions.
    x,y,z=np.moveaxis(dirs@rotations,2,0)
    # The terminal rings of the equal-area grid sit below the poles.
    # Share the excess at a pole across its entire ring, preserving azimuthal moments.
    zmax=1.-1./nr
    angular=np.minimum(1.,np.sqrt((x*x+y*y)/(1.-zmax*zmax)))
    i=np.clip(.5*nr*(1-z)-.5,0,nr-1)
    j=nc*(.5-np.arctan2(y,x)/(2.*np.pi))-.5
    ri=np.floor(i).astype(np.int32)
    cj=np.floor(j).astype(np.int32)
    n=len(rotations)
    m=len(dirs)
    result=np.zeros((n*m,3))
    starts=m*np.arange(n,dtype=np.int32)[:,None]
    for positive,ring in [(True,0),(False,nr-1)]:
        delta=(1.-angular)*((z>0)==positive)
        radiance_sum=delta@radiance.reshape(-1,3)
        result.reshape(n,nr,nc,3)[:,ring]+=radiance_sum[:,None]/nc
    for dy in range(2):
        for dx in range(2):
            loc=starts+(cj+dx)%nc+np.minimum(ri+dy,nr-1)*nc
            w=angular*(1-np.abs(i-ri-dy))*(1-np.abs(j-cj-dx))
            for c in range(3):
                result[:,c]+=np.bincount(loc.ravel(),(w*radiance[...,c].ravel()).ravel(),minlength=n*m)
    return result.reshape(n,m,3).transpose(1,0,2)


def dials(estimate,target,use):
    """Tune incident power and color on the training samples only."""
    if (estimate.ndim!=3 or estimate.shape[2]!=3 or target.shape!=(len(estimate),3)
        or use.shape!=(len(target),) or use.dtype!=bool or use.sum()<32 or (~use).sum()<16
        or not np.isfinite(estimate[use]).all() or not np.isfinite(target[use]).all()
        or np.min(estimate[use])<=0 or np.min(target[use])<=0):
        raise ValueError('A positive registered exposure and separate spatial reserve are required')
    r=np.log(target[use,None])-np.log(estimate[use])
    offset=np.median(r,axis=0)
    lum=np.array([.2126,.7152,.0722])
    power=np.clip(np.exp(offset@lum),*OPT['metalimit'])
    tint=np.clip(np.exp(offset)/power[:,None],1.-OPT['balance'],1.+OPT['balance'])
    diff=np.abs(r-np.log(tint*power[:,None])[None,:])@lum
    q=np.quantile(diff,[.5,.85],axis=0)
    return np.column_stack([power,tint,q.T,.63*q[0]+.37*q[1]])


def probes():
    from .runtime import blender
    base,screen,typed=il.design()
    response=read(il.INDEX/'response.json')
    doc=ROOT/response['control']['source']/'exposure.json'
    model=doc.with_name('portrait.blend')
    spec=dict(source=digest(model),recipe=digest(doc),state=read(doc)['state'],options=OPT,
        edges=digest(ROOT/'scripts/trace_reflection.py'),worker=digest(ROOT/'scripts/probe_incident_aim.py'),
        optical_fit=digest(CP/'03_relief/fit.json'),lab=screen['sha'])
    if spec['source']!=read(doc)['model'] or spec['recipe']!=response['control']['inputs']['exposure']:
        raise ValueError('Camera has changed')
    root=WORK/signature(None,spec,[])[:16]
    target=root/'probe.json'
    if not target.exists():
        write(target,spec)
    if read(target)!=spec:
        raise ValueError('Expected a registered spectacle sensor')
    if not (root/'collected.json').is_file():
        blender('Measure angular response','probe_incident_aim',target,file=model,log=root/'rays.log')
    shot=read(root/'collected.json')
    if shot['spec']!=digest(target) or shot['vectors']!=digest(root/'directions.npz'):
        raise ValueError('Damaged correspondences')
    with np.load(root/'directions.npz') as data:
        directions=[data[k] for k in ['R','L']]
    return base,root,directions


def fit_matrix(geometry):
    src=geometry['normals']
    rays=wt.directions(wt.OPT['rows'],wt.OPT['columns'])
    terms=[]
    for i in range(0,len(src),128):
        ids=slice(i,i+128)
        terms.append(wt.transfer(rays,src[ids],geometry['sight'][ids],geometry['visible'][ids],wt.OPT['roughness']))
    diffuse,specular=(np.concatenate(qa) for qa in zip(*terms))
    return [np.asarray(diffuse*geometry['albedo'][:,k:k+1]+specular,'f') for k in range(3)]


def lens_cells(guide):
    from scipy.spatial import cKDTree
    tree=cKDTree(wt.directions(wt.OPT['rows'],wt.OPT['columns']))
    if len(guide)!=2:
        raise ValueError('Both eyes required')
    return [np.bincount(tree.query(d)[1],minlength=tree.n).astype(float)/len(d) for d in guide]


def brightness(lobes,spectral_gains,measurements):
    weights=spectral_gains[:,0:1]*spectral_gains[:,1:4]*np.array([.2126,.7152,.0722])
    y=np.einsum('ijk,jk->ij',lobes,weights)
    regions=[]
    for q in measurements:
        nz=q>0.
        parts=y[nz]
        ix=np.argsort(parts,axis=0)
        cdf=np.cumsum(q[nz][ix],axis=0)
        data=[q[nz]@parts]
        for p in (.95,.99):
            data.append(parts[ix[(cdf>=p).argmax(0),np.arange(len(weights))],np.arange(len(weights))])
        regions.append(np.column_stack(data))
    return np.max(regions,axis=0)


def rotations():
    from scipy.stats import qmc
    t=qmc.Sobol(3,scramble=True,seed=OPT['seed']).random_base2(OPT['exponent'])
    a,b,u=t.T
    x=2*np.pi*a
    y=2*np.pi*b
    quaternion=np.column_stack((np.sqrt(1.-u)*np.sin(x),np.sqrt(1.-u)*np.cos(x),
                               np.sqrt(u)*np.sin(y),np.sqrt(u)*np.cos(y)))
    initial=Rotation.from_euler('z',np.arange(wt.OPT['columns'])*2.*np.pi/wt.OPT['columns'])
    return np.concatenate([initial.as_matrix(),Rotation.from_quat(quaternion).as_matrix()])


def select(angles,values,arr,base):
    cfg=OPT['metric']
    mean,q95,q99=arr.T
    extra=(cfg['angular']*mean+cfg['high95']*np.maximum(0.,q95-cfg['target'])+
           cfg['high99']*np.maximum(0.,q99-OPT['guide_max']))
    order=np.argsort(values[:,-1]+extra)
    primary=[]
    for i in order:
        # Reject near-duplicates using the angle between the main light directions.
        if i<wt.OPT['columns']:
            continue
        direction=base@angles[i]
        if any(np.dot(direction,p['direction'])>np.cos(np.deg2rad(OPT['distance'])) for p in primary):
            continue
        primary.append(dict(id=int(i),angles=Rotation.from_matrix(angles[i]).as_euler('xyz').tolist(),
                  gain=float(values[i,0]),tint=values[i,1:4].tolist(),fit=float(values[i,-1]),
                  guide=arr[i].tolist(),rank=float(values[i,-1]+extra[i]),direction=direction.tolist()))
        if len(primary)==OPT['pilot_count']:
            break
    return primary


def survey():
    source,root,guide=probes()
    cams=lens_cells(guide)
    with np.load(source/'points.npz') as v:
        data={k:v[k] for k in v}
    mats=fit_matrix(data)
    angles=rotations()
    settings=dict(orientation=OPT,geometry=digest(source/'points.npz'),
       rays=digest(root/'directions.npz'),worker=digest(ROOT/'scripts/incident_aim.py'),
       count=len(angles),screen=digest(il.INDEX/'screen.json'))
    store=root/signature(None,settings,[])[:16]
    store.mkdir(exist_ok=True)
    results={}
    for key in wt.OPT['rooms']:
        with np.load(source/(key+'.npz')) as z:
            lobes=z['lobes']
            reference=z['predictions']
        peak=np.argmax(lobes.reshape(-1,3)@np.array([.2126,.7152,.0722]))
        direction=wt.directions(*lobes.shape[:2])[peak]
        target=store/(key+'.npz')
        receipt=store/(key+'.json')
        if not receipt.is_file():
            rows=[]
            sensor=[]
            errors=[]
            n=OPT['block']
            for i in range(0,len(angles),n):
                light=sweep(lobes,angles[i:i+n])
                new=np.stack([mat@np.ascontiguousarray(light[...,k],dtype='f')
                        for k,mat in enumerate(mats)],axis=-1)
                q=dials(new,data['reference'],data['fit'])
                rows.append(q)
                sensor.append(brightness(light,q,cams))
                if i<reference.shape[1]:
                    first=reference[:,i:i+n]
                    errors.append(np.abs(first-new[:,:first.shape[1]]).max())
                if i%(n*32)==0:
                    print(key,i,'orientations, best training loss',min(v[:,-1].min() for v in rows),flush=True)
            error=float(np.max(errors))
            if error>5.e-5:
                raise ValueError('Full sphere did not reproduce yaw-only meter '+str(error))
            np.savez(target,dials=np.concatenate(rows),angular=np.concatenate(sensor),angles=angles)
            write(receipt,dict(sha=digest(target),yaw_check=error,illumination=digest(source/(key+'.npz'))))
        record=read(receipt)
        if record['sha']!=digest(target) or record['illumination']!=digest(source/(key+'.npz')):
            raise ValueError('Changed radiance or sensitivity')
        with np.load(target) as db:
            if not np.array_equal(angles,db['angles']):
                raise ValueError('Unverified orientation')
            table=select(angles,db['dials'],db['angular'],direction)
        print(key,[(t['id'],round(t['fit'],4),np.round(t['direction'],2).tolist()) for t in table],flush=True)
        results[key]=dict(measurement=record,candidates=table)
    rec=dict(**settings,folder=store.relative_to(ROOT),rooms=results)
    write(PAGE/'direction.json',rec)
    return rec
