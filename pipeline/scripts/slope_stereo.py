"""Single-view, constrained shape-from-shading with a measured forward derivative.

Angle sweeps are synthetic perturbations of the same mesh. No additional
photographs or independent surface normals are implied by the sweep.
"""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
import cv2 as cv
from scipy.linalg import hadamard
from .regions import blur,smooth
from .common import ROOT,CP,read,write,digest
from .transport import LUMA

OPT=read(ROOT/'configs/slope-stereo.json')


def directions(step):
    return hadamard(8)[:,[1,3,5]].astype('d')*step


def differential(axes,images):
    if len(axes)!=len(images) or not np.allclose(axes.mean(0),0.) or np.linalg.matrix_rank(axes)!=3:
        raise ValueError('Incomplete surface tilt basis')
    operator=np.linalg.pinv(axes)
    base=images.mean(0)
    J=np.tensordot(images,operator.astype('f').T,axes=(0,0))
    return base,J


def gradient_map(jacobian,focal,z,sensor):
    """Normal derivative per mm per pixel for a perspective camera.

    The projection Jacobian is evaluated at pixel centres and its transpose
    lifts an image gradient to a spatial one. The shader normalization
    projects out the component parallel to the normal.
    """
    h,w=z.shape
    y,x=np.mgrid[:h,:w].astype('f')
    dx=(x+.5-w/2.)/w*sensor[0]
    dy=(y+.5-h/2.)/h*sensor[1]
    fx,fy=focal*w/sensor[0],focal*h/sensor[1]
    j=jacobian
    out=np.empty((*j.shape[:3],2),'f')
    out[:,:,:,0]=-(j[:,:,:,0]-j[:,:,:,2]*(dx/focal)[:,:,None])*(fx/z)[:,:,None]
    out[:,:,:,1]=-(j[:,:,:,1]-j[:,:,:,2]*(dy/focal)[:,:,None])*(fy/z)[:,:,None]
    return out


def path_quality(predicted,shown,w):
    def rms(z):
        return np.sqrt(np.average(z*z,weights=w))
    diff=rms(predicted-shown)
    observed=rms(shown)
    measured=rms(predicted)
    alignment=np.average(predicted*shown,weights=w)/max(1.e-9,measured*observed)
    ratio=diff/max(1.e-9,observed)
    return dict(expected=measured,observed=observed,relative=ratio,alignment=alignment,
                valid=bool(alignment>.79 and ratio<.605 and observed>.0024))


def source_band(source,incumbent,valid,px,band):
    delta=(source-incumbent)@LUMA
    def filt(r):
        return blur(delta*valid,px*r)/np.maximum(.006,blur(valid,px*r))
    return (filt(band[0])-filt(band[1]))*valid


def capture(parent,folder,opt=OPT):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    step=opt['tangent_angle']
    modes=directions(step)
    trial=np.array(opt['tests'])*step
    variations=np.vstack([modes,trial,-trial,np.zeros((1,3))])
    info=dict(scene=digest(parent/'portrait.blend'),options=opt,
            perturbations=variations.tolist(),source=parent.name)
    plan=folder/'angles.json'
    if plan.is_file() and read(plan)!=info:
        raise ValueError('Changed slope experiments')
    write(plan,info)
    state=folder/'complete.json'
    if not state.exists():
        blender('angle-response','probe_tilt',folder,file=parent/'portrait.blend',log=folder/'directions.log')
    rec=read(state)
    if len(rec['entries'])!=len(variations) or rec['plan']!=digest(plan):
        raise ValueError('Missing normal exposures')
    return len(variations)


def stencil(height,k):
    y,x=np.gradient(height)
    return x*k[:,:,0]+y*k[:,:,1]


def inverse(k,goal,weight,opt=OPT):
    """Integrate a spatially varying first-order shading field, anchored to the previous surface.

    The unknown is height, not 2 independent normal components. A first and
    second order regularizer penalizes steep steps and checkerboard modes.
    Pixels with zero trust may carry a neighbouring surface gradient but no
    photometric residual participates there.
    """
    from scipy.sparse import coo_matrix,diags,eye
    from scipy.sparse.linalg import cg
    h,w=goal.shape
    active=(blur(weight.astype('f'),1.31)>.024)
    active[[0,-1],:]=False
    active[:,[0,-1]]=False
    n=int(active.sum())
    if n==0:
        raise ValueError('No slope observations')
    index=np.full((h,w),-1,'i')
    index[active]=np.arange(n,dtype='i')
    def operator(parts):
        row=[];col=[];values=[]
        for dx,dy,factor in parts:
            neighbour=np.roll(index,(-dy,-dx),axis=(0,1))[active]
            valid=neighbour>=0
            row.append(np.flatnonzero(valid))
            col.append(neighbour[valid])
            values.append(np.broadcast_to(factor,(n,))[valid])
        return coo_matrix((np.concatenate(values),(np.concatenate(row),np.concatenate(col))),
                           shape=(n,n)).tocsr()
    x,y=k[active].astype(float).T
    # Central differences of the normal response and a five-point Laplacian.
    A=operator([(1,0,x*.5),(-1,0,-x*.5),(0,1,y*.5),(0,-1,-y*.5)])
    laplacian=operator([(0,0,4.),(1,0,-1.),(-1,0,-1.),(0,1,-1.),(0,-1,-1.)])
    penalty=(opt['ridge']*eye(n)+opt['membrane']*laplacian+opt['bend']*(laplacian.T@laplacian)).tocsr()
    val=goal[active].astype('d')
    w0=weight[active].astype('d')
    z=np.zeros(n,'d')
    records=[]
    for _ in range(opt['irls']):
        r=A@z-val
        weight_now=w0/np.hypot(1.,r/opt['robust'])
        AT=A.T@diags(weight_now)
        H=(AT@A+penalty).tocsr()
        target=AT@val
        M=diags(1./H.diagonal())
        h0,stop=cg(H,target,x0=z,M=M,rtol=2.e-5,atol=1.e-9,maxiter=opt['cg_steps'])
        if not np.isfinite(h0).all() or stop<0:
            raise ValueError('Singular shading response')
        rel=np.linalg.norm(H@h0-target)/max(1.e-8,np.linalg.norm(target))
        records.append(dict(relative=rel,code=stop))
        z=h0
    bound=opt['limit_mm']
    z=bound*np.tanh(z/bound)
    out=np.zeros((h,w),'f')
    out[active]=z
    rms=lambda q:np.sqrt(np.average(q*q,weights=w0))
    audit=dict(rms_before=rms(val),rms_after=rms(A@z-val),height_rms_mm=rms(z),
          peak_mm=abs(z).max(),variable_pixels=n,steps=records)
    return out,audit


class InsufficientSlope(ValueError):
    """The held-out perturbations or shifted arcs did not generalize."""


def observations(data):
    from .feedback import WORK
    from .practicals import to_display
    from .ray_map import exposure
    desc=read(data/'angles.json')
    cfg=read(WORK/desc['source']/'params.json')['camera']
    opt=desc['options']
    state=read(data/'complete.json')
    def get(i):
        if digest(data/('%02d.exr'%i))!=state['entries'][i]['sha']:
            raise ValueError('Tilt experiment changed')
        return to_display(exposure(data,'%02d'%i),cfg['gamma'],cfg['exposure'])
    axes=directions(opt['tangent_angle'])
    count=len(axes)
    _,J=differential(axes,np.stack([get(i) for i in range(count)]))
    check=[]
    tests=desc['perturbations'][count:count+len(opt['tests'])]
    for i,trial in enumerate(tests,count):
        predicted=np.einsum('hwci,i->hwc',J,np.array(trial,'f'))
        observed=(get(i)-get(i+len(tests)))*.5
        check.append([predicted@LUMA,observed@LUMA])
    return get(len(state['entries'])-1),J,check


def reliability(checks,parts,allowed,px):
    """Reject poorly predicted spectral changes before interpreting the photograph."""
    report=[]
    confidence=[]
    for yp,yo in checks:
        prediction,observed=[blur(a,2.05*px) for a in [yp,yo]]
        report.append({k:path_quality(prediction,observed,allowed*v)
                    for k,v in parts.items() if (allowed*v).sum()>121})
        rms=lambda a:np.sqrt(blur(a*a,3.82*px)+.000001)
        error=rms(yp-yo)
        amplitude=rms(yo)
        support=smooth((amplitude-.0015)/.0072)*smooth((1.11-error/amplitude)/.7)
        confidence.append(support)
    valid=np.zeros(allowed.shape,'f')
    sections={}
    for k,mask in parts.items():
        success=sum(t.get(k,{}).get('valid',False) for t in report)
        sections[k]=success
        if success==len(checks):
            valid=np.maximum(valid,mask)
    if valid.sum()<940:
        raise InsufficientSlope('No region with two independent slope controls')
    trust=smooth(blur(valid,2.5*px))*np.mean(confidence,axis=0)
    return trust,dict(controls=report,transferred=sections)


def evidence(parent,view,height,width,registration):
    from .evaluate import sample_regions
    from .reflectance import protected
    from .hair_density import geometry
    from .regions import masks,inflate
    from .rebalance import absolute_gain
    size=width,height
    source=view['rgb'].shape[:2]
    px=view['row']['face_width_px']/710.
    def reduce(a):
        return cv.resize(a.astype('f'),size,interpolation=cv.INTER_AREA)
    parts=sample_regions(view)
    guard=masks(view)
    exclude=inflate(np.maximum.reduce([guard[k] for k in
             ['eyes','lip','frame','brow','nostrils','scalp']]),4.73*px)
    xy=1.-blur(exclude,1.43*px)
    cast=protected(view)
    obs=guard['skin']*xy*(1.-cast)
    maskset={k:reduce(parts[k]) for k in ['forehead','cheek_left','cheek_right','periocular','nose','skin']}
    cam,z,_=geometry(parent)
    depth=reduce(np.clip(z,232.,587.))
    with np.load(registration/'visibility.npz') as m:
        bare=reduce(m['surface'])
        filaments=reduce(m['fibre'])
    with np.load(registration/'registered.npz') as m:
        atlas=absolute_gain(m['screen'],m['trust'],source,(height,width),1.85*px)
    coverage=reduce(obs)*smooth((bare-.62)/.35)*smooth((atlas-.184)/.694)
    coverage*=smooth((filaments-.73)/.267)*smooth((blur(filaments,2.61*px)-.62)/.34)
    coverage*=1.-.83*reduce(parts['beard'])
    return np.clip(coverage,0.,1.),maskset,cam,depth,px*width/source[1]


def metrics(y,estimate,weight,held,regions,px,band):
    def filter(z):
        return blur(z,band[0]*px)-blur(z,band[1]*px)
    a,b=[filter(rgb@LUMA) for rgb in [y,estimate]]
    def assess(w):
        avg=lambda v:np.average(v,weights=w)
        spread=lambda v:np.sqrt(.000006+blur(v*v,6.37*px))
        e=avg(np.abs(a-b))
        f=avg(abs(spread(a)-spread(b)))
        hi=avg(np.hypot(a-b,.024)-.024)
        den=np.sqrt(avg(a*a)*avg(b*b)+1.e-13)
        return dict(magnitude=e,energy=f,correlation=avg(a*b)/den,loss=e+.48*f+.38*hi)
    valid=weight*held
    return dict(full=assess(weight),check=assess(valid),zones={k:assess(valid*m) for k,m in regions.items()
             if (valid*m).sum()>48.})


def solve(parent,folder,view,data,registration,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    cv.setNumThreads(5)
    base,J,tests=observations(data)
    h,w=base.shape[:2]
    support,regions,cam,depth,px=evidence(parent,view,h,w,registration)
    size=w,h
    source=cv.resize(view['rgb'].astype('f')/255.,size,interpolation=cv.INTER_AREA)
    rendered=load_rgb(parent/'matched.png',size)
    trust,record=reliability(tests,regions,support,px)
    write(folder/'verification.json',record)
    jac=gradient_map(J,cam.f,depth,view['rgb'].shape[1::-1])
    # Reduce sampling noise in the derivative while retaining the regional specular gain.
    k=np.einsum('hwci,c->hwi',jac,LUMA)
    k=.717*blur(k,1.94*px)+.283*blur(k,.91*px)
    gradient_scale=np.linalg.norm(k,axis=2)
    stable=smooth((gradient_scale-.094)/.406)
    reliable=smooth((trust-opt['min_confidence'])/.62)*stable*support
    brightness=np.maximum(rendered.max(2),source.max(2))
    known=smooth((.974-brightness)/.139)*smooth((np.minimum(base.mean(2),rendered.mean(2))-.059)/.143)
    reliable*=known
    y,x=np.ogrid[:h,:w]
    tile=opt['validation_block']
    held=(x//tile+3*(y//tile))%9==4
    band=opt['photo_band']
    train=(~held)*reliable
    presence=(train>.037).astype('f')
    color=source-rendered
    chroma=abs(color-color.mean(2,keepdims=True))
    # Shading prediction is conservative around pigment transitions and highlights.
    chromatic=np.sqrt(blur((chroma**2).mean(2)*presence,1.42*px)/np.maximum(.17,blur(presence,1.42*px)))
    weight=train/(1.+(chromatic/.024)**1.4)
    if weight.sum()<3600 or (held*reliable).sum()<405:
        raise InsufficientSlope('Too few healthy control sites')
    target=source_band(source,rendered,presence,px,band)
    target=.085*np.tanh(target/.085)
    height,report=inverse(k,target,weight,opt)
    # Do not leak paired reference samples back into the fit.
    height*=smooth((blur(reliable,2.61*px)-.021)/.391)
    response=stencil(height,k)
    scale=np.clip(np.linalg.norm(jac,axis=3).mean(2),.21,4.)
    stats=lambda y:metrics(source,y,reliable,held,regions,px,band)
    initial=stats(rendered)
    scores=[]
    for gain in opt['amplitudes']:
        test=np.clip(rendered+gain*response[:,:,None],0.,1.)
        measures=stats(test)
        scores.append(dict(amplitude=gain,**measures))
    # Cross-validation blocks do not contribute to the inverse solve.
    chosen=min(scores,key=lambda s:s['full']['loss']+.61*s['check']['loss'])
    np.savez_compressed(folder/'patch.npz',height=height,confidence=reliable,validation=held,
                  gradient=k,response=response)
    png(folder/'estimated_height.png',.5+.5*height/opt['limit_mm'])
    png(folder/'calibration.png',np.dstack([support,trust,reliable]))
    png(folder/'response.png',.5+4.2*response)
    audit=dict(parent=digest(parent/'portrait.blend'),calibration=record,earlier=initial,
          selected=chosen,tests=scores,transfer=report,options=opt,px=px,
          differential_rms=np.sqrt(np.average(scale**2,weights=reliable)),samples=int((weight>.1).sum()),
          registered=digest(registration/'registered.npz'),verification_sites=int(((reliable>.18)&held).sum()))
    write(folder/'estimate.json',audit)
    return audit


def transfer(field,screen,index,trust,atlas,sensor):
    from .raster import sample
    if not (np.all(np.diff(index)>0) and min(index)>=0 and max(index)<atlas[0]*atlas[1]):
        raise ValueError('UV indices are duplicated or out of bounds')
    delta=sample(field,(screen+.5)*np.asarray(field.shape[1::-1])/sensor[::-1]-.5)
    value=np.zeros(atlas,'f')
    value.ravel()[index]=delta*trust
    return value


def reconstruct(parent,folder,view,source,registration,opt):
    import os,shutil
    from .common import CONFIG
    from .bake import vertex_height
    from .final_bake import bake_displacements
    from .generate_textures import png
    state=read(folder/'estimate.json')
    if state['parent']!=digest(parent/'portrait.blend') or state['registered']!=digest(registration/'registered.npz'):
        raise ValueError('Height field from a different mesh')
    scale=state['selected']['amplitude']
    atlas=(CONFIG['textures']['size'],)*2
    shape=view['rgb'].shape[:2]
    with np.load(registration/'registered.npz') as uv:
        xy=uv['screen']
        wt=smooth(uv['trust']/.93)
        idx=uv['index']
    with np.load(folder/'patch.npz') as data:
        d=transfer(data['height']*scale,xy,idx,wt,atlas,shape)
        m=transfer(blur(data['confidence'],3.85),xy,idx,wt,atlas,shape)
    high=folder/'sculpt'
    high.mkdir(exist_ok=True)
    audit=read(source/'topology.json')
    inspection=read(source/'inspection.json')
    if audit['delta_sha']!=inspection['delta_sha'] or audit['delta_sha']!=digest(folder/'delta.npy'):
        raise ValueError('Inconsistent reference geometry')
    inspection.update(source=folder.name,relief_parent=source.relative_to(CP).as_posix())
    write(high/'inspection.json',inspection)
    mesh=high/'registered.npz'
    if not mesh.is_file():
        try:
            os.link(source/mesh.name,mesh)
        except OSError:
            shutil.copyfile(source/mesh.name,mesh)
    if digest(mesh)!=digest(source/mesh.name):
        raise ValueError('Unexpected previous base shape')
    with np.load(mesh) as geo:
        v,n,q,uv=(geo[k] for k in ('v','n','q','uv'))
    with np.load(source/'height_sources.npz') as values:
        photo,art=(values[k] for k in ('photo','procedural'))
    update=vertex_height(q,uv,d)
    evidence=np.clip(vertex_height(q,uv,m),0.,1.)
    current=photo+update
    # Attenuate the independent pore contribution only where a photometric
    # estimate is reliable. Keep the two sources distinct on the sculpt.
    background=art*(1.-evidence*opt['attenuation'])
    active=evidence>.12
    if not active.any():
        raise InsufficientSlope('Measured height did not reach the high resolution surface')
    png(high/'correction_uv.png',.5+.336*d/opt['limit_mm'])
    np.savez_compressed(high/'change.npz',correction=update,old_micro=art,new_micro=background,confidence=evidence)
    rms=lambda t:np.sqrt(np.mean(t[active]**2))
    info=dict(sites=int(active.sum()),height_change_mm=rms(update),prior_rms_mm=rms(photo),
             peak_mm=np.max(abs(update)),new_rms_mm=rms(current),micro_rms_mm=[rms(art),rms(background)],
             method='Integrable shading residual. Estimated sign and metric amplitude from one view, guarded by synthetic controls.')
    write(high/'change.json',info)
    bake_displacements(high,audit,inspection,v,n,q,uv,current,background,CONFIG['textures']['displacement_mm'])
    return info


def update(parent,folder,cfg,view,ref,registration,opt):
    from .anchor import proposal as seat
    if not (folder/'estimate.json').exists():
        solve(parent,folder,view,ref,registration,opt)
    report=read(folder/'estimate.json')
    high=folder/'sculpt'
    if not (high/'topology.json').is_file():
        reconstruct(parent,folder,view,CP/cfg['material']['bake_dir'],registration,opt)
    shape=read(high/'topology.json')
    if (shape['triangle_reversals'] or shape['backfacing_normals'] or shape['contact']['minimum']<-.0001
         or shape['non_neighbor_intersections'] or shape['bake_coverage']<.997 or
         shape['delta_sha']!=digest(folder/'delta.npy')):
        raise ValueError('Reconstructed skin failed the mesh gate')
    cfg['material']['bake_dir']=high.relative_to(CP).as_posix()
    seated=seat(parent,folder,cfg,view)
    if any(q['after']['unattached'] or q['after']['submerged_tips'] for q in seated['diagnostics'].values()):
        raise ValueError('New relief detached hairs')
    cfg['quality']=opt['samples']
    return dict(geometry=read(high/'change.json'),controls=report['calibration'],options=opt,
           measured=report['transfer'],contact=seated['diagnostics'],sample_count=report['samples'])


def proposal(parent,folder,cfg,view):
    """Measure signed changes in Cycles radiance with respect to three axes of the skin normal. On reliable regions, solve for integrable changes in millimetres of skin relief. Rebuild the displaced sculpt, bake its height and normals, and test the attached Curves."""
    from .ray_map import RESULT
    experiment=folder/'angles'
    capture(parent,experiment,OPT)
    return update(parent,folder,cfg,view,experiment,RESULT,OPT)


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    from .analyze_photos import selected
    from .evaluate import sample_regions
    from .papillary import compare
    view=selected()[0]
    opt=read(folder/'changes.json')['updates']['options']
    with np.load(folder/'patch.npz') as data:
        weight,held=data['confidence'],data['validation']
    size=weight.shape[::-1]
    scale=view['row']['face_width_px']/710.*size[0]/view['rgb'].shape[1]
    parts=sample_regions(view)
    masks={k:cv.resize(parts[k].astype('f'),size,interpolation=cv.INTER_AREA)
            for k in ['forehead','cheek_left','cheek_right','nose','periocular','skin']}
    actual=cv.resize(view['rgb'].astype('f')/255.,size,interpolation=cv.INTER_AREA)
    pics=[load_rgb(p/'matched.png',size) for p in (parent,folder)]
    result=[metrics(actual,pic,weight,held,masks,scale,opt['photo_band']) for pic in pics]
    energies=[compare(actual@LUMA,pic@LUMA,{k:v*weight for k,v in masks.items()},scale) for pic in pics]
    a,b=result
    profile=consistency(parent,folder,before,after,list(masks))
    gain=a['full']['loss']/b['full']['loss']-1.
    ok=(gain>opt['loss_gain'] and b['check']['loss']<=a['check']['loss']*1.009
        and energies[1]['loss']<energies[0]['loss']*1.013
        and profile['aligned'][1]>profile['aligned'][0]-.014
        and profile['dino'][1]<profile['dino'][0]*1.032)
    return bool(ok),dict(fraction=gain,band=result,texture_spectrum=energies,**profile)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'variation','depth_field','p106_gradient',
           'front face skin bare_face right45',errors=(InsufficientSlope,))
