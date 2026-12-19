"""Optional single-portrait research comparison, evaluated separately from unrestricted geometry."""
from pathlib import Path
import numpy as np
import cv2 as cv
from .common import CP,ROOT,read,write,digest
from .pigment_benchmark import TARGET
from .feedback import WORK,load_rgb
from .polish import trial
from .regions import blur,smooth,linear,masks,inflate
from .dermal_solver import continuation,shared_indices
from .pigment import write_color,trusted_skin,measure,bound_delta,material_check
from .generate_textures import RAW,load_level,png,SIZE,pad
from .groom import unit
from .bake import recompute,check_normals
from .normal_prior import integrate,angles,calibrate_axes,domain
from .raster import sample
from .reconstruct_face import restore
from .periocular import validate_roots
from .advanced import register
from .local_fit import project
from .intrinsic import gray
from .mesh_audit import match_seams


def paired(a,b,weight,scale):
    """Difference of two decompositions after multiplicative colour alignment."""
    valid=(weight>.78)&(a.min(2)>.003)&(b.min(2)>.003)
    if valid.sum()<250:
        raise ValueError('Too little reliable pigment')
    ratio=np.maximum(.003,a)/np.maximum(.003,b)
    norm=np.median(ratio[valid],axis=0)
    delta=np.log(ratio/norm)
    delta=np.clip(delta,-.72,.64)
    field=continuation(delta,weight,scale)
    return blur(field,1.6*scale),norm


def load_pair():
    roi=read(TARGET/'roi.json')
    parent=WORK/roi['extra'][-1]
    cache=dict(np.load(TARGET/'observed.npz'))
    prior=dict(np.load(TARGET/(parent.name+'.npz')))
    return parent,np.array([roi['x'],roi['y']]),cache,prior


def normal_fit(parent,folder,cfg,view):
    """Compare face-specific normals with the same decomposition of a known Cycles render, under a non-commercial model licence."""
    anchor,origin,a,b=load_pair()
    if parent!=anchor:
        raise ValueError('The study requires its matched subject and render')
    camera=restore(CP/'03_relief')[0].cameras[0]
    old,_,q,uv=load_level(0,1)
    v=old+np.load(parent/'delta.npy')
    n=recompute(v,q)
    confidence=domain(view,v,q,n,camera)
    xy=camera.project(v)-origin
    base=n@camera.r.T
    x0,y0=origin
    width=a['albedo'].shape[0]
    area=np.s_[y0:y0+width,x0:x0+width]
    trust=trusted_skin(view,view['row']['face_width_px']/710.)[area]
    confidence*=smooth((sample(blur(trust,3.85),xy)-.32)/.61)
    obs=sample(blur(a['normal'],2.14),xy)
    synthetic=sample(blur(b['normal'],2.14),xy)
    calib,param=calibrate_axes(base,synthetic,confidence)
    photo=unit(obs*param['signs'])
    confidence/=1.+(angles(calib,base)/31.)**4+(angles(calib,photo)/24.)**4
    active=confidence>.15
    if not active.any() or min(param['correlations'][:2])<.43:
        raise ValueError('Normal orientation test failed')
    opt=read(ROOT/'configs/split-study.json')['shape']
    discrepancy=(photo-calib)*opt['differential']+(photo-base)*opt['direct']
    aim=unit(base+discrepancy*confidence[:,None])@camera.r
    revised=integrate(v,q,camera,aim,confidence,opt['limit_mm']).astype(old.dtype)
    step=1.
    while check_normals(old,v+step*(revised-v),q):
        step*=.72
        if step<.02:
            raise ValueError('Reversed faces')
    moved=(v+step*(revised-v)).astype('f')
    def angle(vertices):
        angle=angles(recompute(vertices,q),photo@camera.r)
        return np.average(angle[active],weights=confidence[active])
    geometry=register(parent,folder,cfg,moved)
    validate_roots(folder,cfg,old,moved)
    np.savez(folder/'support.npz',weights=confidence,change_mm=moved-v)
    return dict(before_deg=angle(v),after_deg=angle(moved),axes=param,topology=geometry,
                support=int(active.sum()),shift_mm=np.max(np.linalg.norm(moved-v,axis=1)),configuration=opt)


def normal_check(parent,folder,before,after):
    data=read(folder/'changes.json')['updates']
    a,b=data['before_deg'],data['after_deg']
    return b<a,dict(previous=a,measured=b)


def appearance(parent,folder,cfg,view):
    """Test paired, non-commercial portrait intrinsic predictions on an editable UV surface with occluded areas protected."""
    cv.setNumThreads(6)
    reference,origin,a,b=load_pair()
    scale=view['row']['face_width_px']/710.
    x0,y0=origin
    n=a['albedo'].shape[0]
    area=np.s_[y0:y0+n,x0:x0+n]
    support=trusted_skin(view,scale)[area]
    obs=a['albedo']
    prior=b['albedo']
    present=np.minimum(obs.min(2),prior.min(2))
    support*=1.-inflate((present<.005).astype('f'),3.*scale)
    gate=smooth((support-.08)/.75)
    offset,gain=paired(obs,prior,gate,scale)
    opt=read(ROOT/'configs/split-study.json')['material']
    # Estimate only the broad specular change under matching region masks.
    glint=lambda d:np.log(d['specular'].mean(2)+.014)
    diff=glint(a)-glint(b)
    diff-=np.median(diff[gate>.71])
    gloss=blur(continuation(np.clip(diff,-1.,1.),gate,scale),8.*scale)
    weight=blur(gate,9.*scale)
    field=np.dstack([offset,weight,gloss])
    valid=np.load(RAW/'valid.npy')
    with np.load(project(folder)) as registration:
        ids=registration['index']
        overlap,index=shared_indices(valid,ids)
        pix=registration['screen'][overlap]-origin
        trust=registration['trust'][overlap]
    transfer=sample(field,pix)
    trust*=.44+.56*transfer[:,3]
    base=linear(load_rgb(parent/'albedo.png')[valid])
    signal=bound_delta(transfer[:,:3],np.full(len(index),opt['limit']),np.full(len(index),opt['chroma']))
    base[index]*=np.exp(signal*(trust*opt['gain'])[:,None])
    seam=write_color(folder,valid,base)
    _,_,q,uv=load_level(0,1)
    for key,strength,lo,hi in [('roughness',-opt['rough'],.316,.701),('specular',opt['spec'],.098,.49)]:
        path=folder/(key+'.png')
        f=gray(path)
        delta=trust*transfer[:,4]*strength
        dest=f.ravel()
        dest[ids[overlap]]=np.clip(dest[ids[overlap]]+delta,lo,hi)
        png(path,match_seams(q,uv,pad(f,valid,24),10.*SIZE/4096.))
    png(folder/'pigment_change.png',.5+.58*offset)
    png(folder/'specular_change.png',.5+gloss*.44)
    cfg.update(quality=opt['samples'])
    cfg['material'].update(opt['tissue'])
    return dict(paired_scale=gain,material=opt,reference=reference.name,atlas=measure(folder,view),seams=seam,
                license=read(ROOT/'configs/split-study.json')['pretrained_license'])


def main():
    from .pigment import search
    settings=read(ROOT/'configs/split-study.json')
    anchor=WORK/read(TARGET/'roi.json')['extra'][-1]
    estimate=trial(anchor,'study_01',normal_fit,normal_check,views=['front','left45','bare_face'])
    trial(estimate,'study_02',appearance,material_check,views=['front','bare_face','eye','right45'])
    parent=search(WORK/'study_02',trial,tag='separate',options=settings['calibration'])
    write(WORK/'research.json',dict(license=settings['pretrained_license'],best=parent.name,
          anchor=anchor.name,method='Experimental paired intrinsic estimation. Not selected by the default production entry.'))


if __name__=='__main__':
    main()
