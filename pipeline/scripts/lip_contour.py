"""Fine contour corrections from robust cross-sections at opposing lip surfaces."""
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .common import ROOT,CP,read,write,digest
from .feedback import load_rgb,WORK
from .regions import smooth,blur
from .raster import sample


def minimum(image,x,y,px):
    """Fit the local parabolic trough after filtering the native luminance."""
    img=blur(image,1.21*px)
    positions=np.arange(-10.,10.01,.25)*px
    uv=np.stack([np.broadcast_to(x[:,None],(len(x),len(positions))),y[:,None]+positions],axis=-1)
    profiles=sample(img,uv,cv.INTER_CUBIC)
    score=profiles+.000055*(positions/px)**2
    idx=score[:,10:-10].argmin(axis=1)+10
    i=np.arange(len(idx))
    left,low,right=[profiles[i,idx+j] for j in [-4,0,4]]
    fraction=np.clip(.5*(left-right)/np.maximum(left+right-2.*low,.00001),-.96,.96)
    offset=positions[idx]+px*fraction
    levels=np.minimum(profiles[:,:7].mean(axis=1),profiles[:,-7:].mean(axis=1))-low
    confidence=smooth((levels-.002)/.055)*smooth((8.32-abs(offset/px))/2.54)
    return offset,confidence


def interpolate(target,confidence,px,robust,stiff):
    """IRLS smoothing of a non-periodic contour without tying left and right halves."""
    n=len(target)
    second=sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csc')
    penalty=stiff*(6.7*px)**4*(second.T@second)
    fit=np.zeros(n)
    for _ in range(7):
        w=confidence/np.hypot(1.,(fit-target)/(px*robust))
        fit=spsolve(penalty+sparse.diags(w+.0005,format='csc'),w*target)
    return fit


def blend(measured,neural,w,compatible):
    if not compatible:
        return measured
    trust=w*(1.-smooth((abs(neural-measured)-.26)/1.18))
    return measured+.245*trust*(neural-measured)


def adjust(v,cam,data,px,opt):
    xy=cam.project(v)
    x,y=xy.T
    sigma,taper,limit=opt
    axis=data['axis']
    inside=smooth(np.minimum(x-axis[0],axis[-1]-x)/(taper*px))
    distance=(y-np.interp(x,axis,data['seam']))/(px*sigma)
    # Opposed surfaces get the same warp at the same projected coordinate,
    # also inside the contact fold. Do not move the teeth, neck or rear skull.
    falloff=np.exp(-.5*distance**2)*inside*smooth((v[:,2]-70.)/15.)
    vertical=falloff*np.interp(x,axis,data['offset'])
    moved=xy.copy()
    moved[:,1]+=vertical
    delta=cam.unproject(moved,cam.depth(v))-v
    strength=min(1.,limit/max(.0001,np.linalg.norm(delta,axis=1).max()))
    result=v+strength*delta
    return result.astype(v.dtype),dict(limiter=strength,peak_mm=np.linalg.norm(strength*delta,axis=1).max(),
                peak_px=abs(vertical).max()*strength,vertices_above_01px=int(np.sum(abs(vertical)*strength>.1)))


def contour(view):
    line=view['ann'].get('lip_seam',view['pts'][[61,78,191,80,81,82,13,312,311,310,415,308,291],:2])
    x,y=np.asarray(line).T
    cols=np.arange(np.ceil(x.min()),np.floor(x.max())+1.,dtype='f')
    u,keep=np.unique(x,return_index=True)
    return cols,PchipInterpolator(u,y[keep])(cols)


def measurements(view,images,opts):
    x,seam=contour(view)
    px=view['row']['face_width_px']/710.
    if len(x)<opts['min_width_px']:
        raise ValueError('Too little native information to correct lip contact position')
    data=[]
    for img in images:
        gray=img@np.array([.24,.66,.10],'f')
        pos,weight=minimum(gray,x,seam,px)
        data.append((pos,weight))
    return x,seam,data


def displace(parent,view,opt,motion=None):
    from .generate_textures import load_level
    from .reconstruct_face import restore
    from .correct_surface import lip_section,section_stats
    from .bake import recompute
    camera=restore(CP/'03_relief')[0].cameras[0]
    base,_,q,_=load_level(0,1)
    start=base+np.load(parent/'delta.npy')
    px=view['row']['face_width_px']/710.
    photo=view['rgb'].astype('f')/255.
    current=load_rgb(parent/'matched.png',photo.shape[1::-1])
    x,seam,measure=measurements(view,[photo,current],opt)
    (a,conf_a),(b,conf_b)=measure
    confidence=np.sqrt(conf_a*conf_b)
    diff=a-b
    known=confidence>.37
    held=(np.arange(len(x))//opt['heldout_block'])%opt['period']==2
    fit=interpolate(diff,confidence*(~held),px,opt['robust'],opt['stiffness'])
    region=dict(axis=x,seam=seam+b,offset=fit)
    neural=False
    if motion and read(motion/'validation.json')['compatible']:
        with np.load(motion/'lips.npz') as record:
            xy=np.c_[x,region['seam']]-record['origin']
            flow=sample(record['flow'],xy)[:,1]
            trust=sample(record['confidence'],xy)
        update=blend(fit,flow,trust,True)
        fit=interpolate(update,confidence*(~held),px,opt['robust'],opt['stiffness'])
        neural=True
    limit=px*opt['limit_px']
    region['offset']=np.clip(fit*opt['gain'],-limit,limit)
    region['seam']=seam+interpolate(b,.3+.7*conf_b,px,opt['robust'],opt['stiffness'])
    new,action=adjust(start,camera,region,px,[opt['sigma_px'],opt['taper_px'],opt['peak_mm']])
    check=section_stats(lip_section(new,recompute(new,q),q))
    if check['minimum']<opt['contact_min_mm'] or check['maximum']>opt['contact_max_mm']:
        raise ValueError('The proposed contact profile is outside the measured bounds')
    report=dict(method='Robust luminance troughs, curvature penalty, shared camera-coordinate warp on opposed lips',
             confidence_fraction=known.mean(),contact=check,change=action,neural_used=neural,
             held_samples=int((known&held).sum()),stats=np.percentile(region['offset'],[1,10,50,90,99]),
             held_mae_px=np.mean(abs(diff[known&held])),
             predicted_held_mae_px=np.mean(abs(diff-region['offset'])[known&held]))
    data=dict(**region,observed=seam+a,rendered=seam+b,held=held,trust=confidence)
    return base,new,report,data


def proposal(parent,folder,cfg,view):
    """Fit the lip parting curve on the actual occluding surfaces. Keep common depth, preserve closed contact and measure the held-out sections again after rebaking."""
    from .motion_check import DEST
    from .nasal import register_surface
    from .anchor import proposal as seat_groom
    opt=read(ROOT/'configs/lip-contour.json')
    record=read(DEST/'validation.json')
    if record['parent']!=parent.name:
        raise ValueError('Contour registration and estimated fields came from different versions')
    selected=record['selected']
    base,new,field,data=displace(parent,view,opt,DEST/'active'/selected if selected else None)
    np.savez(folder/'parting.npz',**data)
    stats=register_surface(parent,folder,cfg,base,new,view)
    groom=seat_groom(folder,folder,cfg,view)
    if any(values['after']['unattached'] or values['after']['submerged_tips'] for values in groom['diagnostics'].values()):
        raise ValueError('Fibre contact invalid')
    cfg['quality']=opt['samples']
    return dict(surface=stats,groom=groom,control=field,settings=opt)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    changes=read(folder/'changes.json')['updates']
    photo=view['rgb'].astype('f')/255.
    images=[photo]+[load_rgb(place/'matched.png',photo.shape[1::-1]) for place in [parent,folder]]
    x,seam,lines=measurements(view,images,changes['settings'])
    with np.load(folder/'parting.npz') as info:
        visible=info['trust']>.37
        held=info['held']&visible
    a,b,c=[line[0] for line in lines]
    measure=lambda m:np.array([np.mean(abs(a-d)[m]) for d in (b,c)])
    general=measure(visible)
    subset=measure(held)
    results=consistency(parent,folder,before,after,['lips'])
    write(folder/'contour.json',dict(x=x,observed_y=seam+a,previous_y=seam+b,current_y=seam+c,held_out=held))
    return (general[1]<.907*general[0] and subset[1]<subset[0]
                and results['delta_e'][1,0]<results['delta_e'][0,0]+.52),dict(
             all_lip_mae_px=general,held_out_mae_px=subset,**results)


def main():
    from .polish import trial
    source=WORK/read(WORK/'recovered_room.json')['best']
    parent=trial(source,'p74_parting',proposal,criterion,views='face front left45 right45'.split())
    write(WORK/'contour_fit.json',dict(initial=source.name,best=parent.name))


if __name__=='__main__':
    main()
