"""Optical ID measurements of the eyelids and irises through both refracting elements."""
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from .common import CP,ROOT,read,write
from .feedback import load_rgb
from .regions import masks,smooth
from .runtime import blender


def circle_from_edges(disc,aperture,hint):
    valid=(aperture[:,:-1]&aperture[:,1:])
    y,x=np.where(valid & (disc[:,:-1]!=disc[:,1:]))
    v=np.c_[x+.5,y]
    y,x=np.where(aperture[:-1]&aperture[1:] & (disc[:-1]!=disc[1:]))
    points=np.concatenate([v,np.c_[x,y+.5]])
    if len(points)<12:
        raise ValueError('Insufficient iris edges in the refracted aperture')
    def residual(p):
        return np.linalg.norm(points-p[:2],axis=1)-p[2]
    p=least_squares(residual,hint,loss='soft_l1',f_scale=1.).x
    return p[:2],p[2],dict(edges=len(points),rmse=np.sqrt(np.mean(residual(p)**2)))


def screen_adjustment(points,visible,xs,measured,desired,gain,max_px):
    x,y=points.T
    upper,lower=[np.interp(x,xs,line) for line in measured]
    top,bottom=[np.interp(x,xs,line) for line in desired-measured]
    h=max(2.,np.max(measured[1]-measured[0]))
    alpha=smooth((y-upper)/np.maximum(lower-upper,.24*h))
    lift=top*(1.-alpha)+bottom*alpha
    weight=smooth((x-xs.min()+.86*h)/h)*smooth((xs.max()+.86*h-x)/h)
    distance=np.maximum(0.,np.maximum(y-lower,upper-y))
    return np.clip(lift*gain,-max_px,max_px)*weight*visible*np.exp(-(distance/(1.01*h))**2)


def axis_shift(translation,ppm,radius,limit):
    angles=np.asarray(translation)*[1.,-1.]/(radius*ppm)
    return angles*min(1.,np.deg2rad(limit)/max(np.linalg.norm(angles),1.e-8))


def bands(mask):
    x=np.flatnonzero(mask.any(axis=0))
    if not len(x):
        raise ValueError('Missing eyelid in the optical ID frame')
    b=mask[:,x]
    return x,np.stack((b.argmax(0)-.5,(len(mask)-.5)-b[::-1].argmax(0)))


def extract(folder,view):
    path=folder/'refracted.png'
    if not path.is_file():
        blender('eye-id','probe_ocular',path,file=folder/'portrait.blend',log=folder/'eye-id.log')
    h,w=view['rgb'].shape[:2]
    frame=load_rgb(path,(w,h))
    r,g,b=np.moveaxis(frame,-1,0)
    # Select the connected optical component with a centre nearest the iris.
    valid=(r+g+b)>.51
    cnt,cc,stats,centers=cv.connectedComponentsWithStats(valid.astype('uint8'))
    eye=masks(view)['eyes']>.52
    output=[]
    for spec in read(CP/'06_features/fit.json')['eyes']:
        x,y,radius=spec['observed']
        index=int(cc[round(y),round(x)])
        if not index:
            dist=np.linalg.norm(centers[1:]-[x,y],axis=1)
            index=1+np.argmin(dist+np.where(stats[1:,4]>radius*radius*.33,0.,1e6))
        shape=cc==index
        desired=eye.copy()
        desired[:,:(max(0,int(x-3.62*radius)))]=False
        desired[:,int(x+3.62*radius):]=False
        X,measured=bands(shape)
        X0,truth=bands(desired)
        overlap=(shape&desired).sum()/max(1,(shape|desired).sum())
        shape=cv.erode(shape.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
        iris=shape&((g+b)>r)&(r<.5)
        center,size,arc=circle_from_edges(iris,shape,[x,y,radius])
        pupil,pr,pstats=circle_from_edges(b>np.maximum(r,g),shape,[x,y,radius*.41])
        left,right=X0[0]-X[0],X0[-1]-X[-1]
        registered=np.interp(X,[X[0],X[-1]],[X0[0],X0[-1]])
        target=np.stack([np.interp(registered,X0,edge) for edge in truth])
        diff=target-measured
        result=dict(side=spec['side'],reference=spec['observed'],observed=center,radius=size,pupil=pupil,
                    pupil_radius=pr,arc=arc,pupil_arc=pstats,width_error_px=[left,right],
                    intersection_over_union=overlap,
                    lid_error_px=np.mean(abs(diff),axis=1),lid_bias_px=np.mean(diff,axis=1),
                    shift_px=np.array([x,y])-center)
        output.append((result,X,measured,target))
    write(folder/'ocular_measurement.json',[v[0] for v in output])
    return output


def fit_lids(v,measures,camera,specs,opts):
    from .bake import check_normals
    points=camera.project(v)
    depth=camera.depth(v)
    shifts=np.zeros_like(points)
    offsets={}
    for (result,X,current,desired),spec in zip(measures,specs):
        center=np.array(spec['center'])
        p=points
        r=spec['radius']
        distance=np.linalg.norm(v-center,axis=1)
        side=np.sign(center[0])
        # Move the full tissue fold around the sclera and leave the rear of
        # the socket and all non-visible internal surfaces in place.
        visible=smooth((v[:,2]-center[2]+.65)/7.)*smooth((r+8.3-distance)/6.)
        visible*=smooth((side*v[:,0]-8.)/4.)
        top=gaussian_filter1d(current,opts['smooth_width'],axis=1)
        target=gaussian_filter1d(desired,opts['smooth_width'],axis=1)
        unit=result['reference'][2]/29.
        dy=screen_adjustment(p,visible,X,top,target,opts['height_gain'],opts['max_px']*unit)
        delta=np.clip(result['width_error_px'],-7*unit,7*unit)
        x,y=p.T
        dr=smooth((x-X.min())/np.ptp(X))
        field=np.interp(x,X,np.mean(top,axis=0))
        along=smooth((x-X.min()+31.*unit)/(32.*unit))*smooth((X.max()+31.*unit-x)/(32.*unit))
        dx=(delta[0]*(1.-dr)+delta[1]*dr)*visible*along*opts['width_gain']
        dx*=np.exp(-((y-field)/(28.*unit))**2)
        shifts+=np.c_[dx,dy]
        estimate=np.array(result['shift_px'])
        ppm=camera.f/camera.depth(center[None,:]+np.array([[0.,0.,r]]))[0]
        offsets[result['side']]=axis_shift(estimate,ppm,r,opts['max_degrees'])*opts['axis_gain']
    animated=camera.unproject(points+shifts,depth)
    # Preserve local clearance at the globe. Extend this adjustment towards
    # the visible margins only, avoiding changes to the eye bag or nose.
    for spec in specs:
        center=np.asarray(spec['center'])
        radius=spec['radius']
        d0=np.linalg.norm(v-center,axis=1)
        d1=np.linalg.norm(animated-center,axis=1)
        margin=smooth((v[:,2]-center[2])/6.)*smooth((radius+4.25-d0)/3.1)
        offset=(d0-d1)*margin
        animated+=(animated-center)*(offset/np.maximum(1.,d1))[:,None]
    return animated.astype('f'),offsets


def audit_bindings(folder,groom,rest,actual):
    """Check root offsets against one absolute skin transformation, never the accumulated round count."""
    from .correct_surface import attachment_offset
    bindings=dict(np.load(folder/'bindings.npz'))
    report={}
    for key in read(groom/'groom.json'):
        with np.load(groom/(key+'.npz')) as data:
            centers=data['positions'][:,0]
        required=attachment_offset(centers,rest,actual-rest)
        error=np.linalg.norm(bindings[key]-required,axis=1)
        report[key]=dict(max_error_mm=error.max(),peak_offset_mm=np.linalg.norm(required,axis=1).max())
        if not np.isfinite(error).all() or error.max()>.0001:
            raise ValueError('Inconsistent strand registration '+key)
    write(folder/'hair_offsets.json',report)
    return report


def validate_roots(folder,cfg,rest,actual):
    from .correct_surface import attachment_offset
    groom=CP/cfg.get('hair_variant','07_groom')
    # Earlier grooms are in the immutable rest coordinates. Grooms traced
    # on a posed mesh store roots in the coordinates of that variant.
    if groom.parent.name!='p06_strands' and (groom.parent/'delta.npy').is_file():
        rest=rest+np.load(groom.parent/'delta.npy')
        bindings=dict(np.load(folder/'bindings.npz'))
        for key in read(groom/'groom.json'):
            with np.load(groom/(key+'.npz')) as data:
                centers=data['positions'][:,0]
            bindings[key]=attachment_offset(centers,rest,actual-rest).astype('f')
        np.savez(folder/'bindings.npz',**bindings)
    return audit_bindings(folder,groom,rest,actual)


def proposal(parent,folder,cfg,view):
    """Adjust eyelid arcs and gaze from refracted part IDs at the observed image scale. Keep crease and globe depth registered."""
    from .generate_textures import load_level
    from .reconstruct_face import restore
    from .bake import check_normals
    from .advanced import register
    measurements=extract(parent,view)
    camera=restore(CP/'03_relief')[0].cameras[0]
    specs=read(CP/'06_features/fit.json')['eyes']
    old,_,q,_=load_level(0,1)
    v=old+np.load(parent/'delta.npy')
    opts=read(ROOT/'configs/precision.json')['aperture']
    proposed,angles=fit_lids(v,measurements,camera,specs,opts)
    fraction=1.
    while check_normals(old,v+fraction*(proposed-v),q):
        fraction*=.75
        if fraction<.02:
            raise ValueError('Could not register the lid without a fold')
    new=v+fraction*(proposed-v)
    metadata=register(parent,folder,cfg,new)
    validate_roots(folder,cfg,old,new)
    if 'optical_scene' not in cfg:
        from .ocular_fit import return_path
        return_path(parent,folder,cfg,view)
    cfg['optical_scene']['axis_shift_rad']=angles
    return dict(source=[r[0] for r in measurements],angles=angles,options=opts,step=fraction,
                peak_mm=np.linalg.norm(new-v,axis=1).max(),topology=metadata)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    a=read(folder/'changes.json')['updates']['source']
    b=[row[0] for row in extract(folder,view)]
    def summary(records):
        return dict(iou=np.mean([r['intersection_over_union'] for r in records]),
                    arc_px=np.mean([r['lid_error_px'] for r in records]),
                    iris_center_px=np.mean([np.linalg.norm(r['shift_px']) for r in records]))
    old,new=map(summary,[a,b])
    return new['iou']>old['iou'] and new['arc_px']<old['arc_px'],dict(prior=old,measured=new,eyes=b)
