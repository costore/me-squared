"""Ear reflectance on the registered surface. Measured hue, inferred scattering."""
import cv2 as cv
import numpy as np
from .common import CP,ROOT,read
from .raster import rasterize,sample,interpolate
from .regions import smooth,linear,srgb
from .face_model import triangulate,loop_triangles
from .feedback import load_rgb
from .generate_textures import noise3,png,load_level

OPT=read(ROOT/'configs/ear-tone.json')


def weight(sites):
    x,y,z=sites.T
    return (smooth((abs(x)-64.)/12.)*smooth((y+20.)/13.)*smooth((45.-y)/8.)*
            smooth((31.-z)/15.)*smooth((z+32.)/11.))


def basis(sites):
    x,y,z=sites.T
    cy,cz=np.meshgrid(OPT['knots_y'],OPT['knots_z'])
    field=np.exp(-((y[:,None]-cy.ravel())/OPT['scale_y_mm'])**2-
                 ((z[:,None]-cz.ravel())/OPT['scale_z_mm'])**2)
    return field/np.maximum(1.e-22,field.sum(1,keepdims=True))


def calibrate(render,photo,design,confidence):
    """Estimate bounded changes of log albedo with a weak, smooth atlas prior."""
    # Rendered pixels include the effects of the world, SSS and camera curve.
    # Deliberately attenuate updates to avoid fitting cast shadows to albedo.
    diff=np.log((photo+.022)/(render+.022))
    data=np.clip(diff,-.69,.69)
    mean=np.median(data[confidence>.18],axis=0)
    w=confidence
    for _ in range(5):
        M=design.T*w
        ridge=np.eye(design.shape[1])*max(1.,.0064*np.sum(confidence))
        coef=np.linalg.solve(M@design+ridge,M@data+ridge@np.tile(.62*mean,(len(M),1)))
        res=(design@coef-data)
        w=confidence/np.sqrt(1.+np.sum(res**2,axis=1)/OPT['sample_cap']**2)
    gain=np.clip(coef/.46,-.63,.47)
    luma=gain@np.array([.242,.659,.099])
    cap=OPT['log_colour_limit']
    colour=np.clip(gain-luma[:,None],-cap,cap)
    result=OPT['gain']*(colour+np.clip(luma,-.465,.37)[:,None])
    return result,dict(confident_pixels=np.count_nonzero(confidence>.18),median_log_ratio=mean,
                   mean_log_gain=np.average(design@result,axis=0,weights=w))


def vascular(sites):
    """Faint branched vessels on the helix, continuous in 3D, independent of UV seams."""
    p=np.asarray(sites,'d')
    x,y,z=p.T
    x=np.abs(x)
    seed=OPT['vessel_seed']
    phase=1.35*noise3(p,5.68,seed)+.62*noise3(p,1.77,seed+1)
    lat=z+.18*(y-11.)+.4*(x-78.)
    main=-8.37+.0077*(y-17.)**2+.65*np.sin(.29*y)
    w=np.exp(-((lat-main+phase)/.46)**2)*smooth((y+7.)/15.)*smooth((42.-y)/12.)
    for pos,grade,width in [(2.,.73,.33),(13.,1.19,.29),(22.3,-1.16,.22),(24.,.81,.32)]:
        along=lat-main
        branch=np.exp(-((y-pos-grade*along+phase*1.2)/width)**2)
        w+=.77*branch*smooth((1.+along)/1.8)*smooth((10.6-along)/8.)
    return np.minimum(1.,w)*(.59+.22*noise3(p,3.11,seed+2))


def apply_maps(sites,maps,delta):
    mask=weight(sites)
    vessels=vascular(sites)
    patches=noise3(sites,3.7,OPT['vessel_seed']+4)
    flush=.79*patches+vessels*2.1
    x,y,z=sites.T
    upper=np.exp(-((y-28.)/13.5)**2)
    concha=np.exp(-((y-13.2)/9.7)**2-((z-4.5)/7.8)**2)
    colour=maps['albedo']
    revised=srgb(linear(colour)*np.exp(delta+flush[:,None]*np.array(OPT['tint'])))
    adjusted=dict(albedo=colour+mask[:,None]*(revised-colour),
           subsurface=maps['subsurface']+mask*(.034+.068*upper+.031*flush),
           roughness=maps['roughness']+mask*(-.013-.043*concha+.022*patches),
           specular=maps['specular']+mask*(.018+.024*concha-.007*patches))
    return {k:np.clip(val,0.,1.) for k,val in adjusted.items()}


class NotVisible(ValueError):
    pass


def visible(view,parent):
    from .reconstruct_face import restore
    from .regions import masks,inflate
    cam=restore(CP/'03_relief')[0].cameras[0]
    v,_,q,_=load_level(0,1)
    v+=np.load(parent/'delta.npy')
    tri=triangulate(q)
    _,index,w=rasterize(cam.project(v),tri,cam.depth(v),cam.w,cam.h,True)
    xyz=interpolate(v,tri,index,w)
    skin=weight(xyz.reshape(-1,3)).reshape(index.shape).astype('f')
    scale=view['row']['face_width_px']/710.
    shape=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*round(scale*2.82)+1,)*2)
    use=cv.erode(skin,shape)*(1.-inflate(masks(view)['frame'],scale*2.1))
    ys,xs=np.nonzero(use>.36)
    raw=view['rgb'][ys,xs].astype('f')/255.
    render=load_rgb(parent/'matched.png',index.shape[::-1])[ys,xs]
    confidence=use[ys,xs]
    for img in (raw,render):
        confidence*=smooth((img[:,0]-img[:,2]-.108)/.147)
        confidence*=smooth((img[:,1]-.065)/.119)*smooth((1.-img[:,0])/.12)
    hold=(xs//OPT['held_block']+ys//OPT['held_block']*3)%5==1
    return ys,xs,xyz[ys,xs],confidence,hold,raw,render


def solve(view,parent,folder,high):
    from .surface_atlas import process
    cv.setNumThreads(5)
    y,x,positions,confidence,hold,photo,render=visible(view,parent)
    details=[]
    solutions={}
    for side in [-1,1]:
        valid=confidence*(positions[:,0]*side>0)
        train=valid*(~hold)
        if (train>.2).sum()<84 or valid[hold].sum()<11:
            raise NotVisible('The visible rim has too few independent samples')
        coef,status=calibrate(render,photo,basis(positions),train)
        solutions[side]=coef
        details.append(dict(**status,side=side,coefficients=coef))
    def change(pos,maps):
        coeff=np.zeros((len(pos),3))
        for side in [-1,1]:
            sel=pos[:,0]*side>0.
            coeff[sel]=basis(pos[sel])@solutions[side]
        return apply_maps(pos,maps,coeff)
    audit=process(parent,folder,high,weight,change)
    np.savez(folder/'patches.npz',x=x,y=y,side=np.sign(positions[:,0]),hold=hold,confidence=confidence)
    preview=np.zeros((*view['rgb'].shape[:2],3),'f')
    preview[y,x]=confidence[:,None]*np.c_[hold,~hold,np.ones(len(hold))]
    png(folder/'sampling.png',preview)
    return dict(estimate=details,maps=audit)


def proposal(parent,folder,cfg,view):
    """Adjust colour of the two visible helices from separate measured skin regions. Extend the smooth colour field over the registered sculpt. Vessels and changes of scattering and oil response are procedural."""
    result=solve(view,parent,folder,CP/cfg['material']['bake_dir'])
    cfg['quality']=OPT['samples']
    return dict(**result,options=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    shape=view['rgb'].shape[1::-1]
    with np.load(folder/'patches.npz') as sites:
        x,y,side,hold,conf=[sites[k] for k in ['x','y','side','hold','confidence']]
    def lab(im):
        return cv.cvtColor(im[y,x,None,:].astype('f'),cv.COLOR_RGB2Lab)[:,0]
    expected=lab(view['rgb'].astype('f')/255.)
    def errors(path):
        image=load_rgb(path/'matched.png',shape)
        d=np.linalg.norm(lab(image)-expected,axis=1)
        return np.array([[np.average(d,weights=conf*mask*(side==i)) for i in [-1,1]]
                        for mask in [hold,~hold]])
    a,b=errors(parent),errors(folder)
    match=consistency(parent,folder,before,after,['skin'])
    guard=OPT['guard']
    ok=(b[0].mean()<a[0].mean()*guard['gain'] and b.mean()<a.mean() and
        np.max(b[0]/np.maximum(.01,a[0]))<guard['side'] and
        match['aligned'][1]>match['aligned'][0]-guard['aligned'] and
        match['dino'][1]<match['dino'][0]*guard['dino'])
    return bool(ok),dict(held_ear_deltaE76=[a[0],b[0]],training_deltaE76=[a[1],b[1]],**match)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'helix','ear_tone','p110_capillaries','front left45 left90 right45 right90',
           errors=(NotVisible,))
