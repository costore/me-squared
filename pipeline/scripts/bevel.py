"""Estimate an inner spectacle bevel and rim gauge from continuous cross sections."""
import numpy as np
from .common import CP,ROOT,read


def assess(profiles,dist,scale):
    d=dist/scale
    left=np.median(profiles[:,(d>-9.3)&(d<-4.84)],1)
    right=np.median(profiles[:,(d<9.3)&(d>5.8)],1)
    low=np.percentile(profiles[:,abs(d)<2.06],10.,axis=1)
    background=left[:,None]+(right-left)[:,None]*np.clip(.5+d/10.,0.,1.)
    c=np.maximum(0.,.5*(left+right)-low)
    n=np.clip((background-profiles)/np.maximum(.042,background-low[:,None]),.0,1.)
    weight=n**1.38*np.exp(-(d[None]/3.92)**6)
    center=(weight@d)/np.maximum(.001,weight.sum(1))
    width=np.sum(n*(np.abs(d)<4.31)[None],1)*np.mean(np.diff(d))
    roll=np.percentile(profiles[:,(d>2.3)&(d<6.31)],84.,1)-right
    return dict(center=center,contrast=c,width=width,roll=roll,core=low)


def ribbon(center,radius,width,slope):
    """Rolled cross section around a curved lens. Closing the ends is implicit in the ring."""
    axis=np.roll(center,-1,axis=0)-np.roll(center,1,axis=0)
    inward=np.column_stack([axis[:,1],-axis[:,0],np.zeros(len(axis))])
    inward*=np.sign(np.sum(inward*(center.mean(0)-center),axis=1,keepdims=True))
    inward/=np.linalg.norm(inward,axis=1,keepdims=True)
    # Profile starts beneath the painted wire. The angled inner finish has
    # two small support fillets for continuous highlights along the section.
    u=np.array([-.41,-.24,-.078,.0,.036,.267,.58,.881,.973,1.,.946,.12,-.245])
    drop=np.array([-.287,-.085,-.018,.0,.008,-.166,-.515,-.859,-.98,-1.14,-1.31,-.56,-.49])
    width=np.broadcast_to(width,(len(center),))[:,None]
    dist=radius[:,None]+width*u[None]
    z=.76+slope*width*(1.+drop[None])
    z[:,:2]-=[.43,.21]
    z[:,-2:]-=[.25,.35]
    points=center[:,None]+inward[:,None]*dist[:,:,None]
    points[:,:,2]+=z
    ids=np.arange(len(u)*len(center)).reshape(len(center),-1)
    q=np.stack([ids,np.roll(ids,-1,0),np.roll(np.roll(ids,-1,0),-1,1),np.roll(ids,-1,1)],2)
    # Winding of the two frame outlines is not required to agree.
    first=points.reshape(-1,3)[q[0,5]]
    if np.cross(first[1]-first[0],first[3]-first[0])[2]<0:
        q=q[:,:,::-1]
    upper=np.broadcast_to(((np.arange(len(u))>=4)&(np.arange(len(u))<=7))[None],ids.shape)
    return points.reshape(-1,3),q.reshape(-1,4),upper.ravel()


def install(folder,opt,gauge):
    import bpy
    from . import scene
    from .build_glasses import GROUP
    metal=scene.simple('Inner bevel • brushed alloy',opt['insert'],opt['polish'],.48,opt['metallization'])
    black=bpy.data.materials['Black plum lacquer'].node_tree.nodes['Principled BSDF']
    black.inputs['Base Color'].default_value=(*opt['paint'],1.)
    black.inputs['Coat Weight'].default_value=.42
    black.inputs['Coat Roughness'].default_value=.077
    with np.load(folder/'optics.npz') as optics:
        for k,side in enumerate(['R','L']):
            width=opt['gauge'][k] if 'gauge' in opt else opt['width_mm']
            v,q,front=ribbon(optics['rims'][k],gauge*optics['radii'][k],width,opt['slope'])
            ob=scene.mesh('Inner bevel.'+side,scene.world(v),q,GROUP,material=metal)
            ob['description']='Estimated inset section from the observed inward reflection strip'
            ob['mean_width_mm']=float(np.mean(width))
            ob['observed_samples']=int(front.sum())


def profile(gray,rim,camera,px):
    from .raster import sample
    xy=camera.project(rim)
    t=np.roll(xy,-1,axis=0)-np.roll(xy,1,axis=0)
    n=t[:,[1,0]]*[1.,-1.]
    n*=np.sign(np.sum(n*(xy.mean(0)-xy),axis=1,keepdims=True))
    n/=np.maximum(.0001,np.linalg.norm(n,axis=1,keepdims=True))
    d=np.linspace(-10.,10.,81)*px
    data=sample(gray,xy[:,None]+n[:,None]*d[None,:,None])
    return data,n,assess(data,d,px)


def observations(view,folder):
    import cv2 as cv
    from .feedback import load_rgb
    from .reconstruct_face import restore
    photo=view['rgb'].astype('f')/255.
    pixels=load_rgb(folder/'matched.png',photo.shape[1::-1])
    source=cv.cvtColor(photo,cv.COLOR_RGB2GRAY)
    current=cv.cvtColor(pixels,cv.COLOR_RGB2GRAY)
    cam=restore(CP/'03_relief')[0].cameras[0]
    px=view['row']['face_width_px']/710.
    return source,current,cam,px


def proposal(parent,folder,cfg,view):
    """Register both painted spectacle wires at subpixel scale and estimate the inward polished edge from the lower arc."""
    from scipy.ndimage import gaussian_filter1d
    opt=read(ROOT/'configs/bevel.json')
    source,image,cam,px=observations(view,parent)
    data=dict(np.load(folder/'optics.npz'))
    adjustment=[]
    widths=[]
    for k,rim in enumerate(data['rims']):
        truth,n,a=profile(source,rim,cam,px)
        measured,_,b=profile(image,rim,cam,px)
        trust=np.clip(np.minimum(a['contrast'],b['contrast'])/.224,.08,1.)**1.41
        shift=np.clip(a['center']-b['center'],-opt['max_shift_px'],opt['max_shift_px'])
        diameter=np.clip(a['width']/np.maximum(1.,b['width']),.82,1.23)
        def regular(value,sigma):
            smooth=lambda v:gaussian_filter1d(v,sigma,mode='wrap')
            return smooth(value*trust)/np.maximum(.03,smooth(trust))
        shift=regular(shift,2.43)*px*.76
        correction=1.+.58*(regular(diameter,3.95)-1.)
        xy=cam.project(rim)
        z=cam.depth(rim)
        delta=cam.unproject(xy+n*shift[:,None],z)-rim
        # Move surface loops with their corresponding wire, reducing the
        # shift over its outer 2 mm and retaining the lens curvature centrally.
        data['rims'][k]+=delta
        data['shells'][k,:,-3:]+=delta[None,None]*np.array([.11,.64,1.])[None,:,None,None]
        data['radii'][k]*=correction
        peak=(truth[:,50:67]-measured[:,50:67]).mean(1)
        lower=(n[:,1]<-.71)&(a['contrast']>.128)
        if lower.any():
            watts=np.median(peak[lower])
            p=.271+(np.clip(watts,.0,.33)*1.29)
            widths.append(p)
        adjustment.append(dict(tracked=int((trust>.48).sum()),shift_px=np.percentile(shift,[5,50,95]),
           wire_radius_correction=np.percentile(correction,[5,50,95]),lower_arc=int(lower.sum()),
           change_mm_max=np.linalg.norm(delta,axis=1).max()))
    np.savez(folder/'optics.npz',**data)
    opt['width_mm']=np.clip(np.mean(widths) if widths else .28,*opt['width_limits_mm'])
    cfg['optical_scene']['bevel']=opt
    cfg['quality']=opt['samples']
    return dict(section=opt,eyes=adjustment)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    src,old,cam,px=observations(view,parent)
    _,new,_,_=observations(view,folder)
    rim=np.load(parent/'optics.npz')['rims']
    def stats(frame):
        hist=[]
        for r in rim:
            p,n,a=profile(src,r,cam,px)
            q,_,b=profile(frame,r,cam,px)
            mask=(n[:,1]<-.65)
            err=np.abs(p-q)
            hist.append([np.mean(err[:,21:60]),np.mean(err[mask,49:66]),
                     np.mean(abs(a['center']-b['center'])),np.mean(abs(a['width']-b['width']))])
        values=np.mean(hist,0)
        return dict(components=values,score=values@np.array([1.,.45,.058,.028]))
    x,y=stats(old),stats(new)
    return y['score']<x['score'],dict(before=x,after=y,legend=['intensity','inner_light','center_px','width_px'])
