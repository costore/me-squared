"""Estimate optical axes, iris radii and colours, and convert measured frame splines."""
import cv2 as cv
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .common import CP,TEX,CONFIG,write
from .analyze_photos import selected
from .regions import smooth,curve,blur,linear,srgb
from .face_model import load
from .reconstruct_face import restore
from .generate_textures import png

FEATURES=CP/'06_features'


def eye_axis(camera,center,depth,pixel):
    direction=camera.unproject(np.asarray(pixel),1.)-camera.origin
    direction/=np.linalg.norm(direction)
    s=camera.origin-center
    a=s@direction
    discriminant=a*a-s@s+depth*depth
    if discriminant<=0:
        raise ValueError('Pupil is outside fitted globe')
    point=camera.origin+direction*(-a-np.sqrt(discriminant))
    return (point-center)/depth


def tongue_faces(model):
    # Use the tongue UV island; its root is connected to the floor of the mouth.
    uv=model.uv[14034:17006].reshape(-1,2)
    _,ix=np.unique(uv,return_inverse=True,axis=0)
    ix=ix.ravel()
    graph=coo_matrix((np.ones(len(ix)),(ix,np.roll(ix.reshape(-1,4),-1,axis=1).ravel())))
    _,labels=connected_components(graph,directed=False)
    seed=np.where(model.faces[14034:17006].ravel()==17038)[0][0]
    return 14034+np.where(labels[ix][::4]==labels[ix[seed]])[0]


def lens_surface(pixels,camera,depth_offset=0.):
    # Shallow wrap and pantoscopic tilt. Re-intersect the camera rays with
    # the surface so the frame and bridge agree exactly with the annotations.
    direction=camera.unproject(np.asarray(pixels),1.)-camera.origin
    z=120.5+depth_offset
    for _ in range(6):
        p=camera.origin+direction*((z-camera.origin[2])/direction[:,2])[:,None]
        z=120.5+depth_offset-.0025*p[:,0]**2+.062*(p[:,1]-26.)
    return p


def frame_fit(ann,camera):
    if 'frames' not in ann:
        return None
    out=dict(rims=[],shells=[],supports=[],temples=[],hinges=[])
    out['bridge']=lens_surface(curve(ann['bridge'],40,False),camera,1.)
    for j,ring in enumerate(ann['frames']):
        sign=2*j-1
        px=curve(ring,160)
        rim=lens_surface(px,camera)
        center=px.mean(0)
        out['rims'].append(rim)
        # Two surfaces with a varying gap approximate a weak meniscus lens.
        strength=np.linspace(.018,.993,20)
        layers=[]
        for depth,bulge in [(0.,1.55),(-1.23,1.36)]:
            geo=[lens_surface(center[None,:]+s*(px-center[None,:]),
                              camera,depth+(1-s*s)*bulge) for s in strength]
            layers.append(geo)
        out['shells'].append(layers)
        hinge=lens_surface(curve(ann['hinges'][j],20,False),camera,-.36)
        if sign<0:
            hinge=hinge[::-1]
        out['hinges'].append(hinge)
        # Upper metal support, curled nose arm and pad centre.
        p=lens_surface(np.asarray(ann['pads'][j]),camera,-1.2)
        p[:,2]-=np.array([1.,3.,6.,8.0,9.])
        join=rim[np.argmin(np.linalg.norm(rim-p[0],axis=1))]
        out['supports'].append(curve(np.vstack([join,p]),36,False))
        h=hinge[-1]
        arc=np.array([h,[h[0]+sign*.25,h[1]+1.4,h[2]-8.],
                      [sign*67.65,39.5,70.],[sign*73.85,39.6,53.],
                      [sign*77.,39.6,35.],[sign*80.,40.2,15.],
                      [sign*81.6,40.,.5],[sign*80.,36.5,-12.],[sign*78.,22.,-25.],
                      [sign*75.,8.,-35.],[sign*72.,4.,-37.]])
        out['temples'].append(curve(arc,90,False))
    return out


def iris_color(view,obs):
    x,y,r=obs
    rgb=view['rgb']
    yy,xx=np.ogrid[:len(rgb),:rgb.shape[1]]
    d=np.hypot((yy-y),(xx-x))
    reliable=(d<r*.81)&(d>r*.43)&(abs(yy-y)<r*.26)
    if reliable.sum()<8:
        return np.array([.036,.018,.009]),None
    pixels=rgb[reliable]
    dark=pixels[np.mean(pixels,axis=1)<np.percentile(pixels.mean(1),73)]
    median=np.median(dark if len(dark) else pixels,axis=0)
    # Estimate chromaticity, compensating for warm overhead light and
    # unreliable chroma close to the camera's black level.
    c=linear((median+9.)/255.)
    norm=c/max(c[0],1.e-6)
    tone=np.array([1.,.54,.32])*.54+np.clip(norm,.17,1.1)*.46
    return tone*np.clip(c[0]*2.7,.022,.052),median


def iris_map(color,seed,size=1024):
    """Generate radial fibres, collarette, crypts and limbal band, not extra observations."""
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[-1:1:complex(size),-1:1:complex(size)]
    t=np.arctan2(y,x)+np.pi
    r=np.hypot(x,y)
    t=t+.016*np.sin(t*8+2*r)+.012*np.sin(22*t-r*6)
    def streak(count,rows):
        field=rng.normal(size=(rows,count)).astype('f')
        return cv.remap(field,(t*count/(2*np.pi)).astype('f'),(r*rows).astype('f'),
                        cv.INTER_CUBIC,borderMode=cv.BORDER_WRAP)
    soft=streak(74,5)
    detail=streak(384,9)
    fibre=streak(880,14)
    mid=streak(215,5)
    ridge=np.exp(-((r-.53-.022*soft)/.05)**2)
    furrows=np.cos(141*r+.68*soft)*smooth((r-.68)/.17)
    dark=smooth((.996-r)/.18)*.87+.13
    light=(1.+soft*.14+mid*.20+detail*.22+fibre*.17+ridge*.50+furrows*.12)
    light*=dark*(.28+.72*smooth((r-.289)/.15))
    base=np.maximum(.03,light)[:,:,None]*color
    base[:,:,0]*=(1.+.12*ridge)
    base[:,:,2]*=(1.-.17*ridge)
    return srgb(base)


def sclera_map(seed,size=1536):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[-1:1:complex(size),-1:1:complex(size)]
    rad=np.hypot(x,y)
    pink=smooth((rad-.46)/.48)
    red=np.zeros((size,size),np.uint8)
    # Sparse tapering capillaries, with branches towards the limbus.
    for k in range(99):
        angle=rng.uniform(-np.pi,np.pi)
        axis=np.array([np.cos(angle),np.sin(angle)])
        cross=np.array([-axis[1],axis[0]])
        length=rng.uniform(.12,.55)
        end=rng.uniform(.84,1.05)
        t=np.linspace(0,1,66)
        sway=rng.normal(0,.014,66).cumsum()*.38
        pts=((end-t*length)[:,None]*axis+(sway+.012*np.sin(17*t+angle))[:,None]*cross)
        color=int(rng.uniform(45,200))
        pix=((pts+1)*size/2).astype('int32')
        cv.polylines(red,[pix],False,color,1+(k%6==0),cv.LINE_AA)
        if k%2==0:
            start=pts[26]
            c=start[None,:]-.22*t[:,None]*axis+(.16*t*rng.choice([-1.,1.])+sway)[:,None]*cross
            cv.polylines(red,[((c+1)*size/2).astype('int32')],False,color//2,1,cv.LINE_AA)
    veins=(blur(red.astype('f')/255.,1.6)+red.astype('f')/255.)*.5
    veins*=smooth((rad-.35)/.13)
    warmth=np.array([.53,.442,.397])+np.array([-.05,-.165,-.163])*pink[:,:,None]
    warmth*=1-veins[:,:,None]*np.array([.12,.46,.57])
    ring=.19+.81*smooth((rad-.316)/.092)
    return srgb(warmth*ring[:,:,None])


def eye_fit(view,camera,v,k):
    # k=0 is the subject's right eye on the left of the portrait.
    p=view['pts']
    i=468+5*k
    xy=p[i,:2]
    rho=np.mean(np.linalg.norm(p[i+1:i+5,:2]-xy,axis=1))
    obs=np.array(view['ann']['iris'][k] if 'iris' in view['ann'] else [*xy,rho])
    start=23021 if k==0 else 21451
    sclera=v[start:start+770]
    inner=sclera[sclera[:,2]<sclera[:,2].max()-5]
    sol=np.linalg.lstsq(np.c_[2*inner,np.ones(len(inner))],(inner**2).sum(1),rcond=None)[0]
    center=sol[:3]
    radius=np.sqrt(sol[3]+center@center)
    iris=np.clip(obs[2]*(camera.depth(center)-radius)/camera.f,4.85,6.15)
    d=np.sqrt(radius**2-iris**2)-.1
    try:
        axis=eye_axis(camera,center,d,obs[:2])
    except ValueError:
        axis=(camera.origin-center)/np.linalg.norm(camera.origin-center)
    measured,raw=iris_color(view,obs)
    side='R' if k==0 else 'L'
    png(TEX/f'iris_{side}.png',iris_map(measured,CONFIG['seed']+31*k))
    png(TEX/f'sclera_{side}.png',sclera_map(CONFIG['seed']+55*k))
    return dict(side=side,center=center,radius=radius,axis=axis,iris=iris,observed=obs,
                iris_linear=measured,observed_srgb=raw,pupil=iris*.398,
                projection=camera.project(center+axis*d))


def main():
    FEATURES.mkdir(exist_ok=True)
    fit,_,posed=restore(CP/'03_relief')
    cam=fit.cameras[0]
    view=selected()[0]
    eyes=[eye_fit(view,cam,posed[0],k) for k in range(2)]
    frames=frame_fit(view['ann'],cam)
    tongue=tongue_faces(load())
    if frames:
        np.savez(FEATURES/'glasses.npz',**frames)
    write(FEATURES/'fit.json',dict(eyes=eyes,tongue=tongue,glasses=bool(frames),
                                  iris_detail='Procedural. Only colour and geometry are estimated from the image.',
                                  oral_source='USC ICT fitted generic mouth, including dentition and tongue.'))
    print(eyes,flush=True)


if __name__=='__main__':
    main()
