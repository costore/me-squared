"""Synthetic follicle pigment, shallow relief and wetness tied to measured 3D lash exits."""
import numpy as np
from .common import ROOT,read,digest,write
from . import lash_surface as s

OPT=read(ROOT/'configs/follicle-atlas.json')


def multiplier(arc,contact,floor,width):
    if (arc.ndim!=2 or contact.shape!=(len(arc),) or not .45<=floor<=1. or not .08<=width<=.65
            or not np.isfinite(arc).all() or not np.isfinite(contact).all() or np.any(np.diff(arc,axis=1)<=0.)
            or np.any(contact<=0.) or np.any(contact+width>arc[:,-1])):
        raise ValueError('Unsupported root radius')
    a=np.clip((arc-contact[:,None])/width,0.,1.)
    return floor+(1.-floor)*(a*a*(3.-2.*a))


def map_uv(coords,bounds):
    size=np.array(bounds[2:])-bounds[:2]
    if min(size)<=0:
        raise ValueError('Invalid bounds')
    unit=(coords-bounds[:2])/size
    if not np.isfinite(unit).all() or unit.min()<0 or unit.max()>1:
        raise ValueError('Outside contact atlas')
    return unit


def field(obs,bounds,size):
    # All distances use the differential of the displaced surface at the measured exit.
    w,h=size
    uv0=np.array(bounds[:2])
    spacing=(np.array(bounds[2:])-uv0)/size
    if min(w,h)<=0 or np.any(spacing<=0.):
        raise ValueError('Invalid atlas')
    atlas=np.zeros((h,w,3),'f')
    atlas[:,:,1]=.5
    dominance=np.zeros((h,w),'f')
    for centre,d,n,J,r,c in zip(*[obs[k] for k in ('uv','tangent','normal','basis','radius','cosine')],strict=True):
        if (not .06<c<=1.00001 or r<=0 or abs(np.dot(d,n)-c)>.0001 or
           min(np.linalg.svd(J,compute_uv=False))<.01):
            raise ValueError('Unreliable follicle coordinate frame')
        a=max(OPT['min_radius_mm'],r*OPT['core_ratio'])
        expand=min(1./c,OPT['max_aspect'])
        projected=d-n*c
        lateral=projected/max(np.linalg.norm(projected),1.e-8)
        T=J@lateral
        S=J@J.T-(1.-1./expand**2)*np.outer(T,T)
        support=3.55*a*OPT['hydration_ratio']
        radius=np.sqrt(np.diag(np.linalg.inv(S)))*support
        lo=np.floor((centre-radius-uv0)/spacing).astype(int)
        hi=np.ceil((centre+radius-uv0)/spacing).astype(int)
        if min(lo)<1 or hi[0]>=w or hi[1]>=h:
            raise ValueError('Insufficient UV margin')
        y,x=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
        u=(x+.5)*spacing[0]+uv0[0]-centre[0]
        v=(y+.5)*spacing[1]+uv0[1]-centre[1]
        q=(S[0,0]*u*u+2.*S[0,1]*u*v+S[1,1]*v*v)/(a*a)
        weight=min(1.,.54+.46*r/.024)
        colour=weight*np.exp(-.5*q/OPT['pigment_ratio']**2)
        wet=weight*np.exp(-.5*q/OPT['hydration_ratio']**2)
        high=.163*np.exp(-.5*((np.sqrt(q)-OPT['rim_ratio'])/.55)**2)
        low=.487*np.exp(-.5*q/.67**2)
        height=.5+weight*(high-low)
        region=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
        area=atlas[region]
        area[:,:,0]=np.maximum(area[:,:,0],colour)
        area[:,:,2]=np.maximum(area[:,:,2],wet)
        peak=dominance[region]
        winning=colour>peak
        area[:,:,1][winning]=height[winning]
        peak[winning]=colour[winning]
    return atlas


def bake():
    import cv2 as cv
    from .journal import signature
    folder,rec=s.evidence()
    source=folder/'contacts.npz'
    plan=dict(settings=OPT,worker=digest(__file__),contacts=rec['capture'],geometry=digest(folder/'evidence.json'))
    target=folder/signature(None,plan,[])[:13]
    meta=target/'atlas.json'
    path=target/'Eyelash emergence.png'
    if not meta.exists():
        target.mkdir(parents=True,exist_ok=True)
        with np.load(source) as obs:
            values=field(dict(obs),OPT['bounds'],OPT['resolution'])
            uv=s.sample(values[:,:,0],map_uv(obs['uv'],OPT['bounds']))
            if uv.min()<=.15:
                raise ValueError('Inadequate exit coverage')
            rgb=np.rint(np.clip(values[::-1,:,::-1],0.,1.)*65535.).astype('u2')
            if not cv.imwrite(str(path),rgb,[cv.IMWRITE_PNG_COMPRESSION,5]):
                raise ValueError('Cannot write packed atlas')
            if not np.array_equal(rgb,cv.imread(str(path),cv.IMREAD_UNCHANGED)):
                raise ValueError('Changed pigments')
            write(meta,dict(plan=plan,image=digest(path),geometry=source.relative_to(ROOT),
                  atlas=path.relative_to(ROOT),n=len(uv),min_response=float(uv.min()),
                  channels=['pigment','shallow bump','wetness'],
                  description='Procedural tissue treatment based on model strand exits. Not an observed photographic map.'))
    doc=read(meta)
    if doc['plan']!=plan or doc['image']!=digest(path):
        raise ValueError('Unverified contact treatment')
    write(s.PAGE/'atlas.json',doc)
    return target,doc
