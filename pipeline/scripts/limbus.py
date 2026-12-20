"""Inspect the optical transition around the measured eye. No photographic rim detail is assumed."""
from . import iris_clarity as ic,iris_flash as m,pupil_registration as pr
from .common import ROOT,CP,OUT,REPORT,read,digest,write
from .journal import signature
import numpy as np
import cv2 as cv

PAGE=m.PAGE/'limbus'
WORK=CP/'rehearsal/limbus'


def geometry():
    from .runtime import blender
    src,frame=m.camera()
    doc=dict(model=frame['request']['source'],camera=frame['camera_matrix'],lens=frame['lens_mm'],
       box=pr.OPT['box'],sensor=pr.OPT['sensor'],ior=pr.OPT['ior'],
       worker=digest(ROOT/'scripts/probe_limbus.py'),optic=digest(ROOT/'scripts/probe_glass.py'),
       refraction=digest(ROOT/'scripts/trace_reflection.py'))
    root=WORK/signature(None,doc,[])[:16]
    request=root/'trace.json'
    if not request.is_file():
        write(request,doc)
    if read(request)!=doc:
        raise ValueError('Unknown surface projection')
    if not (root/'surfaces.json').is_file():
        blender('Trace limbus','probe_limbus',request,file=src,log=root/'read.log')
    rec=read(root/'surfaces.json')
    file=root/'interfaces.npz'
    if rec['source']!=digest(request) or rec['sha']!=digest(file):
        raise ValueError('Sclera survey files changed')
    with np.load(file) as data:
        regions=data['region']
        radius=data['radius']
    check=np.bincount(regions.ravel(),minlength=6)
    if min(check[[1,2,4]])<2200 or check.tolist()!=rec['counts'] or np.min(radius)<0:
        raise ValueError('Missing optical structures')
    write(PAGE/'projection.json',dict(**rec,root=root.relative_to(ROOT)))
    return root,regions,radius


def arcs(classes,extent):
    if (classes.ndim!=2 or classes.dtype!=np.uint8 or not np.isin(classes,[0,1,2,3,4,5]).all()
        or extent<20 or np.count_nonzero(classes==1)<1800):
        raise ValueError('No usable pigment boundary')
    inside=np.isin(classes,[1,2])
    white=np.isin(classes,[3,4])
    edge=(classes==1)&(cv.dilate(white.astype('u1'),np.ones((3,3),'u1'))!=0)
    dist=lambda a:cv.distanceTransform(a.astype('u1'),cv.DIST_L2,5)
    v=dist(~inside)-dist(inside)
    # Avoid extrapolating the visible rim across the lid.
    gradient=np.gradient(cv.GaussianBlur(v,(0,0),5.))
    y,x=np.nonzero(edge)
    normal=np.column_stack([gradient[1][y,x],gradient[0][y,x]]).astype(float)
    normal/=np.maximum(1.e-5,np.linalg.norm(normal,axis=1,keepdims=True))
    site=np.column_stack((x,y)).astype(float)+.5*normal
    def lookup(offset):
        xy=np.rint(site+offset*normal).astype(int)
        valid=(xy[:,0]>=0)&(xy[:,0]<v.shape[1])&(xy[:,1]>=0)&(xy[:,1]<v.shape[0])
        labels=np.zeros(len(xy),'u1')
        labels[valid]=classes[xy[valid,1],xy[valid,0]]
        return labels
    ok=(lookup(-.47*extent)==1)&(lookup(-2.)==1)&np.isin(lookup(4.),[3,4])
    ok&=np.isin(lookup(.4*extent),[3,4])&np.isin(lookup(.87*extent),[3,4])
    x,y=normal.T
    tags={'outer':(x<-.68),'inner':(x>.68),'bottom':(y>.62)&(abs(x)<=.68)}
    out={}
    for k,mask in tags.items():
        keep=mask&ok
        if keep.sum()<36:
            raise ValueError('Insufficient visible rim '+str((k,int(keep.sum()))))
        out[k]=dict(surface=site[keep],normal=normal[keep])
    return out


def line(offset,values):
    if (offset.ndim!=1 or values.ndim!=2 or values.shape[1]!=len(offset) or len(values)<20
        or np.min(offset)>-24. or np.max(offset)<34. or not np.isfinite(values).all()
        or np.min(values)<0 or not np.allclose(np.diff(offset),1.)):
        raise ValueError('Invalid measured transition')
    curves=np.median(values,axis=0)
    pick=lambda l,r:(offset>=l)&(offset<=r)
    win=curves[pick(-13,26)]
    reversal=np.maximum.accumulate(win)-win
    return dict(edge=float(np.abs(np.diff(win)).max()),reversal=float(np.max(reversal)),
       inner=float(np.median(curves[pick(-28,-16)])),outer=float(np.median(curves[pick(26,38)])),
       location=int(offset[pick(-13,26)][np.argmax(np.diff(win))]),
       profile=curves.tolist(),samples=len(values))


def photograph(image,classes,width,bounds):
    """Samples in 4K sensor pixel units irrespective of the resolution of the exposure."""
    if image.ndim!=3 or image.shape[-1]!=3 or not np.isfinite(image).all() or not np.min(image)>=0.:
        raise ValueError('Expected a positive RGB frame')
    scale=width/pr.OPT['sensor'][0]
    y=ic.luminance(image)*255.
    offsets=np.arange(-30,41)
    out={}
    for name,v in arcs(classes,45.).items():
        sensor=(v['surface'][:,None,:]+v['normal'][:,None,:]*offsets[None,:,None]+pr.OPT['box'][:2])
        shift=(round(width*.65)-pr.OPT['sensor'][1]*scale)/2.
        xy=((sensor+.5)*scale-.5-bounds[:2]+[0.,shift]).astype('f')
        if (xy.min()<1. or np.any(xy.max((0,1))>np.array(y.shape[::-1])-2)):
            raise ValueError('Optical arc is clipped')
        response=cv.remap(y,xy,None,cv.INTER_LINEAR)
        out[name]=line(offsets,response)
    return out


def correction():
    cv.setNumThreads(2)
    _,classes,dist=geometry()
    original=pr.evidence()
    band=np.where(classes>2,0,classes).astype('u1')
    source=read(ic.PAGE/'macro.json')
    bounds=source['bounds']
    x,y,r,t=bounds
    info=read(ROOT/source['root']/'plates.json')
    shapes=m.roi(m.camera()[1],bounds)
    width=pr.OPT['sensor'][0]
    borders=pr.mask(band,width,bounds)
    origin=read(m.PAGE/'transport.json')['origin']
    frames=[]
    for version,path in zip(['before','after'],[OUT,OUT/'options/macro']):
        asset=path/'renders/eye.png'
        if digest(asset)!=info['views']['eye'][version]:
            raise ValueError('Modified macro')
        frames.append(m.rgb16(asset)[y:t,x:r].copy())
    a,b=frames
    raw,after=[ic.evaluate(a,k,shapes,borders,origin,width) for k in frames]
    diff=int(np.sum((original==1)&(classes==3)))
    result=dict(source=digest(ic.PAGE/'macro.json'),projection=digest(PAGE/'projection.json'),
        masked_iris=int((original==1).sum()),pigment=int((classes==1).sum()),sclera_visible=diff,
        original=raw,after=after,approved=ic.admit(raw,after),line_samples=list(range(-30,41)),
        arcs=[photograph(x,classes,width,bounds) for x in frames])
    print('Sclera behind cornea',diff,'annular ratio',after['ring'],'retained',result['approved'])
    write(PAGE/'original.json',result)
    return result
