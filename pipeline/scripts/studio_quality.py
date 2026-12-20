"""Quantify incident glasses glare on fixed cameras and repeat identity alignment for studio ranking."""
import numpy as np
import cv2 as cv
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/studio-quality.json')


def apertures(camera,rims,opt=OPT):
    """Project the inside of both fitted spectacle rims. The portrait gate is vertical."""
    w,h=camera['resolution']
    if camera['eye']!='Portrait • front' or np.ndim(rims)!=3 or len(rims)!=2:
        raise ValueError('A fixed frontal spectacle pose is required')
    world=rims[...,[0,2,1]]*np.asarray([.001,-.001,.001])
    cam=(world-camera['position_m'])@np.asarray(camera['camera_matrix'])[:3,:3]
    if np.min(-cam[...,2])<=.005 or not np.isfinite(cam).all():
        raise ValueError('Invalid spectacle depth')
    xy=cam[:,:,:2]*[1.,-1.]*(h*camera['lens_mm']/36.)/-cam[...,2:]+[w*.5-.5,h*.5-.5]
    inside=[]
    for q in xy:
        mask=cv.fillPoly(np.zeros((h,w),'u1'),[q.round().astype('i')],1)
        edge=max(1,round(np.max(np.ptp(q,0))*opt['edge']))
        inside.append(cv.erode(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*edge+1,)*2))>0)
    return np.asarray(inside)


def aligned(a,b):
    if a['eye']!='Portrait • front' or any(a[k]!=b[k] for k in
             ['version','resolution','eye','camera_matrix','lens_mm','position_m']):
        raise ValueError('The glare control and lens view must use one portrait, pose, sensor and lens')


def proof(lens,bare,masks,opt=OPT):
    if not (lens.shape==bare.shape==(*masks.shape[1:],3)) or masks.shape[0]!=2:
        raise ValueError('Different image coordinates')
    coeff=np.array([.27,.64,.09],'f')
    front=lens@coeff
    control=bare@coeff
    results=[]
    for mask in masks:
        if mask.sum()<200:
            raise ValueError('Not enough visible pixels within this frame')
        x,y,w,h=cv.boundingRect(mask.astype('u1'))
        margin=max(2,round(w*opt['search']))
        width=2*margin+1
        near=cv.dilate(control,np.ones((width,width),'u1'))
        diff=front-near
        detected=(diff>opt['excess'])&mask
        n,labels,stats,_=cv.connectedComponentsWithStats(detected.astype('u1'),connectivity=8)
        cluster=(stats[1:,cv.CC_STAT_AREA].max()/mask.sum() if n>1 else 0.)
        area=detected.sum()/mask.sum()
        excess=np.mean(np.maximum(diff[mask]-opt['excess'],0.))
        loss=.69*max(0.,cluster-opt['cluster'])+.47*max(0.,area-opt['area'])+.91*excess
        results.append(dict(cost=loss,area=area,cluster=cluster,excess=excess,n=int(mask.sum())))
    return dict(cost=max(r['cost'] for r in results),sides=results)


def identity(data,single,opt=OPT):
    if (single is None or not -1.<=single<=1. or
            not -1.<=data['q10']<=data['median']<=data['q90']<=1.):
        raise ValueError('Invalid portrait identity scores')
    a,b=opt['median'],opt['tail']
    return single*(1.-a-b)+data['median']*a+data['q10']*b


def visibility(m,opt=OPT):
    low,high=opt['peak']
    return (.102*(max(0.,low-m['peak'])+max(0.,m['peak']-high))+
           .086*max(0.,m['near_black']-opt['black'])+.56*max(0.,m['cluster']-opt['size']))


def extra_light(primary,stable,clear,glare,edges,opt=OPT):
    if (glare is None)!=(edges is None):
        raise ValueError('Missing paired lens measurement')
    return (primary-stable)*opt['score']+clear+((glare['cost']+edges['cost']) if glare else 0.)


def lens_measures(place,opt=OPT):
    from .feedback import WORK,load_rgb
    from .lens_edge import assess as straight_edges
    if (place/'bare_front.png').exists():
        front=read(place/'front.json')
        aligned(front,read(place/'bare_front.json'))
        geometry=WORK/front['version']/'optics.npz'
        if geometry.exists():
            with np.load(geometry) as data:
                masks=apertures(front,data['rims'],opt)
            a=load_rgb(place/'front.png')
            b=load_rgb(place/'bare_front.png')
            return proof(a,b,masks,opt),straight_edges(a,b,masks)
    return None,None


def assess(place,stats,opt=OPT):
    from . import stability
    config=dict(stability.OPT,probes=stability.OPT['probes'][:opt['probes']],minimum=opt['minimum'])
    audit=stability.compare(dict(portrait=place/'matched.png'),place/'retest',config)
    paired=audit['runs']['portrait']
    primary=stats['identity_cosine']
    stable=identity(paired['identity'],primary,opt)
    glare,edges=lens_measures(place,opt)
    clear=visibility(stats['macro_catchlight'],opt)
    delta=extra_light(primary,stable,clear,glare,edges,opt)
    audit=dict(alignment=paired['identity'],landmarks=paired['landmarks']['mean_px'],stable=stable,
              delta=delta,glare=glare,edges=edges,visibility=clear,
              sha=digest(place/'retest/stability.json'),options=opt)
    write(place/'studio-quality.json',audit)
    return audit


def verified(row,sha,base,total,opt=OPT):
    return (row['sha']==sha and row['options']==opt
            and np.isfinite(row['delta']) and abs(base+row['delta']-total)<1.e-9)
