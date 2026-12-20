"""Resolve detached temple tufts and estimate optical depth along each measured hairline."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import temporal_crop as tc

WORK=CP/'feedback'
OPT=read(ROOT/'configs/temple-density.json')


class Inconclusive(ValueError):
    pass


def profile(residual,w,d,px,opt=OPT):
    """Filter in tangential and normal coordinates. The weighted quotient excludes held blocks."""
    import cv2 as cv
    from .regions import smooth
    sx,sy=px*np.float32(opt['smoothing_px'])
    lo=float(np.floor(np.min(d))-1.)
    count=int(np.ceil(np.max(d)-lo))+2
    cells=d-lo
    left=np.floor(cells).astype('i')
    row=np.arange(len(d))[:,None]*count
    base=left+row
    f=np.float32(cells-left)
    def gather(a):
        v=sum(np.bincount((base+k).ravel(),weights=(a*weight).ravel(),
                        minlength=len(d)*count) for k,weight in ((0,1.-f),(1,f)))
        v=cv.GaussianBlur(v.astype('f').reshape(-1,count),(0,0),sx,sigmaY=sy,
              borderType=cv.BORDER_CONSTANT).ravel()
        return v[base]*(1.-f)+v[base+1]*f
    denominator=gather(w)
    delta=gather(w*residual)/np.maximum(.0001,denominator)
    return smooth(denominator/.13)*np.tanh(delta/opt['scale'])


def trim(d,noise,strength,opt=OPT):
    from .regions import smooth
    if not 0.<=strength<=1.:
        raise ValueError('Unbounded trimming')
    u=np.maximum(0.,d-3.1)
    cap=3.1+2.18*np.tanh(u/2.18)+opt['spread_mm']*np.clip(noise,-1.86,1.93)*smooth(u/5.)
    return strength*smooth(u/3.7)*np.minimum(.0,cap-d)


def taper(p,r,error,w,mode,opt=OPT):
    if len(mode)!=4 or not np.isfinite(mode).all() or np.any((np.array(mode)<0.)|(np.array(mode)>1.)):
        raise ValueError('Invalid optical diameter or length control')
    tail,add,thin,pitch=mode
    high,low=np.maximum(error,0.)*w,np.maximum(-error,0.)*w
    scale=1.+opt['gain']*add*high-opt['rolloff']*thin*low
    signed=pitch*(opt['exposure'][1]*high-opt['exposure'][0]*low)
    q=p[:,0:1]+(p-p[:,0:1])*(1.+signed[:,None,None])
    rad=r*scale[:,None]
    return q.astype('f'),np.clip(rad,np.minimum(r,opt['radius'][0]),np.maximum(r,opt['radius'][1])).astype('f')


def pick(rows,ahead,opt=OPT):
    permitted=[k for k in range(1,len(rows)) if ahead[k]<ahead[0]*opt['tail']]
    if not permitted:
        raise Inconclusive('No safe reduction in outlying roots')
    return min(permitted,key=lambda k:rows[k]['fit'])


def guide(src,view,opt=OPT):
    from .coverage import read_hair
    from .feedback import load_rgb
    from .camera import Camera
    from .transport import LUMA
    from .sideburn import hair_edge
    from .regions import smooth
    from .raster import sample
    p,r=read_hair(src,'scalp')
    root=p[:,0]
    x,y,z=root.T
    frame=load_rgb(src/'matched.png',view['rgb'].shape[1::-1])@LUMA
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    uv=cam.project(p)-.5
    line=np.asarray(view['ann']['hairline'])
    depth=np.zeros(len(p),'f')
    illumination=np.zeros(len(p),'f')
    for part in tc.targets(view):
        sign=part['sign']
        ids=np.flatnonzero(x*sign>0.)
        depth[ids]=z[ids]-hair_edge(root,sign)(y[ids])
        left,top,right,bottom=part['box']
        t,u=np.mgrid[top:bottom,left:right]
        delta=sign*(u-tc.edge_x(line,t,sign))
        valid=part['w']*(~part['test'])
        gain=profile(frame[part['area']]-part['photo'],valid,delta,part['px'],opt)
        # Integrate along the projected front half and tip of the shaft.
        points=uv[ids]-np.float32([[left,top]])
        active=((points>.5)&(points<np.asarray(valid.shape[::-1])-1.5)).all(2)
        value=sample(gain*part['w'],points)*active
        illumination[ids]=np.average(value,axis=1,weights=np.linspace(.67,1.27,p.shape[1]))
    w=smooth((y-32.)/9.)*smooth((101.-y)/10.)*smooth((abs(x)-43.)/12.)*smooth((depth+58.)/17.)
    ids=np.flatnonzero((w>.001)&((depth>3.)|(np.abs(illumination)>.009)))
    if len(ids)<300:
        raise Inconclusive('Transition too short to infer depth')
    return p,r,dict(ids=ids,error=illumination[ids],active=w[ids],offset=depth[ids],
                jitter=np.random.default_rng(opt['seed']).normal(size=len(ids)))


def adjusted(p,r,d,body,limits,mode,opt=OPT):
    from .anchor import seat,stats
    from .regions import smooth
    q,radius=taper(p,r,d['error'],d['active'],mode,opt)
    edge=d['offset']
    stride=trim(edge,d['jitter'],mode[0],opt)*smooth((p[:,0,1]-31.)/6.)*smooth((102.-p[:,0,1])/5.)
    changed=abs(stride)>.016
    roots=p[changed,0].copy()
    if len(roots):
        roots[:,2]+=stride[changed]
        for _ in range(5):
            gap,n=body.distance(roots)
            roots[:,0]-=np.sign(roots[:,0])*np.clip((gap+.063)/np.maximum(.5,abs(n[:,0])),-3.75,3.75)
        gap,n=body.distance(roots)
        ok=(abs(gap+.063)<.055)&(abs(n[:,0])>.58)
        index=np.flatnonzero(changed)[ok]
        q[index]+=(roots[ok]-p[index,0])[:,None,:]
    pair=body.distance(q[:,[0,-1]])[0]
    fix=(pair[:,0]>-.005)|(pair[:,1]<.068)
    if fix.any():
        q[fix],_=seat(q[fix],body,*limits['scalp'],limits['repeat']+6)
    status=stats(body.distance(q[:,[0,-1]])[0])
    motion=np.linalg.norm(q[:,0]-p[:,0],axis=1)
    if motion.max()>18.9 or status['unattached'] or status['submerged_tips']:
        raise Inconclusive('New roots do not seat on the displaced temporal skin')
    tail=tc.tail(edge+q[:,0,2]-p[:,0,2],radius[:,0],d['active'])
    return q,radius,dict(after=status,ahead_mm2=tail,moved=int((motion>.01).sum()),max_mm=motion.max(),
        radius_scale=np.percentile(radius[:,0]/r[:,0],[1,25,50,75,99]),reseated=int(fix.sum()))


def create(src,lab,view,opt=OPT):
    from .anchor import Contact,stats
    p,r,d=guide(src,view,opt)
    ids=d['ids']
    scalp=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    limits=read(ROOT/'configs/anchor.json')
    orig=p[ids]
    points=[orig]
    radii=[r[ids]]
    stats_table=[dict(after=stats(scalp.distance(orig[:,[0,-1]])[0]),
                      ahead_mm2=tc.tail(d['offset'],r[ids,0],d['active']))]
    for k,mode in enumerate(opt['options'][1:],1):
        q,t,row=adjusted(orig,r[ids],d,scalp,limits,mode,opt)
        print('Measured taper',k,row['moved'],round(float(row['ahead_mm2']),4),flush=True)
        points.append(q)
        radii.append(t)
        stats_table.append(row)
    lab.mkdir(parents=True,exist_ok=True)
    path=lab/'motion.npz'
    np.savez_compressed(path,points=np.stack(points),radii=np.stack(radii),ids=ids)
    meta=dict(file=path.relative_to(CP).as_posix(),digest=digest(path),initial=len(p),active=len(ids),
              contact=stats_table,scene=digest(src/'portrait.blend'),source=src.name,options=opt)
    write(lab/'motion.json',meta)
    return meta


def capture(src,lab,view,opt=OPT):
    if not (lab/'motion.json').exists():
        create(src,lab,view,opt)
    doc=read(lab/'motion.json')
    if doc['digest']!=digest(CP/doc['file']) or doc['options']!=opt or doc['scene']!=digest(src/'portrait.blend'):
        raise ValueError('Unexpected temple calibration source')
    return tc.expose(src,lab/'train',view,doc,list(range(len(opt['options']))),opt['seed'],opt['samples'])


def proposal(parent,folder,cfg,view):
    """Relocate only anomalous hairs in front of the measured line. Estimate remaining scalp transmission on a curved grid and vary shaft width and free length. Verify on each side of the head."""
    from .lash_fit import revise
    from .shaft_flow import variant
    base=WORK/read(WORK/'soft_skin.json')['best']
    same=read(base/'params.json')['hair_variant']==cfg['hair_variant']
    source=base if same else parent
    lab=folder/('density' if same else 'recalibrated')
    if digest(parent/'delta.npy')!=digest(source/'delta.npy'):
        raise Inconclusive('Scalp changed after hairline measurement')
    rows=capture(source,lab,view)
    guide=read(lab/'motion.json')
    ahead=[v['ahead_mm2'] for v in guide['contact']]
    mode=pick(rows,ahead)
    checks=tc.expose(parent,lab/'confirm',view,guide,[0,mode],OPT['seed']+9377,OPT['confirm_samples'])
    evidence=dict(selected=mode,origin=source.name,version=parent.name,sweep=rows,check=checks,
                  excess=[ahead[0],ahead[mode]],qualification=tc.safe(*checks,OPT))
    write(lab/'judgement.json',evidence)
    if not evidence['qualification']:
        raise Inconclusive('Measured temporal thickness did not reproduce under a new seed')
    def move(key,p,r):
        if key!='scalp':
            return p,r,None
        with np.load(CP/guide['file']) as data:
            q,t=variant(p,r,data,mode)
        return q,t,guide['contact'][mode]
    proof=revise(parent,folder,cfg,move)
    cfg['native']=dict(shaft_flow=dict(source=guide,mode=mode,expected=cfg['hair_variant']))
    return dict(controls=evidence,contact=proof['diagnostics'],settings=OPT,
                limits='Temporal shape is inferred outside the visible perimeter. This is a frontal test.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    from .analyze_photos import selected
    from .transport import LUMA
    view=selected()[0]
    targets=tc.targets(view)
    a,b=[tc.measurement(load_rgb(loc/'matched.png',view['rgb'].shape[1::-1])@LUMA,targets)
         for loc in (parent,folder)]
    details=consistency(parent,folder,before,after,['hair','forehead','head'])
    g=OPT['guard']
    ok=tc.safe(a,b,OPT) and details['dino'][1]<details['dino'][0]*g['dino']
    ok=ok and details['regional'][1,0]<details['regional'][0,0]*g['regional']
    ok=ok and details['aligned'][1]>details['aligned'][0]-g['identity']
    ok=ok and details['delta_e'][1,0]<details['delta_e'][0,0]+g['colour']
    return bool(ok),dict(before=a,after=b,installed=read(folder/'hairstyle.json'),**details)


def main():
    from .revision import search
    from .analyze_photos import selected
    seen='hairline' in selected()[0]['ann']
    search('palpebral','temple_density','p173_temple',proposal,criterion,
           'front face left45 right45 left90 right90','' if seen else 'No hairline guide',errors=(Inconclusive,tc.Weak))


if __name__=='__main__':
    main()
