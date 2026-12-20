"""Depth-only comb of the photographed temple. Keep each projected root and shaft fixed."""
import numpy as np
from .common import CP,ROOT,REPORT,OUT,read,write,digest
from .camera import Camera
from .regions import smooth
from . import falloff as f

OPT=read(ROOT/'configs/temporal-rays.json')
WORK=CP/'rehearsal/temporal-rays'
PAGE=REPORT/'studies/temporal-rays'


def distribute(cam,p,r,tip):
    if (p.shape!=(*r.shape,3) or p.ndim!=3 or tip.shape!=(len(p),)
          or np.max(abs(tip))>OPT['tip_limit'] or not np.isfinite(tip).all()
          or not np.isfinite(p).all() or not np.isfinite(r).all() or r.min()<=0.
          or np.min(cam.depth(p))<12.):
        raise ValueError('Invalid physical hair geometry')
    ray=p-cam.origin
    arc=np.cumsum(np.linalg.norm(np.diff(p,axis=1),axis=2),axis=1)
    if np.min(arc[:,-1])<.02 or np.min(abs(ray[:,:,2]))<5.:
        raise ValueError('Degenerate fibre')
    t=np.column_stack((np.zeros(len(p)),arc/arc[:,-1:]))
    ratio=t*tip[:,None]/ray[:,:,2]
    q=p+ray*ratio[:,:,None]
    s=r*(1.+ratio)
    return q.astype(p.dtype),s.astype(r.dtype)


def measure(offset,value_weight,y):
    edges=np.arange(*OPT['bins'],dtype=float)
    if not (np.isfinite([offset,value_weight,y]).all() and value_weight.min()>=0):
        raise ValueError('Invalid profile sites')
    def pool(u):
        return np.histogram(offset,bins=edges,weights=u)[0]
    w=pool(value_weight.astype('d'))
    if (w<=1.).any():
        raise ValueError('Insufficient physical samples at hair margin')
    mean=pool(value_weight.astype('d')*y)/w
    filtered=np.convolve(np.pad(mean,1,mode='edge'),[.17,.66,.17],mode='valid')
    loss=np.maximum.accumulate(filtered)-filtered
    return dict(max_drop=float(np.max(loss)),penalty=float(.62*loss.max()+.38*np.maximum(
            0.,-np.diff(filtered)).sum()),profile=mean.tolist(),centres=(.5*(edges[:-1]+edges[1:])).tolist())


def groom(p,r,d,w,settings,camera):
    rear,tip,extend=settings
    u,v=OPT['axis_mm']
    height=p[:,0,1]
    active=w*np.exp(-.5*((height-u)/v)**2)
    stem=p[:,-1]-p[:,0]
    weight=np.exp(-.5*((d+22.8)/10.)**2)
    fade=np.exp(-.5*((d+34.5)/8.)**2)
    lead=np.exp(-.5*((d+4.5)/6.75)**2)
    fine=smooth((r[:,0]-.020)/.026)
    # Spread the short growth behind the denser margin, then turn the tips
    # nearest the margin slightly towards the plane of the reference sensor.
    behind=np.minimum(.90,rear*weight+.68*extend*fade)*smooth((-d-5.)/9.)
    wanted=(-behind+np.clip(-stem[:,2],-.24,.47)*tip*lead*(.37+.63*fine))*active
    wanted*=smooth((d+56.)/12.)
    def norm(t):
        return np.linalg.norm(t,axis=1)
    def angle(a,b):
        return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1)/(norm(a)*norm(b)),-1.,1.)))
    camray=p[:,-1]-camera.origin
    diff=camray*(wanted/camray[:,2])[:,None]
    lo,hi=OPT['fibre_stretch']
    # Find the largest admissible fraction for each strand separately.
    low=np.zeros_like(wanted)
    high=np.ones_like(wanted)
    for _ in range(13):
        mid=(low+high)*.5
        v=stem+mid[:,None]*diff
        k=norm(v)/norm(stem)
        ok=(k>lo)&(k<hi)&(angle(stem,v)<OPT['turn_degrees'])
        low=np.where(ok,mid,low)
        high=np.where(ok,high,mid)
    return distribute(camera,p,r,wanted*low)


def chart():
    from .anchor import Contact,stats
    from .coverage import read_hair
    from .journal import signature
    settings=read(OUT/'edit.json')
    if settings['version']!=OPT['subject'] or settings['sha']!=digest(OUT/'digital_human.blend'):
        raise ValueError('Adjust comb for the confirmed crop')
    src=CP/'feedback'/settings['version']
    camera=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    p,r=read_hair(src,'scalp')
    domain=f.domain(p,OPT['sign'])
    ids=domain['ids']
    before,radius=p[ids],r[ids]
    d=domain['xy'][:,0]+f.OPT['distance_mm'][0]
    base=read(src/'params.json')['material']['bake_dir']
    folder=WORK/signature(settings['sha'],OPT,[__file__,src/'params.json',CP/'03_relief/fit.json'])[:14]
    if (folder/'motion.json').is_file():
        rec=read(folder/'motion.json')
        if rec['digest']!=digest(folder/'motion.npz'):
            raise ValueError('Changed strand calibration')
        return folder,rec
    surface=Contact.surface(CP/base)
    saved=[]
    rows=[]
    for label,mode in OPT['modes'].items():
        q,s=groom(before,radius,d,domain['w'],mode,camera)
        gaps=surface.distance(q[:,[0,-1]])[0]
        bad=gaps[:,1]<OPT['soft_tissue_mm']
        q[bad],s[bad]=before[bad],radius[bad]
        report=stats(surface.distance(q[:,[0,-1]])[0])
        px=np.linalg.norm(camera.project(q)-camera.project(before),axis=2).max()
        width=np.abs((s*camera.depth(before))/(radius*camera.depth(q))-1.).max()
        if (not np.array_equal(q[:,0],before[:,0]) or not np.array_equal(s[:,0],radius[:,0])
            or report['unattached'] or report['submerged_tips'] or px>OPT['projection_px']
            or width>OPT['angular_fraction']):
            raise ValueError('Lost protected contact or frontal projection '+str((px,width,report)))
        den=f.density(domain,q,s)
        shift=np.linalg.norm(q-before,axis=2).max(axis=1)
        rows.append(dict(name=label,blocked=int(bad.sum()),active=int((shift>.005).sum()),
                turn_mm=float(shift.max()),contour=f.flare(den),px=float(px),width=float(width),contact=report))
        print(label,rows[-1]['active'],'peak px',round(px,7),'density reversal',round(f.flare(den),4),flush=True)
        saved.append((q,s))
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/'motion.npz'
    points,radii=map(np.stack,zip(*saved))
    np.savez(file,ids=ids,points=points,radii=radii,d=d,w=domain['w'])
    result=dict(source=settings['version'],initial=len(p),scene=settings['sha'],digest=digest(file),
      options=dict(options=list(OPT['modes'].values())),file=str(file.relative_to(CP)),analysis=rows)
    write(folder/'motion.json',result)
    return folder,read(folder/'motion.json')
