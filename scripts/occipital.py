"""Infer a short, tapered nape and crown whorl behind the observed hairline."""
import cv2 as cv
import numpy as np
from scipy.interpolate import PchipInterpolator
from .common import CP,ROOT,read,write,digest
from .groom import unit,scatter,strands
from .regions import smooth
from .raster import sample
from .feedback import load_rgb
from .generate_textures import noise3

OPT=read(ROOT/'configs/occipital.json')
LINE=PchipInterpolator(*np.array(OPT['line']).T)


def boundary(p):
    x,y,z=p.T
    return y-LINE(np.clip(abs(np.degrees(np.arctan2(x,z))),90.,180.))


def taper(h):
    f=smooth((h-OPT['fade_begin_mm'])/OPT['fade_mm'])
    return .44+.56*f,.37+.63*f


def orientation(roots,n):
    """Project a smooth growth field onto the tangent plane before adding curl."""
    x,y,z=roots.T
    flow=np.c_[-.18+.008*x+.13*np.sin(y*.073+x*.042),-.92*np.ones_like(y),
               -.29-.0068*z+.09*np.sin(x*.126)]
    s=roots-OPT['crown_mm']
    radial=s-n*np.sum(s*n,axis=1,keepdims=True)
    crown=unit(np.cross(n,radial)+.46*radial)
    turn=np.exp(-(np.linalg.norm(s,axis=1)/38.)**2.35)
    flow+=(1.43*crown-flow)*turn[:,None]
    return unit(flow-n*np.sum(flow*n,axis=1,keepdims=True))


def scope(roots):
    x,y,z=roots.T
    around=abs(np.rad2deg(np.arctan2(x,z)))
    return smooth((around-101.)/21.)*smooth((9.-z)/20.)


def adjust(p,r,n,seen,rng):
    roots=p[:,0]
    area=scope(roots)*smooth((.89-seen)/.74)
    spread=noise3(roots,6.3,OPT['seed'])
    h=boundary(roots)+spread*OPT['wave_mm']
    width,length=taper(h)
    offset=orientation(roots,n)
    original=unit(p[:,-1]-p[:,0])
    lay=unit(.62*n+1.08*offset+.137*rng.normal(size=roots.shape))
    # Retain individual shaft curvature while adjusting the growth direction.
    blend=area*(.42+.17*smooth((roots[:,1]-49.)/46.))
    flow=unit(original+(lay-original)*blend[:,None])
    progress=np.linalg.norm(p-roots[:,None,:],axis=2)
    bent=p+(flow-original)[:,None,:]*progress[:,:,None]
    gain=1.+area*(length-1.)
    radius=1.+area*(width-1.)
    new=roots[:,None,:]+gain[:,None,None]*(bent-roots[:,None,:])
    return np.where(area[:,None,None]>0.,new,p).astype(p.dtype),(radius[:,None]*r).astype(r.dtype)


def profile(image):
    """Contrast-normalized edge profiles across the central back hairline."""
    if image.ndim==3:
        image=image@np.array([.263,.654,.083])
    h,w=image.shape
    px=h/1000.
    smoothed=cv.GaussianBlur(image.astype('f'),(0,0),1.8*px)
    xs=np.arange(int(.357*w),int(.643*w),max(1,round(3.*px)))
    y0,y1=int(h*.545),int(h*.856)
    values=smoothed[y0:y1,xs]
    # Search only where the two shoulders of the transition are visible.
    def kernel(radius):
        return np.maximum(0.,np.roll(values,-radius,axis=0)-np.roll(values,radius,axis=0))
    grad=kernel(max(1,round(7.*px)))
    guard=round(.045*h)
    start=grad[guard:-guard].argmax(axis=0)+guard
    rows=np.arange(-guard,guard+1)[:,None]+start
    traces=values[rows,np.arange(len(xs))]
    dark=traces[:max(2,guard//3)].mean(0)
    light=traces[-max(2,guard//3):].mean(0)
    valid=light-dark>.085
    norm=(traces-dark)/np.maximum(.05,light-dark)
    canonical=np.median(norm[:,valid],axis=1)
    if valid.sum()<.32*len(xs):
        raise ValueError('Nape not visible in the measured rear camera')
    monotone=np.maximum.accumulate(canonical)
    ends=np.interp([.15,.85],monotone,np.arange(len(monotone)))
    spread=max(round(px*2.),1)
    derivative=(canonical[spread:]-canonical[:-spread])/spread
    return dict(relative_peak=np.percentile(derivative,96)*px,
             transition_px=(ends[1]-ends[0])/px,contrast=np.median((light-dark)[valid]),
             strips=int(valid.sum()),canonical=canonical)


def sample_edge(contact,count,points,rng):
    """Sample only the posterior edge on the displaced scalp and upper neck."""
    from .face_model import triangulate
    m=boundary(contact.v)
    candidate=(scope(contact.v)>.12)&(m>OPT['vellus_start_mm']-1.3)&(m<5.)
    tri=triangulate(contact.q[candidate[contact.q].all(1)])
    root,normal=scatter(contact.v,contact.n,tri,count*6,rng)
    distance=boundary(root)+noise3(root,6.3,OPT['seed'])*OPT['wave_mm']
    prob=smooth((distance-OPT['vellus_start_mm'])/10.)*smooth((4.-distance)/3.6)
    prob*=smooth(scope(root))*smooth((-normal[:,2]-.23)/.52)
    idx=rng.choice(len(root),count,p=prob/prob.sum(),replace=False)
    p,n,d=root[idx],normal[idx],distance[idx]
    growth=unit(n*.52+orientation(p,n))
    grade=smooth((d-OPT['vellus_start_mm'])/16.)
    length=rng.uniform(.39,.95,len(p))*(.74+.67*grade)
    radius=rng.uniform(.010,.022,len(p))*(.70+.56*grade)
    return strands(p,n,growth,length,radius,rng,points,bend=.11*growth,scatter_angle=.26,
                   tip=.33,depth=.031)


def groom(parent,folder,cfg):
    from .hair_density import geometry
    from .lash_fit import revise
    from .anchor import Contact,seat
    cam,depth,_=geometry(parent)
    rng=np.random.default_rng(OPT['seed'])
    contact=Contact.surface(CP/cfg['material']['bake_dir'])
    desc=cfg['optical_scene'].get('filament',{}).get('scalp')
    def change(key,p,r):
        if key!='scalp':
            return p,r,None
        _,n=contact.distance(p[:,0])
        seen=np.max(smooth((4.7-abs(sample(depth,cam.project(p))-cam.depth(p)))/2.48),axis=1)
        a,b=adjust(p,r,n,seen,rng)
        count=OPT['vellus_count']
        fine,fine_r=sample_edge(contact,count,p.shape[1],rng)
        gap=cam.depth(fine)-sample(depth,cam.project(fine))
        keep=(gap>4.7).all(axis=1)
        if keep.sum()<.86*count:
            raise ValueError('Posterior transition visible from the reference lens')
        extra=keep.sum()
        if desc:
            path=CP/desc['file']
            if digest(path)!=desc['sha']:
                raise ValueError('Missing measured scalp pigmentation')
            old=np.load(path)
            if len(old)!=len(p):
                raise ValueError('Pigmentation before posterior extension was not aligned')
            out=folder/'pigment.npy'
            np.save(out,np.r_[old,rng.uniform(.008,.059,extra)].astype('f'))
            desc.update(file=out.relative_to(CP).as_posix(),sha=digest(out))
        transformed=np.concatenate([a,fine[keep]])
        widths=np.concatenate([b,fine_r[keep]])
        anchors=read(ROOT/'configs/anchor.json')
        corrected,check=seat(transformed,contact,*anchors['scalp'],anchors['repeat'])
        movement=np.linalg.norm(corrected[:len(p)]-p,axis=2).max(1)
        visible=movement[seen>.999].max(initial=0.)
        if visible>.0002 or check['after']['unattached'] or check['after']['submerged_tips']:
            raise ValueError(f'Scalp contact or frontal evidence changed {visible} {check}')
        return corrected,widths,dict(contact=check,added=int(extra),
            modified_guides=int((movement>.015).sum()),observed_max_change_mm=visible,
            max_tip_shift_mm=np.linalg.norm(corrected[:len(p),-1]-p[:,-1],axis=1).max())
    return revise(parent,folder,cfg,change)


def proposal(parent,folder,cfg,view):
    """Blend posterior scalp hair into shorter, finer nape hairs on the displaced skin. Reorient the hidden crown, keeping observed strands unchanged. Posterior haircut is inferred."""
    from .runtime import blender
    data=groom(parent,folder,cfg)
    cfg['quality']=OPT['quality']
    support=folder/'rear_control.png'
    if not support.is_file():
        blender('occipital-control','probe_occipital',support,file=parent/'portrait.blend',log=folder/'rear.log')
    return dict(controls=OPT,report=data)


def criterion(parent,folder,before,after):
    from .complexion import consistency
    a,b=[profile(load_rgb(p)) for p in [folder/'rear_control.png',folder/'studies/back.png']]
    m=consistency(parent,folder,before,after,['scalp','skin'])
    guard=OPT['guard']
    stats=read(folder/'changes.json')['updates']['report']['diagnostics']['scalp']
    ok=(stats['observed_max_change_mm']<.0002 and b['relative_peak']<a['relative_peak']*guard['relative_peak']
        and b['transition_px']>a['transition_px'] and b['contrast']>a['contrast']*guard['contrast']
        and m['aligned'][1]>m['aligned'][0]-guard['sface'] and m['dino'][1]<m['dino'][0]*guard['region'])
    return bool(ok),dict(initial=a,candidate=b,**m,
       caution='The taper metric describes the inferred posterior haircut only.')


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'ear_tone','occipital','p111_nape','back left90 right90 left45 front')
