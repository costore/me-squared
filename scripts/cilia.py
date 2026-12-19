"""A physical series of lash inclinations under the recovered camera and refracting glasses."""
import numpy as np
from .common import CP,ROOT,read,write,digest,CONFIG
from .regions import smooth,blur


def turn_row(p,r,rng,dip,bend,outwards,diameter,taper):
    """Rotate the tangents at fixed arclength, perturbing small adjacent fans as a unit."""
    n,k=p.shape[:2]
    u=np.linspace(0.,1.,n)[:,None]
    t=np.linspace(.0,1.,k)[None,:]
    v=(t[:,1:]+t[:,:-1])*.5
    primaries=np.linspace(0.,1.,max(4,n//4))
    fan=np.interp(u.ravel(),primaries,rng.normal(size=len(primaries)))[:,None]
    jitter=rng.normal(size=(n,1))
    factor=.76+.36*np.sin(np.pi*u**1.24)+.148*fan+.118*jitter
    angle=(dip*factor-bend*v**1.42)*smooth((v+.043)/.17)
    direction=np.sign(p[:,0,0].mean())
    outward=direction*outwards*(u+.128*fan+.124*jitter-.109)*(.64+.82*v)
    x,y,z=np.moveaxis(np.diff(p.astype('d'),axis=1),2,0)
    y,z=y*np.cos(angle)-z*np.sin(angle),y*np.sin(angle)+z*np.cos(angle)
    x,z=x*np.cos(outward)+z*np.sin(outward),z*np.cos(outward)-x*np.sin(outward)
    d=np.stack([x,y,z],axis=2)
    pos=p[:,:1]+np.concatenate([np.zeros_like(d[:,:1]),np.cumsum(d,axis=1)],axis=1)
    late=r[:,:1]*(.016+.984*(1.-t**2.22)**1.14)
    width=diameter*(taper*late+(1.-taper)*r)
    return pos.astype('f'),np.maximum(.00011,width).astype('f')


def profile(truth,prediction,weight,scale):
    """Test both the dark contour and falloff on either side of the eyelid."""
    delta=truth-prediction
    coarse=blur(delta,3.08*scale)
    fine=blur(delta,.76*scale)
    def energy(img):
        return np.sqrt(.0003+blur((img-blur(img,1.91*scale))**2,2.16*scale))
    dist=.47*abs(coarse)+.63*abs(fine-coarse)+.32*abs(delta-fine)+.48*abs(energy(truth)-energy(prediction))
    return float(np.average(dist,weights=weight))


def visible_moment(control,current,weight):
    return float(np.average(abs(current-control),weights=weight))


def choose(rows):
    safe=[i for i,d in enumerate(rows) if not d['collision']]
    if not safe:
        raise ValueError('No safe orientation for this eyelid')
    return min(safe,key=lambda k:.43*rows[k]['train']+.57*rows[k]['test'])


def flex(points,radii,settings,variant):
    """Construct each row in its original order. Keep all follicles and bindings."""
    if variant==0:
        return points.copy(),radii.copy()
    rng=np.random.default_rng(settings['seed'])
    positions=[]
    widths=[]
    start=0
    for side in 'RL':
        for j,key in enumerate(['lash_upper','lash_lower']):
            end=start+CONFIG['groom'][key]
            p,r=turn_row(points[start:end],radii[start:end],rng,*settings['rows'][variant][j])
            positions.append(p)
            widths.append(r)
            start=end
    if start!=len(points):
        raise ValueError('Unrecognised eyelash order')
    return np.concatenate(positions),np.minimum(np.concatenate(widths),settings['proximal_radius_limit_mm'])


def zone(aperture,px,period):
    from .regions import inflate
    outer=inflate(aperture,9.7*px)
    inner=1.-inflate(1.-aperture,8.4*px)
    mask=blur(np.maximum(outer-inner,0.).astype('f'),1.06*px)
    x=np.arange(aperture.shape[1])
    held=(x//period)%3==1
    return mask,held[None,:]


def region(view,opt):
    from .regions import masks
    m=masks(view)
    px=view['row']['face_width_px']/710.
    area,held=zone(m['eyes'],px,opt['test_period'])
    allow=(1.-np.clip(m['frame'],0.,1.))*area
    y,x=np.where(allow>.001)
    pad=round(24*px)
    box=[max(int(x.min())-pad,0),max(int(y.min())-pad,0),
         min(int(x.max())+pad,area.shape[1]),min(int(y.max())+pad,area.shape[0])]
    left,top,right,bottom=box
    roi=np.s_[top:bottom,left:right]
    return cap(view['rgb'][roi].astype('f')/255.),allow[roi],held[:,left:right],box,px


def cap(image):
    from .transport import LUMA
    return (image@LUMA).astype('f')


def capture(parent,folder,view,opt):
    from .coverage import read_hair
    from .runtime import blender
    target=folder/'measurements'
    target.mkdir(exist_ok=True,parents=True)
    p,r=read_hair(parent,'lashes')
    box=region(view,opt)[3]
    state=dict(sha=digest(parent/'portrait.blend'),cfg=opt,box=box,wh=list(view['rgb'].shape[1::-1]))
    path=target/'study.json'
    if path.exists() and read(path)!=state:
        raise ValueError('Attempt to reuse a different lash study')
    write(path,state)
    for i in range(len(opt['rows'])):
        file=target/('%02d.npz'%i)
        if not file.is_file():
            u,w=flex(p,r,opt,i)
            np.savez(file,p=u,r=w)
    certificate=target/'status.json'
    if not certificate.exists() or any(not (target/('%02d.png'%i)).is_file() for i in range(len(opt['rows']))):
        blender('lash-shape','probe_cilia',target,file=parent/'portrait.blend',log=folder/'cilia.log')
    info=read(certificate)
    if info['input']!=digest(path):
        raise ValueError('Invalid eyelash geometry measurements')
    return target,info


def screen(parent,folder,view,opt):
    from .feedback import load_rgb
    target,info=capture(parent,folder,view,opt)
    truth,allow,held,box,px=region(view,opt)
    l,t,r,b=box
    rows=[]
    original=None
    for i,stat in enumerate(info['rows']):
        file=target/('%02d.png'%i)
        if digest(file)!=stat['image'] or digest(file.with_suffix('.npz'))!=stat['variant']:
            raise RuntimeError('Mismatched optical probe')
        img=cap(load_rgb(file,view['rgb'].shape[1::-1])[t:b,l:r])
        if original is None:
            original=img
        rows.append(dict(index=i,**stat,train=profile(truth,img,allow*~held,px),
                    test=profile(truth,img,allow*held,px),effect=visible_moment(original,img,allow)))
    index=choose(rows)
    result=dict(exposures=rows,best=index,screen_region=box,
            model='Compound changes in tangent along the shaft, preserving the original attachment. Row, bend and diameter are estimated.')
    write(folder/'selection.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Select the observed lid contour by varying the physical inclination, fan and taper of the original strands. Reject lash-globe and lash-spectacle intersections. Preserve the original follicles."""
    from .lash_fit import revise
    opt=read(ROOT/'configs/cilia.json')
    fit=screen(parent,folder,view,opt)
    i=fit['best']
    def change(k,p,r):
        if k!='lashes':
            return p,r,None
        v,w=flex(p,r,opt,i)
        return v,w,dict(displacement_mm=np.max(np.linalg.norm(v[:,-1]-p[:,-1],axis=1)),
                root_drift_mm=np.max(np.linalg.norm(v[:,0]-p[:,0],axis=1)),
                min_radius_mm=w.min(),max_radius_mm=w.max(),settings=opt['rows'][i])
    cfg['quality']=opt['samples']
    return dict(controls=fit,geometry=revise(parent,folder,cfg,change))


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .complexion import consistency
    v=selected()[0]
    fit=read(folder/'selection.json')
    truth,allow,held,box,px=region(v,read(ROOT/'configs/cilia.json'))
    l,t,r,b=box
    def compare(f):
        pred=cap(load_rgb(f/'matched.png',v['rgb'].shape[1::-1])[t:b,l:r])
        return dict(score=profile(truth,pred,allow,px),control=profile(truth,pred,allow*held,px))
    a,both=compare(parent),compare(folder)
    data=consistency(parent,folder,before,after,['eyes','periocular'])
    accept=(fit['best']!=0 and both['score']<a['score'] and both['control']<a['control']*1.0075
       and data['dino'][1]<data['dino'][0]*1.041)
    return accept,dict(before=a,current=both,**data)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'fixation','lashes','p87_lashes','eye bare_eye face right45')
