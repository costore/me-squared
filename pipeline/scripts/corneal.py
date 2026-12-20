"""Measure the Cycles angular impulse response and fit a high-contrast studio environment."""
import os
import numpy as np
from .common import CP,ROOT,MODELS,read


def measured(data,mask,eyes):
    items=[]
    y,x=np.ogrid[:mask.shape[0],:mask.shape[1]]
    for i,row in enumerate(eyes):
        u,v,r=row['observed']
        valid=(mask>.49)&(np.hypot(x-u,y-v)<r*1.065)
        b,a=np.where(valid)
        dirs=data[valid]
        length=np.linalg.norm(dirs,axis=1)
        keep=(length>.95)&(dirs[:,1]<-.28)
        d=dirs[keep]/length[keep,None]
        # Camera approximately frontal. Infer incidence from the half-vector.
        cosine=np.sqrt(np.clip(.5*(1.-d[:,1]),0.,1.))
        items.append(np.column_stack([np.full(len(d),i),a[keep],b[keep],np.zeros((len(d),3)),d,cosine]))
    return np.vstack(items)


def turn(env,dirs,truth,cfg):
    from .room import latlong,sample
    aim=np.maximum(truth.astype('f'),0.)
    angles=np.linspace(-np.pi,np.pi,cfg['yaw_steps'],endpoint=False)
    best=dict(yaw=0.,pitch=0.,error=1.e6,strength=cfg['strength_limits'][0])
    if not len(dirs) or np.max(aim)<1.e-6:
        return best
    mean=max(.00001,aim.mean())
    sd=max(.00001,aim.std())
    peak=np.quantile(aim,.985)
    w=(aim-mean)/sd
    for pitch in np.radians(cfg['pitch_deg']):
        u,v=latlong(dirs,0.,pitch).T
        uv=u[None]-angles[:,None]/(2.*np.pi)
        light=sample(env,uv,np.broadcast_to(v,uv.shape))
        # A uniform soft wall can minimize a pixel MSE without reproducing
        # any glints. Include peak width, contrast and location separately.
        mu=np.maximum(1.e-8,light.mean(1))
        sigma=np.maximum(1.e-8,light.std(1))
        p98=np.partition(light,int(.985*len(aim)),axis=1)[:,int(.985*len(aim))]
        strength=np.clip((.29*mean+.38*sd+.33*peak)/np.maximum(.00001,.29*mu+.38*sigma+.33*p98),*cfg['strength_limits'])
        weighted=light*strength[:,None]
        corr=(light@w)/(sigma*len(aim))
        errors=.41*np.mean(np.abs(weighted-aim),1)/mean+.33*(1.-np.clip(corr,-1.,1.))
        errors+=.37*np.abs(sigma*strength-sd)/sd+.24*np.abs(mu*strength-mean)/mean
        errors+=.34*np.abs(p98*strength-peak)/max(.01,peak)
        errors+=.55*np.maximum(.0,cfg.get('contrast_floor',.0)-p98/mu)
        j=int(np.argmin(errors))
        if errors[j]<best['error']:
            best=dict(yaw=angles[j],pitch=pitch,error=errors[j],strength=strength[j]*cfg['target_strength'],
                   correlation=corr[j],mean=mu[j]*strength[j],std=sigma[j]*strength[j],p98=p98[j]*strength[j])
    return best


def measure(parent,folder,view,settings,cfg):
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
    import cv2 as cv
    from .bootstrap import fetch
    from .regions import linear
    from .room import energy
    from .runtime import blender
    from .feedback import WORK
    opt=read(ROOT/'configs/room.json')
    if not (folder/'directions.exr').exists() or not (folder/'mask.exr').exists():
        blender('corneal-calibration','probe_returns',folder,file=parent/'portrait.blend',log=folder/'angles.log')
    mask=cv.imread(str(folder/'mask.exr'),-1)[...,0]
    data=cv.imread(str(folder/'directions.exr'),-1)[...,::-1]
    d=2.*data/np.maximum(mask[:,:,None],.01)-1.
    eyes=read(CP/'06_features/fit.json')['eyes']
    raw=view['rgb'].astype('f')/255.
    if mask.shape!=raw.shape[:2]:
        mask0=mask
        dims=raw.shape[1::-1]
        mask=cv.resize(mask0,dims)
        d=cv.resize(d*mask0[:,:,None],dims)/np.maximum(mask[:,:,None],.01)
    rows=measured(d,mask,eyes)
    np.save(folder/'cycles_directions.npy',rows)
    y,x=rows[:,2].astype(int),rows[:,1].astype(int)
    dirs=rows[:,6:9]
    if len(y)<40:
        raise ValueError('Insufficient returns for a directional lighting fit')
    camera=settings['camera']
    light=linear(np.maximum(.001,cv.cvtColor(raw,cv.COLOR_RGB2GRAY))**camera['gamma'])/2.**camera['exposure']
    local=energy(light,3.06*view['row']['face_width_px']/710.)
    fresnel=.0249+.9751*(1.-rows[:,9])**5
    goal=np.minimum(5.5,np.maximum(.0,energy(light-.88*local,.585)[y,x]/fresnel))
    fits={}
    for name,sha in opt['environments'].items():
        file=MODELS/'lighting'/name
        file.parent.mkdir(exist_ok=True)
        fetch(file,sha,'https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/'+name)
        color=cv.imread(str(file),cv.IMREAD_ANYDEPTH|cv.IMREAD_COLOR)
        lum=np.clip(color,0.,cfg['limit'])@np.array([.0722,.7152,.2126],dtype='f')
        fits[name]=turn(energy(lum,lum.shape[1]/207.),dirs,goal,cfg)
    filename=min(fits,key=lambda name:fits[name]['error'])
    best=fits[filename]
    spec=dict(filename=filename,rotation=[best['pitch'],0.,best['yaw']],strength=best['strength'],
           limit=cfg['limit'],sha=opt['environments'][filename],retinal=True)
    calc=np.load(WORK/'p41_room/returns.npy')
    norm=d[calc[:,2].astype(int),calc[:,1].astype(int)]
    visible=np.linalg.norm(norm,axis=1)
    valid=(visible<1.01)&(visible>.97)
    cosine=np.sum(norm[valid]*calc[valid,6:9],1)/visible[valid]
    return spec,dict(directions=len(rows),prior_rays=len(calc),prior_shared=int(len(cosine)),
             median_direction_error_deg=float(np.degrees(np.arccos(np.clip(np.median(cosine),-1.,1.)))) if len(cosine) else None,
             target_radiance=np.percentile(goal,[10,50,95,98.5,100]),studios=fits)


def proposal(parent,folder,cfg,view):
    """Fit peak radiance, angular contrast and glint placement using two linear Cycles passes through the final lash and lens geometry."""
    opt=read(ROOT/'configs/incident.json')
    spec,results=measure(parent,folder,view,cfg,opt)
    cfg['optical_scene'].update(cards=[],hdri=spec,cornea_roughness=opt['roughness'])
    cfg['eyes']['sclera']*=opt['sclera_gain']
    cfg['eyes']['lights']=[]
    cfg['quality']=opt['samples']
    return dict(settings=spec,angular=results,control=opt)


def criterion(parent,folder,before,after):
    from .room import criterion as check
    return check(parent,folder,before,after)
