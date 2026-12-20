"""Vascular conjunctiva and separation of estimated pigmentation from incident light."""
import cv2 as cv
import numpy as np
from .common import ROOT,CP,read,digest
from .regions import smooth,srgb,blur
from .generate_textures import png
from .glints import patches,summary
from .feedback import load_rgb


def pigment(old,amount):
    return np.exp((1.-amount)*np.log(np.maximum(old,.025)))


def atlas(seed,size,limbus,gain):
    """Limbus, vessel tree, soft vascular flush and conjunctival fibre variance in linear RGB."""
    rng=np.random.default_rng(seed)
    axis=np.linspace(-1.,1.,size,dtype='f')
    x,y=axis[None,:],axis[:,None]
    radius=np.hypot(x,y)
    veins=np.zeros((size,size),np.uint8)
    def draw(tip,direction,sag,full,n,red,gauge):
        side=np.array([-direction[1],direction[0]])
        knots=rng.normal(0.,.0075,9).cumsum()
        knots[0]=0.
        t=np.linspace(.0,1.,n)
        sway=np.interp(t,np.linspace(.0,1.,len(knots)),knots)+sag*t*t
        sway+=.0028*np.sin(45*t)*np.sin(t*np.pi)
        path=tip[None,:]+t[:,None]*direction*full+sway[:,None]*side
        path=((path+1)*.5*(size-1)).round().astype(np.int32)
        for k,chunk in enumerate(np.array_split(np.arange(len(path)-1),3)):
            pts=path[chunk[0]:chunk[-1]+2]
            cv.polylines(veins,[pts],False,int(red*(1.-k*.18)),
                         max(1,int(round(gauge*(1.-k*.25)*size/2048))),cv.LINE_AA)
        return path*2./(size-1)-1.
    for j in range(144):
        theta=rng.uniform(0.,2*np.pi)
        root=np.array([np.cos(theta),np.sin(theta)])*rng.uniform(.725,.978)
        direction=-root/np.linalg.norm(root)
        cap=rng.uniform(.179,.53)
        color=rng.integers(99,232)
        path=draw(root,direction,rng.uniform(-.082,.08),cap,51,color,rng.uniform(1.1,2.45))
        for d in range(int(rng.integers(1,4))):
            idx=rng.integers(11,38)
            phi=theta+(1.-(d%2)*2.)*rng.uniform(.135,.65)
            tangent=-np.array([np.cos(phi),np.sin(phi)])
            draw(path[idx],tangent,rng.uniform(-.041,.041),cap*rng.uniform(.17,.49),30,color*.69,1.06)
    local=veins.astype('f')/255.
    cap=(.74*blur(local,size/2300.)+.26*blur(local,size/723.))
    cap*=smooth((radius-limbus-.006)/.075)*smooth((1.-radius)/.10)
    def grain(k):
        return cv.resize(rng.normal(size=(k,k)).astype('f'),(size,size),interpolation=cv.INTER_CUBIC)
    flushing=smooth((radius-.475)/.384)
    vascular=blur(cap,size/192.)*2.8
    stroma=1.+.017*grain(19)+.011*grain(54)+.008*grain(208)
    ring=.24+.76*smooth((radius-limbus+.017+.0029*grain(97))/.112)
    color=np.array([.551,.505,.466],'f')-flushing[:,:,None]*np.array([.059,.178,.181],'f')
    color-=(vascular*gain)[:,:,None]*np.array([.066,.184,.224],'f')
    color*=1.-(cap*gain)[:,:,None]*np.array([.27,.74,.79],'f')
    return np.clip(color*(stroma*ring)[:,:,None],.015,.83),cap


def proposal(parent,folder,cfg,view):
    """Reduce the warm light cast in the globe pigment. Model local tear roughness, capillaries and a gradual limbal transition. Fine vessels are procedural."""
    opt=read(ROOT/'configs/conjunctiva.json')
    cv.setNumThreads(6)
    settings=cfg['optical_scene']
    settings.update(sclera_gloss=opt['sclera_specular'],wetness=opt['sclera_wetness'],
                    cornea_roughness=opt['cornea_roughness'])
    settings['meniscus']['roughness']=opt['tear_roughness']
    cfg['eyes']['sclera']=opt['sclera_diffuse']
    cfg['quality']=opt['samples']
    meta={}
    record={}
    for k,eye in enumerate(read(CP/'06_features/fit.json')['eyes']):
        side=eye['side']
        for key in ('sclera','iris'):
            label=key.capitalize()+'.'+side
            old=settings['color_gain'][label]
            settings['color_gain'][label]=pigment(old,opt[key+'_chroma_correction'])
        settings['iris_gain'][side]*=opt['iris_illuminant_gain'][k]
        color,cap=atlas(opt['seed']+k*1864,opt['size'],eye['iris']/eye['radius'],opt['vessel_strength'])
        file=folder/f'conjunctiva_{side}.png'
        png(file,srgb(color),16)
        png(folder/f'capillaries_{side}.png',cap,16)
        meta[side]=dict(file=file.relative_to(CP).as_posix(),sha=digest(file))
        record[side]=dict(visible_vessel_fraction=np.mean(cap>.146),limbus=eye['iris']/eye['radius'],
                     iris_gain=settings['iris_gain'][side])
    settings['conjunctiva']=dict(fields=meta,model=opt)
    cfg['final_finish']=True
    return dict(ocular=record,model=opt)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    p=patches(view)
    ref=view['rgb'].astype('f')/255.
    def stats(img):
        groups=summary(img,p)
        color=[]
        scatter=[]
        for key,g in groups.items():
            color.append(g['sclera']['mid'])
            scatter.append(g['iris']['range'][1]-g['iris']['range'][0])
        return dict(colors=np.array(color),iris_range=np.mean(scatter))
    a,b,c=[stats(im) for im in [ref,load_rgb(parent/'matched.png',ref.shape[1::-1]),
                                load_rgb(folder/'matched.png',ref.shape[1::-1])]]
    delta=after['regions']['eyes']['delta_e76']-before['regions']['eyes']['delta_e76']
    # Preserve enough measured chromaticity under the photo illuminant while
    # avoiding extreme tint in the albedo of a relit iris.
    record=read(folder/'changes.json')['updates']['ocular']
    cranial=all(.004<e['visible_vessel_fraction']<.19 for e in record.values())
    err=np.mean(abs(c['colors']-a['colors']))
    return cranial and err<11.9 and c['iris_range']>.91*b['iris_range'] and delta<1.64,dict(
           reference=a,prior=b,new=c,delta_eye_delta_e=delta,sclera_mae=err)
