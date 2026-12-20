"""Use the actual corneal reflection directions to propose editable studio lights."""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,read,write
from .feedback import load_rgb
from .regions import linear,blur,masks
from .runtime import blender
from .ocular_fit import distance,reflections


def gain(reference,previous,gamma,maximum):
    first=linear(np.clip(reference/255.,.012,1.)**gamma)
    current=linear(np.clip(previous/255.,.012,1.)**gamma)
    return float(np.clip((first/np.maximum(current,1.e-7))**.79,1./maximum,maximum))


def cluster(rays,weight,count,radius,span):
    """Extract dominant angular islands. Each yields one finite area panel, never an image."""
    weight=np.maximum(weight.astype('d'),0.)
    if len(weight)==0:
        return []
    from scipy.spatial import cKDTree
    center=np.array([0.,-.091,.034])
    axis=rays[:,6:9].astype('d')
    base=rays[:,3:6].astype('d')-center
    to_light=axis*(radius-np.sum(axis*base,1,keepdims=True))+base
    d=to_light/np.maximum(.00001,np.linalg.norm(to_light,axis=1,keepdims=True))
    tree=cKDTree(d)
    groups=tree.query_ball_tree(tree,span)
    items=[]
    start=weight.sum()
    for _ in range(count):
        work=np.array([weight[index].sum() for index in groups])
        j=work.argmax()
        if work[j]<=max(.0001,.039*start):
            break
        idx=np.asarray(groups[j])
        points=d[idx]
        w=weight[idx]/work[j]
        avg=w@points
        avg/=max(.00001,np.linalg.norm(avg))
        side=np.cross([0.,0.,1.],avg)
        side/=max(.00001,np.linalg.norm(side))
        up=np.cross(avg,side)
        spread=((points@np.stack((side,up),1))**2).T@w
        widths=np.sqrt(spread)*3.48*radius
        widths=np.clip(widths,[.052,.042],[.28,.205])
        loc=center+radius*avg
        items.append(dict(axis=avg,position=loc,weighted_fraction=work[j]/start,size=widths,
                        pixel_samples=len(idx),sides=[w@(rays[idx,0]==k) for k in (0,1)]))
        distance=np.linalg.norm(d-avg[None],axis=1)
        weight*=np.clip((distance-span)/(.42*span),0.,1.)
    return items


def patches(view):
    eye=masks(view)['eyes']>.55
    inside=cv.erode(eye.astype('uint8'),np.ones((5,5),np.uint8))>0
    y,x=np.ogrid[:eye.shape[0],:eye.shape[1]]
    groups={}
    for record in read(CP/'06_features/fit.json')['eyes']:
        u,v,r=record['observed']
        radius=np.hypot(y-v,x-u)/r
        region=dict(sclera=inside&(radius>1.24)&(radius<2.37),
                    iris=inside&(radius>.52)&(radius<.86),pupil=inside&(radius<.37))
        groups[record['side']]=region
    return groups


def summary(img,groups):
    response={}
    for side,s in groups.items():
        response[side]={}
        for name,mask in s.items():
            pixels=img[mask]*255.
            if len(pixels)<4:
                continue
            mid=np.median(pixels,axis=0)
            response[side][name]=dict(mid=mid,y=mid@np.array([.25,.67,.08]),
                              count=len(pixels),range=np.percentile(pixels.mean(1),[5,95]))
    return response


def source_fit(view,folder,current,opts):
    rays=np.load(folder/'returns.npy')
    photo=view['rgb'].astype('f')/255.
    observed=cv.cvtColor(photo,cv.COLOR_RGB2GRAY)
    calculated=cv.cvtColor(current,cv.COLOR_RGB2GRAY)
    y,x=rays[:,2].astype(int),rays[:,1].astype(int)
    glow=blur(observed-calculated,1.23)
    narrow=blur(observed,.62)-blur(observed,2.35)
    # Use only the visible corneal aperture, beyond the tear film and lid shadows.
    inside=cv.erode((masks(view)['eyes']>.71).astype('uint8'),np.ones((6,6),np.uint8))
    excess=np.clip(glow*.54+narrow*.81-.008,0.,.21)*inside
    settings=cluster(rays,excess[y,x]**1.42,opts['max_cards'],opts['panel_distance_m'],opts['angular_radius'])
    panels=[]
    for i,spot in enumerate(settings):
        # Thin highlights and a broader window for diffuse room reflections.
        relative=np.sqrt(spot['weighted_fraction']/max(.01,settings[0]['weighted_fraction']))
        size=np.array(spot['size'])*opts['area_scale']
        panes=[2,2] if i==0 else [2,1] if i%2 else [1,2]
        gap=.084+.032*(i%3)
        power=opts['radiance']*(.51+.49*relative)
        panels.append(dict(location=spot['position'],size=size,panes=panes,mullion=gap,
                     color=[.967,1.,.901] if i%2 else [1.,.965,.886],radiance=power))
    return settings,panels


def proposal(parent,folder,cfg,view):
    """Refract rays from measured pupil pixels, reflect at the fitted corneal surface and recover angular glints and warm scleral colour."""
    opt=read(ROOT/'configs/optical.json')['reflections']
    if not (folder/'returns.npy').is_file():
        blender('reflection-rays','trace_reflection',folder,file=parent/'portrait.blend',log=folder/'rays.log')
    groups=patches(view)
    photo=view['rgb'].astype('f')/255.
    current=load_rgb(parent/'matched.png',photo.shape[1::-1])
    reference=summary(photo,groups)
    initial=summary(current,groups)
    illumination,lights=source_fit(view,folder,current,opt)
    if 'optical_scene' not in cfg:
        from .ocular_fit import return_path
        return_path(parent,folder,cfg,view)
    ocular=cfg['optical_scene']
    for card in ocular['cards']:
        card['radiance']*=opt['keep']
    ocular['cards'].extend(lights)
    ocular['cornea_roughness']=opt['roughness']
    ocular['through_lens']=True
    gamma=cfg['camera']['gamma']
    scalars=[]
    colors={}
    for side in groups:
        for name in ['sclera','iris']:
            if name not in reference[side] or name not in initial[side]:
                continue
            goal=reference[side][name]
            baseline=initial[side][name]
            value=gain(goal['y'],baseline['y'],gamma,opt['max_gain'])
            if name=='sclera':
                scalars.append(value)
            else:
                prior=ocular.setdefault('iris_gain',{}).get(side,1.)
                ocular['iris_gain'][side]=prior*np.clip(value**.59,.79,1.28)
            tone=(goal['mid']+6.)/(baseline['mid']+6.)
            tint=np.clip((tone/np.mean(tone))**.74,.66,1.41)
            colors[name.capitalize()+'.'+side]=tint
    ocular['color_gain']=colors
    if scalars:
        cfg['eyes']['sclera']*=np.mean(scalars)
    cfg.update(quality=opt['samples'])
    return dict(reference=reference,initial=initial,fit=illumination,lamps=lights,settings=opt,gains=colors,
                magnification=scalars,explanation='The directions estimate dominant angular peaks of reflected light. The emitters are generated window shapes.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    p=view['rgb'].astype('f')/255.
    truth=reflections(p,view)
    old=reflections(load_rgb(parent/'matched.png',p.shape[1::-1]),view)
    current=load_rgb(folder/'matched.png',p.shape[1::-1])
    new=reflections(current,view)
    a,b=distance(old,truth),distance(new,truth)
    expected=before['regions']['eyes']
    value=after['regions']['eyes']
    ca=abs(expected['luma_render']-expected['luma_photo'])
    cb=abs(value['luma_render']-value['luma_photo'])
    return b+cb*.45<a+ca*.45,dict(error=[a,b],lightness_error=[ca,cb],actual=summary(current,patches(view)),
                              reference=truth,observed=new)
