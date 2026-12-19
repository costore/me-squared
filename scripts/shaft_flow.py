"""Fit frontal buzz-cut direction and taper against oriented image statistics."""
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/shaft-flow.json')
WORK=CP/'feedback'


class WeakFlow(ValueError):
    pass


def lines(y,w,px,opt=OPT):
    """Doubled-angle line orientation using gradients of a masked Gaussian quotient."""
    from scipy.ndimage import gaussian_filter
    from .gloss import mean
    sigma=opt['turn_sigma']*px
    smooth=lambda img,order:gaussian_filter(np.asarray(img,'f'),sigma,order=order,mode='reflect')
    mass=smooth(w,0)
    value=smooth(y*w,0)/np.maximum(.002,mass)
    def derivative(order):
        return (smooth(y*w,order)-value*smooth(w,order))/np.maximum(.068,mass)
    dx=derivative((0,1))
    dy=derivative((1,0))
    gram=np.stack([dy**2-dx**2,-2.*dx*dy,dx**2+dy**2],-1)
    field=mean(gram,w*mass,opt['segment_px']*px)
    gradient=np.maximum(field[:,:,2],0.)
    normalized=field[:,:,:2]/np.maximum(1.e-6,gradient[:,:,None])
    return np.dstack([normalized,np.sqrt(gradient)]).astype('f')


def rotation(current,desired,limit):
    u,v,w=current.T
    x,y,z=desired.T
    angle=.5*np.arctan2(u*y-v*x,u*x+v*y)
    evidence=np.clip(np.hypot(u,v)*np.hypot(x,y)*1.53,0.,1.)
    strength=np.sqrt(evidence)*np.clip(np.minimum(w,z)/.022,0.,1.)
    return np.clip(angle,-limit,limit)*strength


def motion(p,r,ray,active,theta,mode,opt=OPT):
    if len(mode)!=3 or not np.isfinite(mode).all() or np.any((np.asarray(mode)<0.)|(np.asarray(mode)>1.)):
        raise ValueError('Invalid hair correction')
    turn,bend,width=mode
    axis=ray/np.maximum(np.linalg.norm(ray,axis=1),1.e-7)[:,None]
    angle=-active*turn*theta
    u=np.linspace(0.,1.,p.shape[1])[None,:,None]
    old=p-p[:,:1]
    q=old+(bend*active[:,None,None])*(u*old[:,[-1]]-old)
    cos=np.cos(angle)[:,None,None]
    sin=np.sin(angle)[:,None,None]
    normal=axis[:,None]
    a=q*cos+np.cross(normal,q)*sin+(1.-cos)*np.sum(q*normal,axis=2,keepdims=True)*normal
    out=p[:,:1]+a
    bias=np.clip((r.max(1)-.037)/.024,-.87,1.)
    taper=1.-(active*width)[:,None]*(.032+.129*bias[:,None]+.044*u[0,:,0])
    radii=np.minimum(np.maximum(opt['radius_mm'],r),r*taper)
    use=active>0.
    return np.where(use[:,None,None],out,p).astype('f'),np.where(use[:,None],radii,r).astype('f')


def qualified(a,b,opt=OPT):
    return bool(all(b[k]<a[k]*opt['guard'][k] for k in ['fit','held','orientation','texture','coverage']))


def variant(p,r,source,choice):
    ids=source['ids']
    if (choice<0 or choice>=len(source['points']) or len(ids)!=len(np.unique(ids)) or
             not len(ids) or np.min(ids)<0 or np.max(ids)>=len(p)):
        raise ValueError('Invalid set of measured scalp fibres')
    q=p.copy()
    rad=r.copy()
    q[ids]=source['points'][choice]
    rad[ids]=source['radii'][choice]
    return q,rad


def score(photo,current,w,held,px):
    from .gloss import mean
    terms=[]
    for use in [~held,held]:
        weight=w*use
        def descriptor(img):
            structure=lines(img,weight,px)
            tone=mean(img,weight,4.21*px)
            gradient=structure[:,:,2]
            high=img-mean(img,weight,.86*px)
            fluctuation=np.sqrt(mean(high**2,weight,4.54*px)+1.e-5)
            return structure[:,:,:2],tone,np.stack([gradient,fluctuation],2)
        u,v,a=descriptor(photo)
        x,y,b=descriptor(current)
        average=lambda f:np.average(f,weights=weight)
        coverage=average(abs(v-y))
        texture=average(abs(a-b).mean(2))
        confidence=np.clip(a[:,:,0]/.05,.0,1.)
        orientation=average(confidence*np.linalg.norm(u-x,axis=2))
        intensity=average(np.abs(photo-current))
        loss=.27*intensity+.48*coverage+1.51*texture+.083*orientation
        terms.append(dict(loss=loss,coverage=coverage,texture=texture,orientation=orientation,intensity=intensity))
    return dict(fit=terms[0]['loss'],held=terms[1]['loss'],
                **{k:.75*terms[0][k]+.25*terms[1][k] for k in terms[0] if k!='loss'})


def support(view,opt=OPT):
    from .regions import smooth
    from .whisker_field import boundaries
    px=view['row']['face_width_px']/710.
    width,top,bottom=px*np.asarray(opt['margin_px'])
    line=np.asarray(view['ann']['hairline'])
    mid=np.mean(line[[0,-1],0])
    y0=line[:,1].min()
    l,t=np.maximum(0,np.floor([mid-width,y0-top]).astype(int))
    r,b=np.minimum(view['rgb'].shape[1::-1],np.ceil([mid+width,y0+bottom]).astype(int))
    y,x=np.mgrid[t:b,l:r]
    edge=boundaries(line,x)-y
    cap=view['seg'][t:b,l:r]==1
    if cap.sum()<3200:
        raise WeakFlow('No confident frontal hair mask')
    keep=smooth((edge+13.*px)/(14.*px))*smooth((width-abs(x-mid))/(49.*px))
    keep*=smooth(np.minimum(y-t,b-y-1)/(15.*px))
    keep*=cap
    d=round(opt['tile']*px)
    held=(x//d+2*(y//d))%5==1
    return [int(k) for k in (l,t,r,b)],keep.astype('f'),held,px


def inputs(view,opt=OPT):
    from .transport import LUMA
    rect,w,test,px=support(view,opt)
    x,y,r,b=rect
    area=np.s_[y:b,x:r]
    return view['rgb'][area].astype('f')@LUMA/255.,w,test,px,area,rect


def create(parent,folder,view,opt=OPT):
    from .feedback import load_rgb
    from .coverage import read_hair
    from .anchor import Contact,seat
    from .camera import Camera
    from .regions import smooth
    from .raster import sample
    from .transport import LUMA
    from .gloss import mean
    from .generate_textures import png
    cfg=read(parent/'params.json')
    goal,w,test,px,area,rect=inputs(view,opt)
    base=load_rgb(parent/'matched.png',view['rgb'].shape[1::-1])[area]@LUMA
    training=w*(~test)
    reference=lines(goal,training,px)
    initial=lines(base,training,px)
    p,r=read_hair(parent,'scalp')
    camera=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    q=camera.project(p)-np.float32(rect[:2])+np.float32(opt['center_offset_px'])
    coords=q.mean(1)
    h,width=goal.shape
    inside=np.all((coords>2.)&(coords<np.float32([width-3,h-3])),1)
    ids=np.flatnonzero(inside)
    visibility=sample(w,coords[ids])
    ids=ids[visibility>.075]
    if len(ids)<510:
        raise WeakFlow('Too few projected shafts')
    contact=Contact.surface(CP/cfg['material']['bake_dir'])
    normal=contact.distance(p[ids,0])[1]
    rays=camera.origin-p[ids,0]
    facing=np.sum(normal*rays,axis=1)/np.linalg.norm(rays,axis=1)
    active=sample(w,coords[ids])*smooth((facing+.105)/.26)
    select=active>.01
    ids,active,rays=ids[select],active[select],rays[select]
    xy=coords[ids]
    angle=rotation(sample(initial,xy),sample(reference,xy),opt['limit_rad'])
    limits=read(ROOT/'configs/anchor.json')
    out=[]
    radius=[]
    proof=[]
    for i,mode in enumerate(opt['options']):
        if not i:
            out.append(p[ids]);radius.append(r[ids]);proof.append(dict(control=True))
            continue
        trial,taper=motion(p[ids],r[ids],rays,active,angle,mode,opt)
        # A rotation can move a tip below the surface. Only resolve physical violations.
        gap,_=contact.distance(trial[:,[0,-1]])
        fix=(gap[:,0]>0.)|(gap[:,1]<.012)
        if fix.any():
            trial[fix],_=seat(trial[fix],contact,*limits['scalp'],limits['repeat']+7)
        from .anchor import stats
        status=stats(contact.distance(trial[:,[0,-1]])[0])
        root_change=np.linalg.norm(p[ids,0]-trial[:,0],axis=1)
        if status['unattached'] or status['submerged_tips'] or root_change.max()>.168:
            raise WeakFlow('Unsafe frontal guide displacement')
        out.append(trial)
        radius.append(taper)
        proof.append(dict(seated=fix.sum(),after=status,max_root_mm=root_change.max(),
                max_tip_mm=np.linalg.norm(trial[:,-1]-p[ids,-1],axis=1).max()))
    folder.mkdir(parents=True,exist_ok=True)
    src=folder/'motion.npz'
    np.savez(src,ids=ids,points=np.stack(out),radii=np.stack(radius))
    for name,data in [('measured',reference),('projected',initial)]:
        png(folder/(name+'.png'),np.dstack([.5+.5*data[:,:,:2],np.clip(data[:,:,2]*7.,0.,1.)])*w[:,:,None])
    meta=dict(file=src.relative_to(CP).as_posix(),digest=digest(src),scene=digest(parent/'portrait.blend'),
              initial=len(p),active=len(ids),contact=proof,turn_deg=np.percentile(np.degrees(active*angle),[1,25,50,75,99]),
              rect=rect,options=opt)
    write(folder/'motion.json',meta)
    return meta


def control(common):
    import bpy
    from . import scene
    file=CP/common['file']
    if digest(file)!=common['digest']:
        raise ValueError('Changed scalp motion')
    with np.load(file) as source:
        data=dict(source)
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='scalp')
    g=obj.data
    n=len(g.curves)
    if n!=common['initial']:
        raise ValueError('Changed scalp after registration')
    pos=g.attributes['position'].data
    rad=g.attributes['radius'].data
    p=np.empty(len(pos)*3,'f')
    r=np.empty(len(rad),'f')
    pos.foreach_get('vector',p)
    rad.foreach_get('value',r)
    p=p.reshape(n,-1,3)
    r=r.reshape(n,-1)
    ids=data['ids']
    if (np.max(abs(p[ids]-scene.world(data['points'][0])))>1.e-7 or
            np.max(abs(r[ids]-.001*data['radii'][0]))>1.e-8):
        raise ValueError('Incompatible scalp reference')
    def pose(index):
        p[ids]=scene.world(data['points'][index])
        r[ids]=.001*data['radii'][index]
        pos.foreach_set('vector',p.ravel())
        rad.foreach_set('value',r.ravel())
        g.update_tag()
        bpy.context.view_layer.update()
        return dict(index=index,region=len(ids),mode=common['options']['options'][index])
    return pose


def measure(parent,folder,view,source,options,samples,seed,opt=OPT):
    from .optical_series import series
    from .feedback import load_rgb
    from .transport import LUMA
    target,w,test,px,area,box=inputs(view,opt)
    path=series(parent,folder,view,'shaft_flow',source,options,box,seed,samples)
    results=[]
    for i,k in enumerate(options):
        sample=load_rgb(path/f'{i:03d}.png')[area]@LUMA
        results.append(dict(index=k,**score(target,sample,w,test,px)))
    write(folder/'summary.json',results)
    return results


def capture(parent,folder,view,opt=OPT):
    record=folder/'motion.json'
    if not record.exists():
        create(parent,folder,view,opt)
    info=read(record)
    if info['scene']!=digest(parent/'portrait.blend') or info['options']!=opt:
        raise ValueError('Stale directional study')
    return measure(parent,folder/'modes',view,info,list(range(len(opt['options']))),
                   opt['samples'],opt['seed'],opt)


def proposal(parent,folder,cfg,view):
    """Use measured orientation tensors at the frontal hairline. Rotate only supported segments about their optical rays, bound calibre and curl, and verify root and tip contact against the sculpt."""
    from .lash_fit import revise
    from .coverage import read_hair
    source=WORK/read(WORK/'scleral.json')['best']
    for test in ('delta.npy','bindings.npz'):
        if digest(parent/test)!=digest(source/test):
            raise ValueError('Changed scalp geometry between captures')
    if read(source/'params.json')['hair_variant']!=cfg['hair_variant']:
        raise ValueError('Changed hair source')
    lab=folder/'fibres'
    rows=capture(source,lab,view)
    guide=read(lab/'motion.json')
    picked=min(rows[1:],key=lambda k:k['fit'])
    mode=picked['index']
    proof=measure(parent,lab/'confirm',view,guide,[0,mode],OPT['confirm_samples'],OPT['seed']+541)
    write(lab/'fit.json',dict(options=rows,selected=mode,independent=proof))
    if not qualified(*proof):
        raise WeakFlow('Orientation, coverage or detail did not reproduce on an independent exposure')
    path=CP/guide['file']
    if digest(path)!=guide['digest']:
        raise ValueError('Stale flow field')
    def move(key,p,r):
        if key!='scalp':
            return p,r,None
        with np.load(path) as data:
            q,t=variant(p,r,data,mode)
        return q,t,guide['contact'][mode]
    evidence=revise(parent,folder,cfg,move)
    cfg['native']=dict(shaft_flow=dict(source=guide,mode=mode,expected=cfg['hair_variant']))
    return dict(sweep=rows,confirmation=proof,choice=mode,settings=OPT,
             contacts=evidence['diagnostics'],supported=guide['active'],intervals_deg=guide['turn_deg'])


def install(folder,spec):
    import bpy
    from . import scene
    result=control(spec['source'])(spec['mode'])
    g=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='scalp').data
    with np.load(CP/spec['expected']/'scalp.npz') as z:
        p,r=z['positions'],z['radii']
    x=np.empty(p.size,'f')
    a=np.empty(r.size,'f')
    g.attributes['position'].data.foreach_get('vector',x)
    g.attributes['radius'].data.foreach_get('value',a)
    dx=np.max(abs(x-scene.world(p).ravel()))
    dr=np.max(abs(a-.001*r.ravel()))
    if dx>1.e-7 or dr>1.e-8:
        raise ValueError('Changed scalp outside measured correction')
    result.update(position_error_m=dx,radius_error_m=dr)
    write(folder/'hairstyle.json',result)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .transport import LUMA
    from .complexion import consistency
    view=selected()[0]
    photo,w,test,px,area,box=inputs(view)
    checks=[score(photo,load_rgb(loc/'matched.png',view['rgb'].shape[1::-1])[area]@LUMA,w,test,px)
            for loc in [parent,folder]]
    details=consistency(parent,folder,before,after,['hair','forehead','head'])
    g=OPT['guard']
    ok=(qualified(*checks) and details['dino'][1]<details['dino'][0]*g['dino']
        and details['regional'][1,0]<details['regional'][0,0]*g['scalp']
        and details['aligned'][1]>details['aligned'][0]-g['identity']
        and details['delta_e'][1,0]<details['delta_e'][0,0]+g['colour'])
    return bool(ok),dict(before=checks[0],after=checks[1],verification=read(folder/'hairstyle.json'),**details)


def main():
    from .analyze_photos import selected
    from .revision import search
    view=selected()[0]
    search('labial_light','shaft_flow','p159_flow',proposal,criterion,'front face left45 right45 left90 right90',
            '' if 'hairline' in view['ann'] else 'No scalp line registered',errors=(WeakFlow,))


if __name__=='__main__':
    main()
