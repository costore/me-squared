"""Selective stubble trimming by measured cast, body and bright filament response."""
import numpy as np
from .common import CP,ROOT,read,write,digest
OPT=read(ROOT/'configs/beard-cut.json')
WORK=CP/'feedback'


class InsufficientSupport(ValueError):
    pass


def modify(p,r,c,w,light,mode,opt=OPT):
    """Retain roots and physical length ordering. Cut to an intermediate arclength,
    then retaper, constraining any diffuse return by the original pigmentation.
    """
    ln,g,sm,base,glints=mode
    if (not .32<=ln<=1. or not .55<=g<=1.32 or not 0.<=sm<=1. or
            not 0.<=base<=.17 or not 0.<=glints<=1. or r.shape!=p.shape[:2] or
            p.shape[2]!=3 or len(w)!=len(p) or w.shape!=light.shape or c.shape!=w.shape):
        raise ValueError('Invalid proposal for beard')
    if mode==[1,1,0,0,0]:
        return p.copy(),r.copy(),c.copy()
    q,b,d=p.copy(),r.copy(),c.copy()
    u=np.flatnonzero(w>1.e-6)
    if len(u)==0:
        return q,b,d
    n=p.shape[1]
    dist=np.linalg.norm(np.diff(p[u],axis=1),axis=2)
    s=np.column_stack([np.zeros(len(u)),np.cumsum(np.maximum(dist,1.e-7),axis=1)])
    s/=s[:,-1:]
    a=1.-w[u]*(1.-ln)
    goal=s*a[:,None]
    j=np.clip((goal[:,:,None]>=s[:,None,:]).sum(2)-1,0,n-2)
    root=np.arange(len(u))[:,None]
    coef=np.clip((goal-s[root,j])/(s[root,j+1]-s[root,j]),0,1)
    v=p[u]
    out=(1.-coef[...,None])*v[root,j]+coef[...,None]*v[root,j+1]
    for _ in range(3):
        out[:,1:-1]+=.37*sm*w[u,None,None]*(out[:,2:]+out[:,:-2]-2*out[:,1:-1])
    q[u]=out
    q[:,0]=p[:,0]
    wide=r[u]*(1.+w[u,None]*(g-1.))
    b[u]=np.minimum(wide,np.maximum(r[u],opt['max_width_mm']))
    # The darker fibres may show weak scattering without turning the whole
    # moustache grey. Reserve the large change for confirmed linear glints.
    lift=base*(.35+np.sqrt(c[u]))+glints*light[u]
    d[u]=c[u]+(1.-c[u])*np.minimum(1.,lift)*w[u]
    return q,b,d


def silver(image,xy,trust,px,opt=OPT):
    """Test a coherent pale line against both flanks along each projected curve."""
    from .raster import sample
    from .regions import smooth
    axis=np.gradient(xy,axis=1)
    normal=np.stack([-axis[...,1],axis[...,0]],axis=-1)
    normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1.e-5)
    middle=np.maximum.reduce([sample(image,xy+normal*t*px) for t in [-.54,0.,.54]])
    skirt=np.maximum(*[sample(image,xy+normal*t*px) for t in [-2.25,2.25]])
    local=smooth((middle-skirt-.018)/.081)
    support=np.minimum.reduce([sample(trust,xy+normal*t*px) for t in [-2.25,0.,2.25]])
    duty=support.sum(1)
    score=(local*support).sum(1)/np.maximum(.01,duty)
    return smooth((score-.159)/.4)*(duty>xy.shape[1]*opt['training_floor'])


def discrepancy(photo,render,weights,px):
    """No fit pixels in the held-out pass, even inside the convolution kernel."""
    from .regions import blur
    w=weights.astype('f')
    if w.sum()<73. or np.any(w<0.) or not np.isfinite(w).all():
        raise InsufficientSupport('Insufficient beard support')
    def avg(t):
        return float(np.average(t,weights=w))
    def separate(x):
        def low(k):
            return blur(w*x,px*k)/np.maximum(1.e-6,blur(w,px*k))
        return low(4.1),x-low(1.04),x-low(2.73)
    a,b=separate(photo),separate(render)
    shade=avg(abs(a[0]-b[0]))
    detail=.64*avg(abs(a[1]-b[1]))+.36*avg(abs(a[2]-b[2]))
    def amplitude(t):
        return np.sqrt(avg(t*t))
    # Match dark whiskers and reflected hairs separately, including the
    # number of visible pale strokes. A uniformly blurred beard incurs loss.
    texture=sum(abs(amplitude(np.maximum(0.,s*a[j]-.012))-
                    amplitude(np.maximum(0.,s*b[j]-.012))) for j in [1,2] for s in [-1.,1.])*.5
    tone=avg(abs(photo-render))
    loss=1.22*shade+1.49*detail+tone+1.08*texture
    return dict(loss=loss,detail=detail,texture=texture,shade=shade,tone=tone)


def pick(rows):
    return min(range(len(rows)),key=lambda i:rows[i]['fit']['loss'])


def better(a,b,g=OPT['gate']):
    return bool(all(b[k]['loss']<a[k]['loss']*g[k] for k in ['fit','held']) and all(
        b['held'][q]<=a['held'][q]*g[q]+1.e-5 for q in ['shade','texture','detail']))


def domain(view,opt=OPT):
    from .regions import smooth
    from .whisker_field import boundaries
    ann=view['ann']
    px=view['row']['face_width_px']/710.
    h,w=view['rgb'].shape[:2]
    mouth=np.asarray(ann['lip_lower'])
    mid=.5*(mouth[0,0]+mouth[-1,0])
    lip=mouth[:,1].max()
    top=max(ann['alar'],key=lambda p:p[1])[1]
    rect=[max(0,int(mid-250*px)),max(0,int(top-41*px)),min(w,int(mid+250*px)),min(h,int(lip+261*px))]
    a,b,r,t=rect
    y,x=np.ogrid[b:t,a:r]
    u=(x-mid)/px
    corner=abs(u)
    under=(y-lip)/px
    upper=(boundaries(ann['lip_upper'],x)-y)/px
    lower=(y-boundaries(ann['lip_lower'],x))/px
    roots=(y-boundaries(ann['alar'],x))/px
    body=smooth((roots-1.-np.maximum(0.,corner-78.)*.304)/8.5)*smooth((221.-corner)/24.)
    body*=smooth((upper+74.*smooth((corner-128.)/33.)-3.)/7.)
    wings=smooth((corner-63.)/39.)
    patch=smooth((lower-4.)/9.)*smooth((under+26.)/25.)*smooth((99.-abs(u))*1./28.)
    patch*=smooth((89.-under)/32.)
    chin=smooth((under-71.)/28.)*smooth((225.-under)/27.)*smooth((186.-abs(u))/42.)
    fields=dict(center=body*(1.-wings),wing_R=body*wings*(u<0),wing_L=body*wings*(u>0),
                patch=patch,chin=chin)
    total=np.maximum(1.,sum(fields.values()))
    cell=max(5,round(opt['tile']*px))
    held=(((x-a)//cell)+3*((y-b)//cell))%5==2
    return rect,{k:(v/total).astype('f') for k,v in fields.items()},held,px


def clearance(p,surface,active,floor):
    out=p.copy()
    ids=np.flatnonzero(active)
    moved=set()
    if len(ids)==0:
        return out,dict(fixed=0,active=0)
    t=np.linspace(0.,1.,p.shape[1])[None,:,None]
    for _ in range(4):
        depth,n=surface.distance(out[ids,-1])
        where=np.flatnonzero(depth<floor-.0001)
        if not len(where):
            break
        keys=ids[where]
        moved.update(map(int,keys))
        out[keys]+=t*(n[where]*(floor-depth[where])[:,None])[:,None]
    depth=surface.distance(out[ids,-1])[0]
    if depth.min()<floor-.002:
        raise InsufficientSupport('Cannot put the cut end safely above the skin')
    return out,dict(fixed=len(moved),active=len(ids),minimum_mm=depth.min())


def context(src,view,opt=OPT):
    from .anchor import Contact
    from .whorl_fit import data
    from .raster import sample
    from .camera import Camera
    from .transport import LUMA
    p,r,c=data(src)
    if c.shape!=(len(p),) or not np.isfinite(c).all():
        raise InsufficientSupport('Inconsistent beard pigments')
    surface=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    rect,fields,held,px=domain(view,opt)
    a,b,x,y=rect
    roi=view['rgb'][b:y,a:x].astype('f')/255.@LUMA
    xy=cam.project(p.reshape(-1,3)).reshape(*p.shape[:2],2)+np.asarray(opt['offset_px'])-rect[:2]
    visible=p[:,0,2]>25.
    weights=np.stack([np.mean(sample(v,xy[:,:6]),1)*visible for v in fields.values()])
    weights[:,weights.sum(0)<.019]=0.
    weights/=np.maximum(weights.sum(0),1.)
    if np.count_nonzero(weights.sum(0)>.44)<162:
        raise InsufficientSupport('Very few hairs observed')
    pale=silver(roi,xy,(~held).astype('f'),px,opt)
    valid=weights.sum(0)>.3
    if (pale[valid]>.01).mean()>opt['max_evidence_fraction']:
        pale=np.clip(pale-np.quantile(pale[valid],1.-opt['max_evidence_fraction']),0.,1.)
    return dict(p=p,r=r,c=c,weights=weights,surface=surface,rect=rect,labels=list(fields),light=pale)


def compose(ctx,indices,opt=OPT):
    p,r,c=ctx['p'],ctx['r'],ctx['c']
    active=np.zeros(len(p),'f')
    out,wide,colour=p.copy(),r.copy(),c.copy()
    for i,number in enumerate(indices):
        if not number:
            continue
        w=ctx['weights'][i]
        pos,b,d=modify(p,r,c,w,ctx['light'],opt['probes'][number],opt)
        out+=pos-p
        wide+=b-r
        colour+=d-c
        active+=w
    out,stats=clearance(out,ctx['surface'],active>1.e-6,opt['tip_floor_mm'])
    if (not np.array_equal(out[:,0],p[:,0]) or not np.isfinite(out).all() or
            np.any(wide<=0.) or np.any((colour<-.00001)|(colour>1.00001))):
        raise InsufficientSupport('Damaged root, filament colour or width')
    stats.update(visible=int(np.sum((ctx['light']>.01)&(active>0))),
         roots=len(out),controls=indices,max_radius_mm=wide.max(),
         affected=[int((w>.32).sum()) for w in ctx['weights']])
    return out,wide,np.clip(colour,0,1),stats


def record(src,lab,ctx,indices,opt=OPT):
    lab.mkdir(exist_ok=True,parents=True)
    file=lab/('cut_'+'_'.join(map(str,indices))+'.npz')
    p,r,c,meta=compose(ctx,indices,opt)
    if not file.is_file():
        tmp=file.with_suffix('.partial.npz')
        np.savez_compressed(tmp,p=p.astype('f'),r=r.astype('f'),c=c.astype('f'))
        tmp.replace(file)
    with np.load(file) as z:
        for k,val in [('p',p),('r',r),('c',c)]:
            if not np.array_equal(z[k],val.astype('f')):
                raise ValueError('Inconsistent calibrated strands')
    return dict(file=str(file.relative_to(CP)),sha=digest(file),info=meta)


def control(data):
    import bpy
    from . import scene
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='beard')
    geom=obj.data
    curves=len(geom.curves)
    at=geom.attributes
    def active():
        def get(attr,name,k):
            a=at[attr].data
            y=np.empty(len(a)*k,dtype='f')
            a.foreach_get(name,y)
            return y
        p=get('position','vector',3).reshape(curves,-1,3)@scene.BASIS*1000.
        r=get('radius','value',1).reshape(curves,-1)*1000.
        c=get('Filament pigment','value',1)
        return p,r,c
    a,b,h=active()
    def edit(step):
        path=CP/step['file']
        if digest(path)!=step['sha']:
            raise ValueError('Changed beard')
        with np.load(path) as z:
            p,r,c=z['p'],z['r'],z['c']
        if (p.shape!=a.shape or r.shape!=b.shape or c.shape!=h.shape or
                abs(a[:,0]-p[:,0]).max()>.00021 or not np.isfinite(p).all() or
                np.max(r)>.099 or np.any(r<=0.) or not np.isfinite(c).all()):
            raise ValueError('Mismatched Blender fibres')
        if not any(step['info']['controls']) and max(abs(p-a).max(),abs(r-b).max(),abs(c-h).max())>.00022:
            raise ValueError('Calibration does not reproduce original beard')
        at['position'].data.foreach_set('vector',np.ascontiguousarray(scene.world(p),'f').ravel())
        at['radius'].data.foreach_set('value',np.ascontiguousarray(r*.001,'f').ravel())
        at['Filament pigment'].data.foreach_set('value',np.ascontiguousarray(c,'f'))
        geom.update_tag()
        bpy.context.view_layer.update()
        u,v,t=active()
        err=float(np.max(abs(u-p)))
        if err>.0002 or np.max(abs(r-v))>.00001 or np.max(abs(t-c))>.00001:
            raise ValueError('Blender lost the brush attributes')
        return dict(error_mm=err,sha=step['sha'],root_error_mm=float(np.max(abs(u[:,0]-a[:,0]))),
                    roots=len(p),colors=len(c))
    return edit


def scoring(view,opt=OPT):
    from .feedback import load_rgb
    from .transport import LUMA
    rect,fields,held,px=domain(view,opt)
    a,b,x,y=rect
    roi=view['rgb'][b:y,a:x].astype('f')/255.@LUMA
    def judge(path):
        img=load_rgb(path,view['rgb'].shape[1::-1])[b:y,a:x]@LUMA
        return {key:{k:discrepancy(roi,img,w*m,px) for k,m in [('fit',~held),('held',held)]}
                for key,w in dict(fields,total=sum(fields.values())).items()}
    return judge


def collect(src,lab,view,steps,seed,samples,opt=OPT):
    from .optical_series import series
    rect=domain(view,opt)[0]
    probe=series(src,lab,view,'beard_cut',{},steps,rect,seed,samples)
    judge=scoring(view,opt)
    rows=[]
    for i in range(len(steps)):
        rows.append(judge(probe/f'{i:03d}.png'))
        print('Beard response',i,*[round(r['fit']['loss'],5) for r in rows[-1].values()],flush=True)
    return rows


def capture(src,lab,view,opt=OPT):
    ctx=context(src,view,opt)
    labels=ctx['labels']
    def make(indices):
        return record(src,lab/'options',ctx,indices,opt)
    trial=[make([i]*len(labels)) for i in range(len(opt['probes']))]
    table=collect(src,lab/'chart',view,trial,opt['seed'],opt['probe_samples'],opt)
    choice=[pick([r[key] for r in table]) for key in labels]
    selected=make(choice)
    pair=collect(src,lab/'test',view,[trial[0],selected],opt['seed']+1,opt['pair_samples'],opt)
    ab=[r['total'] for r in pair]
    ok=better(*ab,g=opt['gate'])
    row=dict(choices=dict(zip(labels,choice)),selected=selected,pass_held=ok,
             test=pair,chart=table,settings=opt)
    write(lab/'fit.json',row)
    return row


def persist(folder,cfg,step):
    """Keep the serialized groom and optical record in agreement with the Blender edit."""
    import shutil
    path=CP/step['file']
    if digest(path)!=step['sha']:
        raise ValueError('Beard exposure not verified')
    with np.load(path) as z:
        p,r,c=z['p'],z['r'],z['c']
    dest=folder/'strands'
    dest.mkdir(exist_ok=True)
    base=CP/cfg.get('hair_variant','07_groom')
    groups=read(base/'groom.json')
    for key in groups:
        if key!='beard':
            shutil.copyfile(base/(key+'.npz'),dest/(key+'.npz'))
    groups['beard']=dict(count=len(p),mean_radius_mm=r[:,0].mean(),
        length_mm=np.mean(np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)))
    np.savez(dest/'beard.npz',positions=p,radii=r)
    write(dest/'groom.json',groups)
    with np.load(folder/'bindings.npz') as z:
        bindings=dict(z)
    bindings['beard']=np.zeros_like(p[:,0])
    np.savez(folder/'bindings.npz',**bindings)
    cfg['hair_variant']=str(dest.relative_to(CP))
    cfg['groom'].update(beard_radius=1.,beard_length=1.)
    colours=dest/'tone.npy'
    np.save(colours,c)
    cfg['optical_scene']['filament']['beard'].update(file=str(colours.relative_to(CP)),sha=digest(colours))


def proposal(parent,folder,cfg,view):
    """Fit the five regions of the moustache and beard separately. Preserve each
    existing root, independently test the signed light and dark fibre response on
    other pixels and another Cycles seed. No change to skin colour or shadow maps.
    """
    lab=folder/'optical'
    result=capture(parent,lab,view)
    entry=result['selected']
    persist(folder,cfg,entry)
    cfg.update(native=dict(beard_cut=entry),quality=OPT['samples'])
    return dict(choices=result['choices'],pass_held=result['pass_held'],calibration=digest(lab/'fit.json'),status=entry['info'])


def install(folder,spec):
    write(folder/'whiskers.json',control({})(spec))


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .analyze_photos import selected
    judge=scoring(selected()[0])
    a,b=[judge(x/'matched.png') for x in [parent,folder]]
    control=read(folder/'whiskers.json')
    stats=consistency(parent,folder,before,after,['beard','lips','skin','head'])
    g=OPT['gate']
    holdout=read(folder/'optical/fit.json')['pass_held']
    ok=(holdout and better(a['total'],b['total']) and
        control['sha']==read(folder/'params.json')['native']['beard_cut']['sha'] and
        control['root_error_mm']<.00017 and
        stats['dino'][1]<stats['dino'][0]*g['dino'] and
        stats['aligned'][1]>stats['aligned'][0]-g['aligned'] and
        stats['regional'][1,0]<stats['regional'][0,0]*g['beard'] and
        stats['delta_e'][1,0]<stats['delta_e'][0,0]+g['delta'])
    return bool(ok),dict(before=a,after=b,pass_held=holdout,control=control,**stats)


def main():
    from .revision import search
    from .analyze_photos import selected
    ann=selected()[0]['ann']
    src=WORK/read(WORK/'alar_edge.json')['best']
    cfg=read(src/'params.json')
    valid=all(ann.get(k) for k in ['lip_lower','lip_upper','alar']) and bool(
        cfg.get('optical_scene',{}).get('filament',{}).get('beard'))
    search('alar_edge','beard_cut','p161_stubble',proposal,criterion,
           'front face bare_face left45 right45 left90 right90',
           '' if valid else 'Missing beard measurements',errors=(InsufficientSupport,))


if __name__=='__main__':
    main()
