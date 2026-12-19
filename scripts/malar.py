"""Regularize the derivative of the measured silhouette displacement near its support edge."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from .cheek_silhouette import WORK,UncertainEdge

OPT=read(ROOT/'configs/malar.json')


def ease(x):
    t=np.clip(x,0.,1.)
    return t**3*(10.-15.*t+6.*t**2)


def split(n,px):
    return np.arange(n)//int(max(4,10*px))%5==2


def derivatives(v,px,span):
    segment=v[:span]
    a=np.diff(segment)*px
    b=np.diff(a)*px
    return dict(slope=np.max(abs(a)),acceleration=np.max(abs(b)),roughness=np.sum(b*b)/px)


def fit(obs,px,opt=OPT['filter']):
    """Robust curvature-penalized continuation of one observed cheek. No identity smoothing."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    y=np.asarray(obs['y'],'d')
    prior=np.asarray(obs['offset'],'d')
    target=(np.asarray(obs['goal'])-obs['start'])*px
    w=np.asarray(obs['confidence'])*(~split(len(y),px))
    prefix=round(opt['taper_before_px']*px)
    tail=round(opt['taper_after_px']*px)
    axis=np.arange(-prefix,len(y))
    region=(axis>=0)&(axis<tail)
    if w[:tail].sum()<.1*tail or (np.diff(y)!=1.).any():
        raise UncertainEdge('Insufficient observations of cheek margin')
    original=np.r_[np.zeros(prefix),prior]
    points=np.r_[np.zeros(prefix),target]
    evidence=np.r_[np.zeros(prefix),w]
    width=opt['first_prior_px']*px
    prior_weight=ease(axis/width)*.18
    prior_weight[:prefix]=.134
    prior_weight[:max(3,round(12.*px))]=24.
    blend=ease((tail-axis)/(tail*.49))*ease((axis+prefix)/(prefix*.52))
    n=len(points)
    reg=sparse.diags([1,-2,1],[0,1,2],shape=(n-2,n))
    roughness=(reg.T@reg).tocsr()
    window=prefix+round(opt['upper_zone_px']*px)
    base=derivatives(original,px,window)
    def option(radius):
        data=original.copy()
        regular=roughness*(radius*px/2.27)**4
        for _ in range(6):
            weight=evidence/np.hypot(1.,(data-points)/(.92*px))
            lhs=regular+sparse.diags(weight+prior_weight+1.e-8)
            data=spsolve(lhs,weight*points+prior_weight*original)
        field=original+(data-original)*blend
        info=derivatives(field,px,window)
        error=np.average(np.abs(field[region]-points[region]),weights=evidence[region])
        def excess(name):
            return max(0.,info[name]/opt['limit_'+name]-1.)
        loss=error/px+opt['smoothness']*(info['roughness']/.002+6.*excess('slope')**2+2.*excess('acceleration')**2)
        return field,dict(scale=radius,train_px=error,cost=loss,**info)
    options=[option(r) for r in opt['choices_px']]
    chosen,metrics=min(options,key=lambda e:e[1]['cost'])
    return dict(side=obs['side'],y=y[0]+axis,field=chosen,original=original,new=metrics,old=base,
                trials=[e[1] for e in options],px=px)


def correct(points,cam,fields,opt=OPT['filter']):
    from .cheek_silhouette import ease as old_ease
    p=np.asarray(points,'d')
    out=np.zeros_like(p)
    x,y,z=p.T
    for f in fields:
        side=f['side']
        k=(side*x>43.)&(z>4.)&(z<91.)&(y<opt['protect_eye_mm'])&(y>-78.)
        if not np.any(k):
            continue
        a=p[k]
        t=cam.project(a)[:,1]
        def offset(key):
            return np.clip(np.interp(t,f['y'],f[key],left=0.,right=0.),-5.3,5.3)
        # Preserve the original weight across the depth and width of the cheek.
        support=old_ease((side*a[:,0]-43.)/19.)*old_ease((a[:,2]-4.)/28.)*old_ease((91.-a[:,2])/21.)
        guard=ease((opt['protect_eye_mm']-a[:,1])/opt['transition_mm'])
        diff=guard*offset('field')-(a[:,1]<23.)*offset('original')
        scale=opt['fraction']*cam.depth(a)/cam.f
        out[k]=np.outer(side*support*diff*scale,cam.r[0])
    return out


def relieved(before,after,opt=OPT['verification']):
    return (after['normal']<max(opt['remaining'],before['normal']*opt['ridge_ratio'])
        and after['total']<before['total']*opt['agreement']
        and after['shade']<max(opt['depth_loss'],before['shade']*opt['shade_ratio'])
        and after['correspondence']<opt['target_side_px'])


def residual(original,edited,side,opt=OPT):
    """Track both the located defect and the entire neighbouring normal field."""
    from .profile_layers import band
    from scipy.ndimage import gaussian_filter1d
    rows=opt['rows']
    x,r=opt['columns']
    if side=='right90':
        x,r=original.shape[1]-r,original.shape[1]-x
    diff=(edited-original).astype('d')
    channel=diff[:,:,2] if diff.ndim==3 else diff
    b=band(channel,rows,[x,r],opt['separation'])
    scan=channel[:,x:r].mean(1)
    a,c=rows
    d=round(opt['separation']*2.25)
    whole=gaussian_filter1d(scan,2.5,mode='nearest')
    local=whole[a-d:c+d]
    return dict(center=abs(b['trough']),peak=np.max(abs(local)),mse=np.mean(local**2),
             rapid=np.max(abs(np.diff(local))),at=int(a-d+np.argmax(abs(local))))


def surface_data(parent,folder,view,opt=OPT):
    from .camera import Camera
    from .generate_textures import load_level
    from .bake import check_normals
    stage=read(WORK/'cheek_silhouette.json')
    base,source=[WORK/stage[k] for k in ('initial','best')]
    if source==base or digest(source/'delta.npy')!=digest(parent/'delta.npy'):
        raise UncertainEdge('No identified lateral transition')
    profile=read(source/'boundary.json')
    if profile['parent']!=base.name or profile['source']!=digest(base/'portrait.blend'):
        raise ValueError('Incompatible silhouette history')
    rest,_,cells,_=load_level(0,1)
    original=rest+np.load(base/'delta.npy')
    old=rest+np.load(source/'delta.npy')
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    px=view['row']['face_width_px']/710.
    fields=[fit(row,px,opt['filter']) for row in profile['profiles']]
    motion=correct(original,cam,fields,opt['filter'])
    peak=np.linalg.norm(motion,axis=1).max()
    target=(old+motion).astype('f')
    if peak>opt['filter']['effect_limit_mm'] or check_normals(old,target,cells):
        raise UncertainEdge('Excessive local motion in cheek continuation')
    write(folder/'field.json',dict(initial=base.name,measured=source.name,records=fields,
                                   peak_mm=peak,original=digest(source/'boundary.json')))
    return fields,cam,rest,target


def rebake(parent,folder,cfg,view,opt=OPT):
    from .registered_variant import apply
    from .transfer_relief import verify
    from .anchor import Contact,seat
    from .lash_fit import revise
    fields,cam,base,target=surface_data(parent,folder,view,opt)
    previous=CP/cfg['material']['bake_dir']
    audit=apply(parent,folder,cfg,base,target)
    new=CP/cfg['material']['bake_dir']
    retained=verify(previous,new,folder/'delta.npy')
    surface=Contact.surface(new)
    settings=read(ROOT/'configs/anchor.json')
    def shift(key,p,r):
        translation=correct(p[:,0],cam,fields,opt['filter']).astype('f')
        use=np.linalg.norm(translation,axis=1)>1.e-6
        if not use.any():
            return p,r,None
        if key not in ('beard','vellus','scalp'):
            raise UncertainEdge('Unexpected influence on orbital fibres')
        guess=p[use]+translation[use,None,:]
        anchored,proof=seat(guess,surface,*settings[key],settings['repeat']+5)
        if proof['after']['unattached'] or proof['after']['submerged_tips']:
            raise UncertainEdge('Failed follicle seating on '+key)
        proof.update(transported=int(use.sum()),motion_mm=np.linalg.norm(anchored-p[use],axis=2).max())
        p[use]=anchored
        return p,r,proof
    hair=revise(parent,folder,cfg,shift)
    evidence=dict(registration=audit,heights=retained,follicles=hair,parent=parent.name,
                  delta=digest(folder/'delta.npy'),field=digest(folder/'field.json'),
                  material=cfg['material'],groom=cfg['groom'],hair_variant=cfg['hair_variant'])
    write(folder/'transport.json',evidence)
    return evidence


def install(folder,spec):
    import bpy
    from . import scene
    from .cheek_silhouette import install as replace
    replace(folder,spec)
    # The superior taper reaches a few sideburn roots. Follow them onto the sculpt.
    scalp=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='scalp')
    with np.load(CP/spec['strands']/'scalp.npz') as f:
        p=f['positions']
    positions=scalp.data.attributes['position'].data
    if len(positions)!=p.size//3:
        raise ValueError('Incompatible temporal strand layout')
    positions.foreach_set('vector',np.ascontiguousarray(scene.world(p),'f').ravel())
    scalp.data.update_tag()
    bpy.context.view_layer.update()
    v=read(folder/'lateral.json')
    v['fibres']['scalp']=len(p)
    write(folder/'lateral.json',v)


def proposal(parent,folder,cfg,view):
    """Refit the upper boundary of the previous silhouette field with a smooth continuation. Protect the original expression, relief and asymmetry. Check temporal hair contacts and isolated Cycles profile lighting."""
    evidence=rebake(parent,folder,cfg,view)
    spec=dict(high=cfg['material']['bake_dir'],parent=parent.name,strands=cfg['hair_variant'])
    cfg['native']=dict(malar=spec)
    return dict(transfer=evidence['registration']['change'],provenance=evidence['heights'],
                scalp=evidence['follicles']['diagnostics'],field=read(folder/'field.json')['peak_mm'],
                settings=OPT,texture_retained=digest(parent/'albedo.png')==digest(folder/'albedo.png'))


def capture(src,dest,opt=OPT):
    from .profile_layers import capture as trace
    from .production_batches import on
    import shutil
    recipe=read(ROOT/'configs/studio-search.json')
    light=next(row for row in recipe['options'] if row['name']==opt['reference'])
    file=src/'portrait.blend'
    cache=CP/'rehearsal/profile-cage'/src.name
    script=dict(**opt['probe'],light=light)
    if not dest.exists() and (cache/'layers.json').exists():
        d=read(cache/'plan.json')
        if d['model']==digest(file) and all(d[k]==v for k,v in script.items()):
            shutil.copytree(cache,dest)
    with on('CPU'):
        return trace(file,dest,script)


def compare(src,path,side):
    from .ray_map import exposure
    layers={}
    for key in ('normal','base','lambert'):
        name=side+'_'+key
        pair=[read(p/(name+'.json')) for p in (src,path)]
        if any(pair[0][k]!=pair[1][k] for k in ['box','camera_matrix','lens','device']):
            raise ValueError('Profile capture mismatch')
        a,b=[exposure(p,name) for p in (src,path)]
        if key!='normal':
            a,b=(q@np.float32([.222,.695,.083]) for q in (a,b))
        layers[key]=residual(a,b,side)
    return layers


def review(folder,source,final):
    from .generate_textures import png
    from .ray_map import exposure
    rows=[]
    for side in ('left90','right90'):
        l,r=(182,586) if side=='left90' else (438,842)
        items=[]
        for key in ('normal','lambert'):
            pair=[]
            for place in (source,final):
                a=exposure(place,side+'_'+key)[573:807,l:r]
                if key=='normal':
                    g=np.clip(.5+1.23*a[:,:,2],0.,1.)
                    img=np.stack([g,g,g],2)
                else:
                    img=np.power(np.maximum(a,0.),1./2.2)
                pair.append(img)
            items.append(np.column_stack(pair))
        rows.append(np.vstack(items))
    png(folder/'side-light.png',np.vstack(rows),16)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .cheek_silhouette import estimate
    from .mount import inspect,connected
    from .complexion import consistency
    stages=read(WORK/'cheek_silhouette.json')
    unedited=WORK/stages['initial']
    anchor=WORK/read(WORK/'shaft_density.json')['best']
    if digest(anchor/'delta.npy')!=digest(parent/'delta.npy'):
        raise ValueError('Anchor surface changed')
    a,b,c=[folder/'profiles'/k for k in ('initial','previous','corrected')]
    for obj,dest in zip([unedited,anchor,folder],[a,b,c]):
        capture(obj,dest)
    bounds=OPT['verification']
    view=selected()[0]
    def evidence(ref,loc):
        z={s:compare(a,loc,s) for s in ['left90','right90']}
        contour=estimate(ref,view)
        geometry=[v['normal'] for v in z.values()]
        return dict(profiles=z,normal=max(v['center'] for v in geometry),
             shade=max(v['lambert']['center'] for v in z.values()),
             total=max(v['peak'] for v in geometry),slope=max(v['rapid'] for v in geometry),
             correspondence=max(v['held'][0] for v in contour),
             held=[v['held'][0] for v in contour],fit=[v['fit'][0] for v in contour])
    old=evidence(parent,b)
    new=evidence(folder,c)
    review(folder,b,c)
    frame={}
    if (folder/'optics.npz').exists():
        m=inspect(folder,folder/'mount')
        objects=m['surfaces']
        frame=dict(parts=len(objects),crossings=sum(w['crossings'] for w in objects.values()),
                   minimum=min(w['min_gap_mm'] for w in objects.values()),welds=connected(m['joints']))
    clear=not frame or (frame['crossings']==0 and frame['minimum']>0 and frame['welds'])
    t=read(folder/'transport.json')
    legal=t['heights']['heights_exact'] and all(not r['after']['unattached'] and
            not r['after']['submerged_tips'] for r in t['follicles']['diagnostics'].values())
    m=consistency(parent,folder,before,after,['head','skin','cheek_left','cheek_right'])
    ok=(relieved(old,new) and clear and legal and new['slope']<old['slope'] and
        m['dino'][1]<m['dino'][0]*bounds['dino'] and m['aligned'][1]>m['aligned'][0]-bounds['identity']
        and m['delta_e'][1,1]<m['delta_e'][0,1]+bounds['skin_color']
        and np.max(m['regional'][1]/m['regional'][0])<bounds['agreement'])
    return bool(ok),dict(before=old,after=new,temple_contacts=frame,geometry=read(folder/'lateral.json'),**m)


def main():
    from .revision import search
    prior=read(WORK/'cheek_silhouette.json')
    search('gloss','malar','p156_temporal',proposal,criterion,
           'front left90 right90 left45 right45 bare_face skin',
           'Unmodified original midface' if prior['initial']==prior['best'] else '',errors=(UncertainEdge,))


if __name__=='__main__':
    main()
