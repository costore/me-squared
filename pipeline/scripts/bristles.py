"""Recover cheek and jaw stubble from the residual silhouette against a locally plain background."""
import numpy as np
from .common import ROOT,CP,read,write,digest
WORK=CP/'feedback'


def contrast(plane,d):
    """Separate the side of the cheek from the local illumination of the background."""
    exterior=np.median(plane[:,d>15.],axis=1,keepdims=True)
    skin=np.median(plane[:,d<-12.],axis=1,keepdims=True)
    level=np.where(d[None,:]>=0,exterior,skin)
    return np.clip(1.-plane/np.maximum(.028,level),-.47,.87)


def peaks(image,d,keep,px):
    """Integrate short dark shafts over the background, ignoring JPEG and matte boundaries."""
    from scipy.ndimage import map_coordinates
    if image.shape!=(len(keep),len(d)) or not np.allclose(np.diff(d),d[1]-d[0]) or px<.25:
        raise ValueError('Unknown cheek sampling')
    available=keep.astype(float)
    field=np.clip(contrast(image,d),0.,.53)*available[:,None]
    radii=np.linspace(2.,12.,21)
    x=np.broadcast_to((radii-d[0])/(d[1]-d[0]),(len(keep),len(radii)))
    records=[]
    slopes=np.arange(-.38,1.41,.094)
    for slope in slopes:
        y=np.arange(len(keep))[:,None]+slope*radii[None,:]*px
        def values(j):
            t=y+j*px
            hit=np.interp(t,np.arange(len(keep)),available,left=0.,right=0.)
            a=map_coordinates(field,[t,x],order=1,mode='constant')
            return a/np.maximum(.19,hit),hit
        mid,live=values(0.)
        lo,ml=values(-1.44)
        hi,mh=values(1.44)
        w=live*np.minimum(ml,mh)
        height=(mid-.372*(lo+hi))
        response=np.maximum(.0,height-.018)*w
        short=response[:,1:8].mean(1)
        strength=(short*.63+response[:,6:17].mean(1)*.37)*np.clip(short/.017,0.,1.)
        strength*=keep*(w[:,:9].sum(1)>5.)
        far=np.maximum(.023,.18*response.max(1,keepdims=True))
        end=np.where(response>far,radii,0.).max(1)
        records.append([strength,np.full(len(keep),slope),end])
    text=np.array(records)
    return tuple(text[np.argmax(text[:,0],axis=0),:,np.arange(len(keep))].T)


def unit(d):
    return d/np.maximum(1.e-8,np.linalg.norm(d,axis=-1,keepdims=True))


def stems(cam,root,normal,direction,reach,offset,num):
    """Lift finite 2D shaft vectors onto the actual cheek, with unobservable depth regularized."""
    if (len(root)!=len(direction) or np.min(reach)<=.0 or not np.isfinite(direction).all()
        or np.max(abs(offset))>.71 or not (4<=num<=24)):
        raise ValueError('Invalid stubble geometry')
    end=cam.project(root)+direction*reach[:,None]
    normal=unit(normal)
    initial=root-normal*.046
    thickness=cam.depth(root)
    aim=cam.unproject(end,thickness+offset)-root
    h=np.sum(aim*normal,axis=1)
    aim+=normal*np.maximum(0.,.42-h)[:,None]
    length=np.linalg.norm(aim,axis=1)
    aim=unit(aim)*np.clip(length,.54,3.13)[:,None]
    t=np.linspace(.0,1.,num)[None,:,None]
    bend=.113*normal+.038*np.cross(normal,unit(aim))
    return initial[:,None,:]+t*(root+aim-initial)[:,None,:]+4.*t*(1.-t)*bend[:,None,:]


def score(photo,image,d,keep):
    def features(a):
        q=contrast(a[keep],d)
        q=np.maximum(0.,q-.019)
        outside=q[:,(d>=2.)&(d<=12.)]
        inner=q[:,(d<-3.5)&(d>=-14.)]
        return outside,inner
    u,h=features(photo)
    v,g=features(image)
    mass=float(abs(u.mean()-v.mean()))
    profile=float(np.mean(abs(u.mean(0)-v.mean(0))))
    texture=float(np.mean(abs(u.std(0)-v.std(0))))
    patch=float(np.mean(abs(u-v)))
    face=float(np.mean(abs(h-g)))
    shadow=float(abs(h.mean()-g.mean()))
    loss=mass*.78+profile+.94*texture+.51*patch+.29*face+.73*shadow
    return dict(loss=loss,mass=mass,texture=texture,patch=patch,face=face,shadow=shadow,
                profile=profile,occupancy=[u.mean(),v.mean()],density=[u.std(),v.std()])


OPT=read(ROOT/'configs/bristles.json')


def separate(roots,previous,gap):
    """Thin excess candidates without touching a previously seated follicle."""
    from scipy.spatial import cKDTree
    if gap<=0 or roots.shape[1]!=3 or previous.shape[1]!=3:
        raise ValueError('Undefined follicle clearance')
    old=cKDTree(previous)
    candidates=cKDTree(roots)
    active=old.query(roots)[0]>=gap
    ids=[]
    for i,p in enumerate(roots):
        if active[i]:
            ids.append(i)
            active[candidates.query_ball_point(p,gap)]=False
    return np.asarray(ids,int)


def blend(p,r,c,extra,step):
    first,second,diameter,lift,tone=step
    mix=extra['blend']
    use=extra['rank']<np.where(extra['side']==-1,first,second)
    if (not .0<=first<=1. or not .0<=second<=1. or not .56<=diameter<1.33
             or not 1.<=lift<2.49 or not .46<=tone<=1.35 or np.any(mix<0.) or np.any(mix>1.)):
        raise ValueError('Unsupported edge grooming')
    thick=np.minimum(.065,r*lift)
    radii=r+(thick-r)*mix[:,None]
    paint=np.clip(c*(1.-mix*(1.-tone)),0.,1.)
    hair=np.concatenate([p,extra['positions'][use]])
    widths=np.concatenate([radii,np.minimum(.065,extra['radii'][use]*diameter)])
    colours=np.r_[paint,extra['pigment'][use]]
    return hair,widths,colours,dict(added=int(use.sum()),total=len(hair),widened=int((mix>.01).sum()),
           sides=[np.sum(use&(extra['side']==s)) for s in (-1,1)],peak_mm=widths.max())


def frame(view):
    from .cheek_silhouette import layout,curve,observe
    from .raster import sample
    from .transport import LUMA
    data=layout(view)
    photo=view['rgb'].astype('f')/255.
    for row in data:
        d=row['d']
        raw=sample(photo,row['coords'])
        edge,w=observe(raw,d)
        move=curve(edge,w,row['held'])
        x=row['x']+move*row['side']*row['scale']
        xy=row['coords'].copy()
        xy[:,:,0]+=row['side']*move[:,None]*row['scale']
        signal=sample(photo@LUMA,xy)
        strength,angles,reach=peaks(signal,d,~row['held'],row['scale'])
        row.update(x=x,coords=xy,target=signal,power=strength,reach=reach,angles=angles,weight=w)
    return data


class MissingEvidence(ValueError):
    pass


def candidates(row,surface,existing,cam,rng,opt=OPT):
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    from .cheek_silhouette import ease
    px=row['scale']
    x,y,side=row['x'],row['y'],row['side']
    fit=(~row['held']).astype(float)
    def density(z):
        return gaussian_filter1d(z*fit,11.4*px)/np.maximum(.06,gaussian_filter1d(fit,11.4*px))
    energy=row['power']
    exposure=density(energy)
    is_peak=find_peaks(energy,distance=max(1.,px*2.),height=opt['minimum_power'])[0]
    if len(is_peak)<8:
        raise MissingEvidence('No independent edge whiskers')
    pts=surface.v
    ids=np.where((pts[:,0]*side>44.)&(pts[:,2]>21.)&(pts[:,2]<88.)&(pts[:,1]<22.)&(pts[:,1]>-71.))[0]
    f=cam.project(pts[ids])
    outer=side*(f[:,0]-np.interp(f[:,1],y,x))/px
    incidence=np.sum(unit(cam.origin-pts[ids])*surface.n[ids],axis=1)
    allow=((f[:,1]>y[0]+5.*px)&(f[:,1]<y[-1]-5.*px)&(outer>-6.55)&(outer<3.85)&
           (incidence>-.27)&(incidence<.42)&(surface.n[ids,0]*side>.58))
    sites=ids[allow]
    depth=outer[allow]
    yy=f[allow,1]
    cos=incidence[allow]
    if len(sites)<90:
        raise MissingEvidence('Insufficient tangent geometry')
    # Dark tracks give the first guides. Fainter adjacent density follows local
    # signal strength. No per-shaft claims are made for masked rows or depth.
    base=np.clip((exposure-.013)/.085,.02,1.)
    quantity=min(opt['maximum_per_side']-len(is_peak),round(base.sum()*.89))
    extra=rng.choice(len(y),size=quantity,p=base/base.sum())
    request=np.r_[is_peak,extra]
    picked=np.zeros(len(request),int)
    used=np.zeros(len(yy),bool)
    direct=np.arange(len(request))<len(is_peak)
    for j,station in enumerate(request):
        yy_target=y[station]+rng.normal()*(.22 if direct[j] else .53)*px
        z=rng.uniform(-2.7,.02) if direct[j] else rng.uniform(-4.7,.41)
        focus=rng.uniform(-.115,.165)
        k=np.flatnonzero((abs(yy-yy_target)<3.8*px)&~used)
        if not len(k):
            k=np.flatnonzero(~used)
        score=((yy[k]-yy_target)/px)**2+.18*(depth[k]-z)**2+.83*(cos[k]-focus)**2
        target=k[np.argmin(score)]
        used[target]=True
        picked[j]=target
    vertices=sites[picked]
    root=pts[vertices].astype('d')
    normal=surface.n[vertices].astype('d')
    near=depth[picked]
    s=np.clip(np.interp(y[request],y[is_peak],row['angles'][is_peak]),-.21,1.16)
    slope=np.where(direct,s,rng.normal(.619,.31,len(request)))
    slope=np.clip(slope+rng.normal(0.,.081,len(request)),-.345,1.37)
    duration=np.where(direct,row['reach'][request]+rng.normal(.0,.37,len(request)),
                 np.clip(rng.normal(5.32,1.96,len(request)),1.37,10.94))
    reach=np.clip(duration-near,3.05,13.5)
    dx=(np.interp(yy[picked]+slope*reach*px,y,x)-np.interp(yy[picked],y,x))
    vec=np.c_[side+dx/(px*reach),slope]
    vec[:,0]=side*np.clip(side*vec[:,0],.584,1.31)
    positions=stems(cam,root,normal,vec,reach*px,rng.uniform(-.33,.42,len(request)),existing.shape[1])
    value=np.where(direct,energy[request],exposure[request])
    mix=np.clip((value-.01)/.148,0.,1.)
    rough=rng.uniform(.88,1.07,len(request))
    radius=np.clip((.0285+mix*.026)*rough,opt['min_radius_mm'],opt['max_radius_mm'])
    q=np.linspace(0.,1.,positions.shape[1])
    width=radius[:,None]*(1.-.625*q**2.34)
    rank=np.where(direct,rng.uniform(.0,.305,len(request)),rng.uniform(.17,.988,len(request)))
    colour=np.clip(.013+rng.exponential(.008,len(request))-.008*mix,.003,.062)
    # Vary existing hairs only near the silhouette. No changes to chin or lips.
    u,v=cam.project(existing[:,0]).T
    off=side*(u-np.interp(v,y,x))/px
    old=ease((off+10.3)/8.28)*ease((v-y.min())/(17.*px))*ease((y.max()-v)/(21.*px))
    old*=ease((existing[:,0,0]*side-45.)/13.3)
    return dict(positions=positions,radii=width,vertices=vertices,pigment=colour,rank=rank,
           strength=mix,side=np.full(len(positions),side),observed=direct,existing=old)


def compute(parent,lab,view,opt=OPT):
    from .camera import Camera
    from .anchor import Contact,seat
    from .coverage import read_hair
    cfg=read(parent/'params.json')
    surface=Contact.surface(CP/cfg['material']['bake_dir'])
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    p,r=read_hair(parent,'beard')
    rng=np.random.default_rng(opt['seed'])
    pool=[candidates(q,surface,p,cam,rng,opt) for q in frame(view)]
    out={key:np.concatenate([part[key] for part in pool]) for key in pool[0] if key!='existing'}
    ids=separate(out['positions'][:,0],p[:,0],opt['separation_mm'])
    if not 41<len(ids)<=opt['maximum_new']:
        raise MissingEvidence('Unreliable candidate density')
    out={key:val[ids] for key,val in out.items()}
    out['blend']=np.maximum.reduce([part['existing'] for part in pool]).astype('f')
    seated,proof=seat(out['positions'].astype('f'),surface,opt['depth_mm'],.29,.117,6)
    if proof['after']['unattached'] or proof['after']['submerged_tips']:
        raise MissingEvidence('New candidates could not be seated on the displaced skin')
    out['positions']=seated
    step=surface.distance(seated)[0]
    retained=(np.min(step[:,2:],axis=1)>.036)&(np.min(np.diff(step,axis=1),axis=1)>-.007)
    for key in out:
        if key!='blend':
            out[key]=out[key][retained]
    counts=[]
    for s in [-1,1]:
        use=out['side']==s
        counts.append(dict(total=use.sum(),traced=np.sum(use&out['observed']),inferred=np.sum(use&~out['observed'])))
    lab.mkdir(exist_ok=True,parents=True)
    path=lab/'guides.npz'
    np.savez(path,**out)
    data=dict(source=parent.name,base=cfg['material']['bake_dir'],groups=counts,attached=proof,
            failed=int((~retained).sum()),reweighted=int((out['blend']>.01).sum()),initial=len(p),
            digest=digest(path),file=str(path.relative_to(CP)),
            caveat='The strongest tracks are measured in the image. Neighbour density and depth are inferred.')
    write(lab/'origin.json',data)
    return data


def control(record):
    import bpy
    from . import scene
    path=CP/record['file']
    if digest(path)!=record['digest']:
        raise ValueError('Changed cheek fibres')
    with np.load(path) as data:
        extra=dict(data)
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='beard')
    old=obj.data
    if len(old.curves)!=record['initial']:
        raise ValueError('Changed beard guide count')
    def load(name,source,width=1):
        attr=old.attributes[name].data
        a=np.empty(len(attr)*width,'f')
        attr.foreach_get(source,a)
        return a
    p=load('position','vector',3).reshape(len(old.curves),-1,3)@scene.BASIS*1000.
    r=load('radius','value').reshape(p.shape[:2])*1000.
    paint=load('Filament pigment','value')
    def apply(step):
        if step is None:
            obj.data=old
            return dict(initial=len(p),added=0)
        pos,g,c,info=blend(p,r,paint,extra,step)
        geom=bpy.data.hair_curves.new('Whiskers • tapered stubble')
        geom.add_curves([pos.shape[1]]*len(pos))
        geom.set_types(type='CATMULL_ROM')
        at=geom.attributes
        at['position'].data.foreach_set('vector',np.ascontiguousarray(scene.world(pos),'f').ravel())
        at.new('radius','FLOAT','POINT').data.foreach_set('value',np.ascontiguousarray(g*.001,'f').ravel())
        at.new('Filament pigment','FLOAT','CURVE').data.foreach_set('value',np.ascontiguousarray(c,'f'))
        chosen=extra['rank']<np.where(extra['side']==-1,step[0],step[1])
        classification=np.r_[np.zeros(len(p)),1+extra['observed'][chosen].astype(int)]
        at.new('Cheek evidence','INT','CURVE').data.foreach_set('value',classification.astype('i'))
        info.update(primary=int((classification==2).sum()),nearby=int((classification==1).sum()))
        geom.materials.append(old.materials[0])
        obj.data=geom
        obj['evidence_legend']='Cheek evidence: 0 prior, 1 inferred neighbour, 2 projected direction measured.'
        geom.update_tag()
        bpy.context.view_layer.update()
        return info
    return apply


def install(folder,spec):
    report=control(spec['record'])(spec['step'])
    write(folder/'bristles.json',report)


def measure(parent,lab,view,record,trials,samples,seed):
    from .optical_series import series
    from .raster import sample
    from .transport import LUMA
    from .feedback import load_rgb
    layout=frame(view)
    scores=[dict(fit=[],held=[]) for _ in trials]
    for row,label in zip(layout,['R','L'],strict=True):
        xy=row['coords'].reshape(-1,2)
        rect=np.r_[np.floor(xy.min(0))-8,np.ceil(xy.max(0))+8].astype(int).tolist()
        dest=series(parent,lab/label,view,'bristles',record,trials,rect,seed,samples)
        for i,trial in enumerate(trials):
            y=load_rgb(dest/f'{i:03d}.png',view['rgb'].shape[1::-1])@LUMA
            pred=sample(y,row['coords'])
            for key,keep in [('held',row['held']),('fit',~row['held'])]:
                scores[i][key].append(score(row['target'],pred,row['d'],keep))
            print('Cheek stubble',label,i,*[round(scores[i][key][-1][m],6)
                 for key in ('fit','held') for m in ('loss','mass','texture','face')],flush=True)
    write(lab/'measurements.json',scores)
    return scores


def capture(parent,lab,view,opt=OPT):
    if (lab/'origin.json').exists():
        record=read(lab/'origin.json')
        if record['source']!=parent.name or record['digest']!=digest(lab/'guides.npz'):
            raise ValueError('Inconsistent bristle proposal evidence')
    else:
        record=compute(parent,lab,view,opt)
    return measure(parent,lab/'density',view,record,opt['dose'],opt['samples'],opt['seed'])


def pass_level(base,proposal,mode='fit',opt=OPT):
    g=opt['limits']
    return len(proposal)==len(base)==2 and all(
             b['loss']<a['loss']*g[mode] and b['mass']<a['mass']+.001
             and b['texture']<a['texture']*g['texture']
             and b['face']<a['face']*g['face']+.0003
             and b['patch']<a['patch']*g['patch']+.0005 for a,b in zip(base,proposal))


def pick(rows):
    a=rows[0]['fit']
    ok=[i for i,q in enumerate(rows) if i and pass_level(a,q['fit'])]
    def cost(i):
        ratios=[q['loss']/p['loss'] for p,q in zip(a,rows[i]['fit'])]
        return np.mean(ratios)+.32*max(ratios)
    return min(ok,key=cost,default=0)


def selection(parent,lab,view,opt=OPT):
    rows=capture(parent,lab,view,opt)
    origin=read(lab/'origin.json')
    choice=pick(rows)
    result=dict(selected=choice,accepted=False,reference=origin,
                evidence=digest(lab/'density/measurements.json'))
    if choice and pass_level(rows[0]['held'],rows[choice]['held'],'held',opt):
        steps=[None,opt['dose'][choice]]
        check=measure(parent,lab/'proof',view,origin,steps,opt['confirm_samples'],opt['seed']+2941)
        result.update(accepted=all(pass_level(check[0][k],check[1][k],k,opt) for k in ['fit','held']),
                      step=steps[1],proof=digest(lab/'proof/measurements.json'))
    write(lab/'selection.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Recover measured exterior beard directions from the cheeks. Match density and taper with independent Cycles crops. Freeze the earlier central follicles."""
    lab=folder/'widths'
    tested=selection(parent,lab,view)
    if not tested['accepted']:
        raise MissingEvidence('No stubble arrangement improved both independent cheek strips')
    return materialize(parent,folder,cfg,tested,lab)


def materialize(parent,folder,cfg,tested,lab):
    from .lash_fit import revise
    spec=dict(step=tested['step'],record=tested['reference'])
    cfg['native']=dict(bristles=spec)
    source=cfg['optical_scene']['filament']['beard']
    if digest(CP/source['file'])!=source['sha']:
        raise ValueError('Earlier whisker pigment changed')
    def adapt(key,p,r):
        if key!='beard':
            return p,r,None
        with np.load(CP/spec['record']['file']) as f:
            pos,g,h,n=blend(p,r,np.load(CP/source['file']),dict(f),spec['step'])
        path=folder/'shaft.npy'
        np.save(path,h.astype('f'))
        source.update(file=path.relative_to(CP).as_posix(),sha=digest(path))
        return pos,g,n
    manifest=revise(parent,folder,cfg,adapt)
    return dict(parameters=spec,evidence=digest(lab/'selection.json'),options=OPT,
                manifest=manifest,estimated=spec['record']['caveat'])


def verified(a,b,meta,qc,opt=OPT):
    g=opt['limits']
    return bool(all(pass_level(a[k],b[k],k,opt) for k in ['fit','held'])
        and meta['primary']>0 and meta['primary']+meta['nearby']==meta['added']==sum(meta['sides'])
        and min(meta['sides'])>0 and meta.get('added_max_mm',meta['peak_mm'])<=.06501
        and meta.get('increased_max_mm',meta['peak_mm'])<=.06501
        and qc['dino'][1]<qc['dino'][0]*g['dino']
        and qc['regional'][1,0]<qc['regional'][0,0]*g['head']
        and np.all(qc['regional'][1,1:]<qc['regional'][0,1:]+g['shared'])
        and qc['aligned'][1]>qc['aligned'][0]-g['aligned'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .feedback import load_rgb
    from .raster import sample
    from .transport import LUMA
    view=selected()[0]
    layout=frame(view)
    def check(path):
        y=load_rgb(path/'matched.png',view['rgb'].shape[1::-1])@LUMA
        items=dict(fit=[],held=[])
        for row in layout:
            pred=sample(y,row['coords'])
            for key,keep in [('held',row['held']),('fit',~row['held'])]:
                items[key].append(score(row['target'],pred,row['d'],keep))
        return items
    a,b=check(parent),check(folder)
    meta=read(folder/'bristles.json')
    from .coverage import read_hair
    p,r=read_hair(parent,'beard')
    q,w=read_hair(folder,'beard')
    if (len(q)!=meta['total'] or len(q)-len(p)!=meta['added'] or
            not np.array_equal(p,q[:len(p)]) or abs(w.max()-meta['peak_mm'])>.00001):
        raise ValueError('Edited fibre manifest does not match the saved scene')
    # Earlier unrelated chin follicles can be thicker than the cheek limit.
    meta.update(previous_max_mm=r.max(),added_max_mm=w[len(r):].max(),
                increased_max_mm=w[:len(r)][w[:len(r)]>r].max(initial=.0))
    validation=consistency(parent,folder,before,after,['head','cheek_left','cheek_right','beard'])
    return verified(a,b,meta,validation),dict(before=a,after=b,filaments=meta,**validation)


def main():
    from .revision import search
    from .analyze_photos import selected
    src=WORK/read(WORK/'cheek_silhouette.json')['best']
    ready=('outline' in selected()[0]['ann'] and
           'beard' in read(src/'params.json').get('optical_scene',{}).get('filament',{}))
    search('cheek_silhouette','bristles','p151_stubble',proposal,criterion,
           'front face bare_face left45 right45 left90 right90',
           '' if ready else 'No registered outer cheeks and beard pigment',errors=(MissingEvidence,))


if __name__=='__main__':
    main()
