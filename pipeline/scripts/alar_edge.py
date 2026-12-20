"""Measure contours invariant to spectacle and moustache shadows before moving the nasal rim."""
import numpy as np
from .common import ROOT,CP,read,write,digest
OPT=read(ROOT/'configs/alar-edge.json')
WORK=CP/'feedback'


class WeakEdge(ValueError):
    pass


def control(common):
    import bpy
    glasses=bpy.data.collections['05 • Spectacles']
    groom=bpy.data.collections['04 • Groom']
    def set_mode(v):
        glasses.hide_render=not v[0]
        groom.hide_render=not v[1]
        bpy.context.view_layer.update()
        return dict(eyewear=v[0],fibres=v[1])
    return set_mode


def bounds(view,opt=OPT):
    scale=view['row']['face_width_px']/710.
    p=np.vstack([view['ann']['alar'],*view['ann']['nostrils']])
    pad=np.float32(opt['pad_px'])*scale
    lo=np.maximum(np.floor(p.min(0)-pad),0.)
    hi=np.minimum(np.ceil(p.max(0)+pad),view['rgb'].shape[1::-1])
    return np.r_[lo,hi].astype(int).tolist()


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    return series(src,lab,view,'alar_edge',{},opt['modes'],bounds(view,opt),opt['seed'],opt['samples'])


def stable(values,weight,opt=OPT):
    from .regions import smooth
    if values.ndim!=2 or values.shape!=weight.shape or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('Incomplete alar shadow controls')
    a,b=opt['agreement']
    return smooth((b-np.ptp(values,0))/(b-a))*np.min(weight,0)


def split(n):
    return np.arange(n)//5%4==1


def matrices(x,knots):
    from scipy.interpolate import CubicSpline
    return CubicSpline(knots,np.eye(len(knots)),bc_type='natural')(np.clip(x,knots[0],knots[-1]))


def fit(y,offset,weight,held,opt=OPT):
    knots=np.linspace(y[0],y[-1],opt['grid'])
    m=matrices(y,knots)
    controls=np.zeros(len(knots))
    prior=np.diff(np.eye(len(knots)),n=2,axis=0)
    if np.sum(weight*(~held))<9.:
        raise WeakEdge('No reproducible alar edge')
    for _ in range(8):
        a=weight*(~held)/np.hypot(1.,(offset-m@controls)/.42)
        lhs=m.T@(m*a[:,None])+opt['bending']*(prior.T@prior)+np.eye(len(controls))*.063
        controls=np.linalg.solve(lhs,m.T@(a*offset))
    return dict(knots=knots,controls=controls)


def predict(coeff,y,opt=OPT):
    from .regions import smooth
    a,b=opt['fade_px']
    knots=coeff['knots']
    fade=smooth(1.+(y-knots[0])/a)*smooth(1.+(knots[-1]-y)/b)
    return np.clip(matrices(y,knots)@coeff['controls'],-opt['fit_limit'],opt['fit_limit'])*fade


def trust(weight,y):
    from .regions import smooth
    from scipy.ndimage import gaussian_filter1d
    response=gaussian_filter1d(np.float64(weight),6.8,mode='constant')
    gate=smooth((response-.019)/.897)
    return np.interp(y,np.arange(len(gate)),gate)*smooth((y+12.)/12.)*smooth((len(gate)-1.+12.-y)/12.)


def aperture(goal,observations,px,opt=OPT):
    from .regions import smooth
    center,size=map(np.asarray,goal)
    q,a=[np.stack(v) for v in zip(*observations)]
    change=max(np.max(np.ptp(q,0)),np.max(np.ptp(a,0)))/px
    confidence=smooth((1.07-change)/.76)
    if confidence<=.1 or np.min(a)<.82*px or np.any(size<px):
        return None
    position=np.median(q,0)
    width=np.median(a,0)
    amount=opt['aperture']*confidence
    move=np.clip(center-position,-1.9*px,1.9*px)*amount
    growth=np.clip(size/width-1.,[-.164,-.078],[.14,.087])*amount
    return dict(center=position,spread=width,move=move,stretch=growth,confidence=confidence)


def deform(v,cam,records,opt=OPT):
    from .regions import smooth
    p=np.asarray(v,'d')
    projection=cam.project(p)
    screen=projection.copy()
    z=cam.depth(p)
    depth=opt['mask']['depth_mm']
    reach=opt['mask']['width_mm']
    for row in records:
        s=row['side']
        px=row['scale']
        x,y=((projection[:,0]),(projection[:,1]-row['top'])/px)
        mask=(s*p[:,0]>2.)&(p[:,2]>depth[0])&(y>row['rows'][0]-39.)&(y<row['rows'][-1]+25.)
        x,y=x[mask],y[mask]
        xyz=p[mask]
        high=smooth((xyz[:,2]-depth[0])/(depth[1]-depth[0]))
        limit=smooth((xyz[:,0]*s-reach[0])/(reach[1]-reach[0]))
        line=np.interp(y,row['rows'],row['line'])
        near=np.exp(-((x-line)/(opt['mask']['near_px']*px))**2)
        outward=row.get('enabled',True)*opt['amplitude']*predict(row['coeff'],y,opt)*px*near
        if 'weight' in row:
            outward*=trust(row['weight'],y)
        screen[mask,0]+=high*limit*outward
        data=row['aperture']
        if data is not None:
            local=projection[mask]-data['center']
            dx,dy=local.T/px
            influence=np.exp(-(dx/26.)**4-(dy/14.1)**2)*smooth((xyz[:,0]*s-2.)/5.82)
            influence*=smooth((xyz[:,2]-99.)/7.)*smooth((25.-abs(dy))/5.)
            screen[mask]+=(data['move']+local*data['stretch'])*(high*influence)[:,None]
    delta=cam.unproject(screen,z)-p
    return p+delta


def analysis(parent,folder,view,opt=OPT):
    import cv2 as cv
    from .nasal import survey,read_gray
    from .anatomy import nasal_measure
    from .feedback import load_rgb
    from scipy.ndimage import gaussian_filter1d
    path=capture(parent,folder,view,opt)
    px=view['row']['face_width_px']/710.
    images=[read_gray(parent,view)]
    images+=[cv.cvtColor(load_rgb(path/f'{i:03d}.png'),cv.COLOR_RGB2GRAY)*255. for i in range(len(opt['modes']))]
    edges=[survey(view,img) for img in images]
    apertures=[nasal_measure(img,view) for img in images]
    reference=nasal_measure(cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY),view)
    records=[]
    for k in range(2):
        observed=np.stack([row[k]['observed'] for row in edges])
        weights=np.stack([row[k]['weight'] for row in edges])
        reliable=stable(observed/px,weights,opt)
        signature=edges[0][k]
        line=np.mean(observed[:2],0)
        residual=(signature['target']-line)/px
        y=signature['y']
        t=(y-y[0])/px
        held=split(len(y))
        if (reliable[held].sum()<4. or reliable[~held].sum()<10.):
            raise WeakEdge('Too few repeatable nasal rim samples')
        coeff=fit(t,residual,reliable,held,opt)
        enabled=bool(np.average(abs(residual),weights=reliable*(~held))>=opt['feature_min'])
        def summarize(keep):
            return [np.average(abs(v),weights=reliable*keep) for v in
                       (residual,residual-enabled*opt['amplitude']*predict(coeff,t,opt)*trust(reliable,t))]
        record=dict(top=y[0],rows=t,enabled=enabled,line=gaussian_filter1d(line,2.1),weight=reliable,
            scale=px,side=signature['side'],coeff=coeff,measured=observed,
            aperture=aperture(reference[k],[q[k] for q in apertures],px,opt),
            fit=summarize(~held),held=summarize(held))
        records.append(record)
    return records


def shape(parent,folder,cfg,view,opt=OPT):
    from .camera import Camera
    from .generate_textures import load_level
    from .bake import check_normals
    base=WORK/read(WORK/'labial_light.json')['best']
    if digest(base/'delta.npy')!=digest(parent/'delta.npy'):
        raise ValueError('Incompatible nasal calibration')
    records=analysis(base,folder/'optical',view,opt)
    if not any(r['enabled'] or r['aperture'] for r in records):
        raise WeakEdge('No stable nasal movement above the uncertainty limit')
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    rest,_,q,_=load_level(0,1)
    original=rest+np.load(parent/'delta.npy')
    updated=deform(original,cam,records,opt).astype('f')
    magnitude=np.linalg.norm(updated-original,axis=1)
    if magnitude.max()>opt['step_mm'] or check_normals(original,updated,q):
        raise WeakEdge('Unexpected alar cage deformation')
    depth=np.max(abs(cam.depth(original)-cam.depth(updated)))
    if depth>2.e-5:
        raise ValueError('Unexpected nasal depth change')
    write(folder/'alar.json',dict(record=records,source=digest(base/'portrait.blend'),
          affected=int((magnitude>1.e-5).sum()),maximum_mm=magnitude.max(),depth_change_mm=depth))
    return records,cam,rest,updated


def proposal(parent,folder,cfg,view):
    """Reproject the alar rim and nostril openings only where the observed location is stable with and without frames or facial hair. Preserve camera depth. Reseat transported hairs and check the new relief and clearances."""
    from .registered_variant import apply
    from .anchor import Contact,seat
    from .lash_fit import revise
    from .transfer_relief import verify
    records,cam,rest,updated=shape(parent,folder,cfg,view)
    source=CP/cfg['material']['bake_dir']
    status=apply(parent,folder,cfg,rest,updated)
    dest=CP/cfg['material']['bake_dir']
    provenance=verify(source,dest,folder/'delta.npy')
    contact=Contact.surface(dest)
    params=read(ROOT/'configs/anchor.json')
    def move(key,p,r):
        original=p[:,0]
        delta=deform(original,cam,records)-original
        revised=np.linalg.norm(delta,axis=1)>1.e-5
        if not np.any(revised):
            return p,r,None
        if key not in ('beard','vellus'):
            raise WeakEdge('Unrelated hair region reached by nasal fit')
        guess=p[revised]+delta[revised,None,:].astype('f')
        u,proof=seat(guess,contact,*params[key],params['repeat']+4)
        if proof['after']['unattached'] or proof['after']['submerged_tips']:
            raise WeakEdge('Failed to reattach '+key)
        p[revised]=u
        return p,r,proof
    groom=revise(parent,folder,cfg,move)
    spec=dict(high=cfg['material']['bake_dir'],parent=parent.name,strands=cfg['hair_variant'])
    cfg['native']=dict(alar_edge=spec)
    return dict(edit=spec,measured=digest(folder/'alar.json'),heights=provenance,
            verification=status,relocated=groom['diagnostics'])


def install(folder,spec):
    import bpy
    from .cheek_silhouette import install as replace
    from .build_skin_material import MAIN
    head=bpy.data.objects[MAIN]
    previous=head.get('lateral_fit')
    replace(folder,spec)
    if previous is not None:
        head['lateral_fit']=previous
    else:
        del head['lateral_fit']
    head['alar_measurement']='Independent shadow controls. Camera depth fixed.'
    (folder/'lateral.json').replace(folder/'alar_geometry.json')


def quality(path,view,records):
    from .nasal import read_gray,survey
    from .anatomy import nasal_measure
    import cv2 as cv
    gray=read_gray(path,view)
    measures=survey(view,gray)
    raw=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY)
    goal=nasal_measure(raw,view)
    result=nasal_measure(gray,view)
    account=[]
    for item,row in zip(records,measures,strict=True):
        held=split(len(row['y']))
        weight=np.asarray(item['weight'])
        cost=lambda test:np.average(abs(row['shift_px']),weights=test*weight)
        account.append(dict(fit=cost(~held),held=cost(held),all=row['mae'],active=item['enabled']))
    score=lambda k:np.mean([np.linalg.norm(a[k]-b[k]) for a,b in zip(goal,result)])
    return dict(rims=account,fit=np.mean([c['fit'] for c in account]),
            held=np.mean([c['held'] for c in account]),all=np.mean([c['all'] for c in account]),
            aperture=score(0),spread=score(1),nostrils=result)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .mount import inspect,connected
    from .complexion import consistency
    view=selected()[0]
    records=read(folder/'alar.json')['record']
    a,b=[quality(k,view,records) for k in (parent,folder)]
    status=read(folder/'alar_geometry.json')
    frame={}
    if (folder/'optics.npz').is_file():
        meta=inspect(folder,folder/'mount')
        meshes=meta['surfaces']
        frame=dict(parts=len(meshes),crossings=sum(k['crossings'] for k in meshes.values()),
                 distance_mm=min(k['min_gap_mm'] for k in meshes.values()),joints=connected(meta['joints']))
    clear=not frame or (frame['crossings']==0 and frame['distance_mm']>0. and frame['joints'])
    g=OPT['gate']
    features=consistency(parent,folder,before,after,['nose','skin','eyes','head'])
    ok=(clear and all(b[k]<a[k]*g['rim'] for k in ['fit','held']) and b['all']<a['all']
        and b['aperture']<a['aperture']+g['aperture'] and b['spread']<a['spread']+g['spread']
        and b['aperture']+b['spread']<a['aperture']+a['spread']
        and features['delta_e'][1,0]<features['delta_e'][0,0]+g['color']
        and features['regional'][1,0]<features['regional'][0,0]*g['nose']
        and features['dino'][1]<features['dino'][0]*g['dino']
        and features['aligned'][1]>features['aligned'][0]-g['identity'])
    return bool(ok),dict(before=a,after=b,frame=frame,geometry=status,**features)


def main():
    from .revision import search
    from .analyze_photos import selected
    ann=selected()[0]['ann']
    search('shaft_flow','alar_edge','p160_rim',proposal,criterion,
           'front face bare_face left45 right45 left90 right90',
           '' if 'alar' in ann and 'nostrils' in ann else 'No annotated nasal edge',errors=(WeakEdge,))


if __name__=='__main__':
    main()
