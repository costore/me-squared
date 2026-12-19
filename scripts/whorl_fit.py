"""Resolve dark and reflective beard line trajectories jointly, keeping one path at each root."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import brow_tracks,centered_guides
from .feedback import WORK,load_rgb
from .finesse import GuideFailure
from .regions import blur,smooth
from .transport import LUMA

OPT=read(ROOT/'configs/whorl-fit.json')


def calibrate(x,black,light,w,px):
    """Fit the direct gains independently of wider low-frequency shadow spill."""
    from scipy.optimize import nnls
    X=np.stack([x,blur(x,1.35*px),blur(x,3.27*px)],axis=2)
    keep=(w>.04)&(X[:,:,2]>.012)
    a=X[keep].astype('d')
    if len(a)<163:
        raise GuideFailure('Insufficient projected response')
    weight=w[keep]/(.28+a[:,2])
    def reg(y):
        target=y[keep].astype('d')
        m=weight
        for _ in range(6):
            k=np.sqrt(m)
            param=nnls(k[:,None]*a,k*target)[0]
            r=target-a@param
            m=weight/np.hypot(1.,r/.033)
        return param,np.sqrt((weight@(r**2))/max(1.e-9,weight@(target**2)))
    q,aerr=reg(black)
    r,berr=reg(light)
    if min(q[0],r[0])<=.006:
        raise GuideFailure('Missing signed optical response')
    return q[0],r[0],dict(dark=q,light=r,relative=[aerr,berr],strokes=len(a))


def mixture(matrix,pigment,extinction,scattering):
    if np.any((pigment<0)|(pigment>1)) or len(pigment)!=matrix.shape[1]:
        raise ValueError('Invalid shaft reflectance')
    return matrix.multiply((extinction-scattering*pigment)[None]).tocsc()


def select(A,target,weight,extinction,scattering,tone,cost,prior,lo,hi,iterations,seed):
    # The signed area formulation also supports a pale strand over dark skin.
    response=mixture(A,tone.ravel(),extinction,scattering)
    return brow_tracks.select(response,target,weight,cost,prior,lo,hi,iterations,seed)


def components(v,use,scale):
    num=blur(v*use,scale)
    k=blur(use,scale)
    return np.divide(num,k,out=np.zeros_like(num),where=k>.00001)


def detail_error(v,img,w,scale):
    """Evaluate bright and dark bands independently, without filtering across a held patch."""
    use=(w>0.).astype('f')
    def sep(a):
        slow=components(a,use,3.6*scale)
        detail=a-components(a,use,1.39*scale)
        return slow,detail,np.maximum(detail-.014,.0),np.maximum(-detail-.014,.0)
    goal,current=sep(v),sep(img)
    def avg(q):
        return float(np.average(q,weights=w))
    low,detail,light,dark=[avg(abs(a-b)) for a,b in zip(goal,current)]
    luma=avg(abs(v-img))
    def energy(q):
        return np.sqrt(avg(q*q))
    power=abs(energy(goal[1])-energy(current[1]))
    value=luma+1.164*low+1.33*detail+1.51*light+1.34*dark+.829*power
    return dict(loss=value,detail=detail,luma=luma,low=low,light=light,dark=dark,power=power)


def choose(items):
    return min([i for i,r in enumerate(items) if r['safe']],key=lambda j:items[j]['train']['loss'])


def admissible(a,b,g=OPT['gates']):
    return bool(b['safe'] and b['train']['loss']<a['train']['loss']*(1.-g['train_reduction'])
        and b['held']['loss']<a['held']['loss']*(1.-g['min_reduction'])
        and all(b['held'][k]<a['held'][k]*g[k]+1.e-7 for k in ['detail','luma','low','light','dark','power']))


def data(parent):
    from .coverage import read_hair
    mat=read(parent/'params.json')['optical_scene']['filament']['beard']
    if mat['sha']!=digest(CP/mat['file']):
        raise ValueError('Wrong beard tint')
    return (*read_hair(parent,'beard'),np.load(CP/mat['file']))


def save(folder,index,p,r,c):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/('%02d.npz'%index)
    np.savez_compressed(path,p=p.astype('f'),r=r.astype('f'),c=c.astype('f'))
    return dict(data=digest(path),safe=True)


def sensor(size,roi):
    w,h=size
    a,b,c,d=roi
    if (type(w)!=int or type(h)!=int or not (0<=a<c<=w and 0<=b<d<=h)):
        raise ValueError('Invalid sampling window for the sensor')
    return [w,h]


def exposures(parent,folder,opt=OPT):
    from .runtime import blender
    spec=folder/'request.json'
    job=read(spec)
    sensor(job['wh'],job['box'])
    if job['scene']!=digest(parent/'portrait.blend') or opt!=job['options']:
        raise ValueError('Updated beard model')
    response=folder/'done.json'
    if not response.exists():
        blender('Beard absorption','probe_whorl',folder,file=parent/'portrait.blend',log=folder/'cycles.log')
    out=read(response)
    if out['plan']!=digest(spec) or len(out['records'])!=len(job['steps']):
        raise ValueError('Wrong exposure sweep')
    files=[]
    for i,(info,row) in enumerate(zip(out['records'],job['steps'])):
        path=folder/('%02d.png'%i)
        if row['data']!=digest(path.with_suffix('.npz')) or digest(path)!=info['image']:
            raise ValueError('Mismatched measured image')
        files.append(path)
    return files


def capture(parent,folder,view,opt=OPT):
    key='beard'
    isolation=folder/'isolation'
    bare=centered_guides.record(parent,isolation,key,view,opt)
    geometry=read(isolation/'isolation.json')
    source=folder/'calibration'
    if not (source/'request.json').exists():
        shift,report=centered_guides.observe(parent,view,key,bare,isolation/'trace.png')
        if report['fitted']['check']<.395:
            raise GuideFailure('Uncalibrated absorption paths')
        p,r,c=data(parent)
        dark=save(source,0,p,r,c*0.)
        pale=save(source,1,p,r,c*0.+opt['modulation'])
        write(source/'request.json',dict(**geometry,steps=[dark,pale],alignment=report,options=opt))
    return exposures(parent,source,opt)


def build(parent,folder,view,opt=OPT):
    from scipy import sparse
    from .hair_density import geometry,footprint
    from .coded_fibres import supports
    from .anchor import seat
    from .surface_contact import Surface
    from .raster import sample
    from .filament_fit import highlights
    from .groom_fit import silver_fraction
    import cv2 as cv
    cv.setNumThreads(5)
    black,pearl=capture(parent,folder,view,opt)
    study=read(folder/'calibration/request.json')
    x,y,c,d=study['box']
    h,w=view['rgb'].shape[:2]
    x=max(0,x+7)
    y=max(0,y+7)
    c=min(w,c-7)
    d=min(h,d-7)
    crop=np.s_[y:d,x:c]
    mask,px=supports(view,'beard')
    coverage=mask[crop]
    q=folder/'isolation'
    def luma(path):
        return load_rgb(path,(w,h))[crop]@LUMA
    skin,control,opaque,pale=[luma(file) for file in (q/'isolated_beard.png',q/'trace.png',black,pearl)]
    offset=np.asarray(study['alignment']['displacement_px'])-[x,y]
    target=view['rgb'][crop].astype('f')@LUMA/255.
    yi,xi=np.ogrid[:d-y,:c-x]
    held=((xi//4+3*(yi//4))%7==1)
    train=coverage*(~held)
    # No held pixel enters the ridge and orientation filters.
    fitted=np.where(held,components(target,1.-held.astype('f'),opt['fill']*px),target)
    response,axis=highlights(fitted,coverage,px)
    p,r,base=data(parent)
    cam,z,_=geometry(parent)
    xy=cam.project(p)
    seen=sample(mask,xy).max(1)*smooth((sample(z,xy)-cam.depth(p)+.147)/.226).max(1)
    ids=np.flatnonzero((seen>=opt['min_overlap'])&(r.max(1)>.0039))
    if len(ids)<opt['min_roots']:
        raise GuideFailure('Insufficient beard registration')
    surface=Surface.surface(CP/read(parent/'params.json')['material']['bake_dir'])
    n=surface.distance(p[ids,0],k=3)[1]
    k=opt['paths']
    paths,penalty=brow_tracks.bank(p[ids],n,k,opt['length'],opt['turn_rad'],opt['bend_mm'],opt['seed'])
    matrices=[]
    votes=[]
    for i in range(0,len(ids),146):
        part=np.s_[i:i+146]
        v=paths[part].reshape(-1,p.shape[1],3)
        image=cam.project(v)
        depth=cam.depth(v)
        radius=np.repeat(r[ids[part]],k,0)
        alpha=smooth((sample(z,image)-depth+.147)/.226)
        footprints=footprint(image+offset,radius*2.*cam.f/depth,alpha,skin.shape,1.)
        matrices.append(footprints.tocsc())
        vote=silver_fraction(response,axis,image+offset,*opt['brightness'])
        votes.append(vote.reshape(-1,k))
    vote=np.vstack(votes)
    A=sparse.hstack(matrices,format='csc')
    # Gains include the projected-to-real transfer and common optical spread.
    density=A[:,::k].sum(1).A1.reshape(skin.shape)
    dark=np.log((skin+.105)/(opaque+.105))
    light=np.log((pale+.105)/(opaque+.105))/opt['modulation']
    u,v,fit=calibrate(density,dark,light,coverage,px)
    captured=mixture(A[:,::k],base[ids],u,v).sum(1).A1.reshape(skin.shape)
    spec=read(ROOT/'configs/anchor.json')['beard']
    save_path=folder/'bracket'
    records=[save(save_path,0,p,r,base)]
    np.savez_compressed(folder/'training.npz',weight=coverage,held=held,ids=ids,
        density=density,dark=dark,light=light,prediction=captured,vote=vote)
    # Compare a family of original and lighter signed paths at every root.
    # An untinted alternative is always available. The additional tone
    # needs sustained sensor support, and is penalised independently.
    baseline=np.broadcast_to(base[ids,None],penalty.shape)
    bright=np.maximum(baseline,opt['modulation']*smooth((vote-.14)/.75))
    shift=(bright-baseline)
    scale=2*k
    order=np.arange(len(ids)*k).reshape(-1,k)
    joint=A[:,np.hstack([order,order]).ravel()]
    w_train=train*np.clip((control+.105)/.54,.62,1.36)**1.54
    strength=(joint[:,::scale].power(2).T@w_train.ravel())*u**2
    prior=.74*strength+.26*np.median(strength[strength>1.e-8])
    lo=np.full(len(ids),opt['lower_radius'])
    hi=np.clip(opt['cap_mm']/r[ids].max(1),1.,opt['upper_radius'])
    detail=np.log((control+.105)/(target+.105))
    detail=.514*np.tanh(detail/.514)
    low=components(detail,train,3.76*px)
    print('Dual calibration',u,v,fit,'sites',len(ids),'pale evidence',int((vote.max(1)>.5).sum()),flush=True)
    for step,(move,reg,broad,fine,gain) in enumerate(opt['options'],1):
        goal=captured+broad*low+fine*(detail-low)
        tone=np.hstack([baseline,baseline+shift*gain])
        pressure=np.where((shift>.097)&(gain>0.),.045+.79*(1.-vote)**2,1.e5)
        cost=prior[:,None]*np.hstack([move*penalty,move*penalty+pressure])
        selected,gauge,solver=select(joint,goal.ravel(),w_train.ravel(),u,v,tone,cost,prior*reg,lo,hi,
                                      opt['iterations'],opt['seed'])
        rev,radius,color=p.copy(),r.copy(),base.copy()
        ii=np.arange(len(ids))
        rev[ids]=paths[ii,selected%k]
        color[ids]=tone[ii,selected]
        radius[ids]=brow_tracks.lifted_width(r[ids],gauge,opt['cap_mm'])
        before_tone=np.count_nonzero(base>.37)
        extra=int((selected>=k).sum())
        arc=lambda t:np.linalg.norm(np.diff(t,axis=1),axis=2).sum(1)
        rev,contact=seat(rev,surface,*spec,5)
        stat=contact['after']
        height=arc(rev)/arc(p)
        max_shift=np.linalg.norm(rev[:,0]-p[:,0],axis=1).max()
        safe=bool(not stat['unattached'] and not stat['submerged_tips'] and max_shift<opt['max_shift_mm']
              and np.min(height)>.735 and np.max(height)<1.31
              and extra<=opt['gates']['max_changes']*len(ids) and color.max()<=1.)
        row=save(save_path,step,rev,radius,color)
        row.update(safe=safe,solver=solver,contacts=contact,root_drift=max_shift,
                 pale=[before_tone,np.count_nonzero(color>.37)],changed_tones=extra,
                 length_ratio=np.percentile(height,[0,50,100]),modified=int((selected%k!=0).sum()))
        records.append(row)
        print('Fitted shafts',step,safe,max_shift,height.min(),height.max(),extra,row['modified'],flush=True)
    job=dict(scene=study['scene'],box=study['box'],region=[x,y,c,d],wh=sensor([w,h],study['box']),steps=records,
              seed=opt['seed']+1,samples=opt['probe_samples'],options=opt,calibration=fit,eligible=len(ids),
              evidence=digest(folder/'training.npz'))
    write(save_path/'request.json',job)
    return job


def reader(folder,view):
    job=read(folder/'bracket/request.json')
    x,y,a,b=job['region']
    crop=np.s_[y:b,x:a]
    target=view['rgb'][crop].astype('f')/255.@LUMA
    scale=view['row']['face_width_px']/710.
    if digest(folder/'training.npz')!=job['evidence']:
        raise ValueError('Modified holdout')
    with np.load(folder/'training.npz') as data:
        w,held=data['weight'],data['held']
    def evaluate(image,safe=True):
        y=load_rgb(image,job['wh'])[crop]@LUMA
        return dict(train=detail_error(target,y,w*(~held),scale),
                 held=detail_error(target,y,w*held,scale),safe=safe)
    return evaluate


def screen(parent,folder,view,opt=OPT):
    path=folder/'bracket/request.json'
    req=read(path) if path.is_file() else build(parent,folder,view,opt)
    frames=exposures(parent,folder/'bracket',opt)
    judge=reader(folder,view)
    rows=[judge(path,row['safe']) for path,row in zip(frames,req['steps'])]
    index=choose(rows)
    for i,r in enumerate(rows):
        print('Response',i,*[round(r[k][j],6) for k in ['train','held']
                              for j in ['loss','light','dark','detail','low','power']],flush=True)
    record=dict(selected=index,results=rows,action=req['steps'][index],
                held_ok=admissible(rows[0],rows[index]),calibration=req['calibration'])
    write(folder/'selection.json',record)
    return record


BOOST=read(ROOT/'configs/shaft-contrast.json')


def disperse(maximum,scale,mass,lower,upper,limit,variance,factor):
    # Use true projected length and calibre, not the number of follicles.
    use=mass>1.e-9
    if not use.any():
        raise GuideFailure('No resolved fibre mass')
    target=(mass@scale)*factor
    tilt=scale*(maximum/np.median(maximum[use])).clip(.28,2.82)**variance
    hi=np.clip(limit/np.maximum(maximum,.00001),1.,upper)
    def amplitude(rate):
        return np.where(use,np.clip(rate*tilt,lower,hi),1.)
    left,right=.0,64.
    for _ in range(46):
        mid=(left+right)*.5
        if mass@amplitude(mid)>target:
            right=mid
        else:
            left=mid
    return amplitude(.5*(left+right))


def contrast(parent,folder,view,opt=OPT,boost=BOOST):
    from .hair_density import geometry
    from .raster import sample
    main=folder/'selection.json'
    survey=read(main) if main.exists() else screen(parent,folder,view,opt)
    settings=read(folder/'bracket/request.json')
    if settings['scene']!=digest(parent/'portrait.blend') or settings['options']!=opt:
        raise ValueError('Different base geometry or exposures')
    dest=folder/'spread'
    spec=dest/'request.json'
    if not spec.is_file():
        controls=survey['results']
        p,r,c=data(parent)
        ids=np.load(folder/'training.npz')['ids']
        candidates=[i for i,entry in enumerate(settings['steps'][1:],1) if entry['safe']]
        def action(g):
            viable=[i for i in candidates if bool(settings['steps'][i]['changed_tones'])==g]
            if not viable:
                return None
            return min(viable,key=lambda i:controls[i]['train']['loss'])
        choices=dict(linear=action(False),signed=action(True))
        cam,z,_=geometry(parent)
        mask=np.load(folder/'training.npz')['weight']
        x,y,a,b=settings['region']
        visible=np.zeros(len(p),bool)
        visible[ids]=True
        records=[save(dest,0,p,r,c)]
        for key,variance,amount,gain in boost['trials']:
            index=choices[key]
            if not index:
                continue
            src=folder/'bracket'/('%02d.npz'%index)
            row=settings['steps'][index]
            if row['data']!=digest(src):
                raise ValueError('Unconfirmed shaft trajectory')
            with np.load(src) as d:
                q,s,t=[d[k] for k in 'prc']
            xy=cam.project(q)
            depth=cam.depth(q)
            density=smooth((sample(z,xy)-depth+.147)/.226)
            length=np.linalg.norm(np.gradient(xy,axis=1),axis=2)
            wt=sample(mask,xy-[x,y]).clip(.0,1.)
            measured=(r*length*density*wt*cam.f/depth).sum(1)
            measured*=visible*(measured>=boost['min_length'])
            peak=r.max(1)
            scale=s.max(1)/np.maximum(peak,.00001)
            # Protect the sparse pale strokes from a uniform increase in density.
            bias=1.+gain*smooth((t-.06)/boost['saturation'])
            tilt=disperse(peak,scale*bias,measured,boost['minimum_radius'],boost['maximum_radius'],
                   boost['cap_mm'],variance,amount*(measured@scale)/(measured@(scale*bias)))
            radius=r*tilt[:,None]
            info=save(dest,len(records),q,radius,t)
            ratio=(measured@tilt)/(measured@scale)
            info.update(control=index,variance=variance,requested=amount,area_ratio=ratio,
                 safe=bool(row['safe'] and abs(ratio-amount)<.009 and np.isfinite(tilt).all()),
                 radius_um=np.percentile(radius.max(1)*1.e3,[0,10,50,90,99,100]),
                 changed_tones=row['changed_tones'],modified=row['modified'],root_drift=row['root_drift'],
                 contacts=row['contacts'])
            records.append(info)
            print('Calibre',len(records)-1,index,round(ratio,5),info['safe'],flush=True)
        if len(records)==1:
            raise GuideFailure('No safe alternate paths')
        write(spec,dict(settings,steps=records,seed=boost['seed'],samples=boost['probe_samples'],boost=boost))
    if read(spec)['boost']!=boost:
        raise ValueError('Stale calibre request')
    frames=exposures(parent,dest,opt)
    judge=reader(folder,view)
    req=read(spec)
    values=[]
    for i,(f,row) in enumerate(zip(frames,req['steps'])):
        pred=judge(f,row['safe'])
        values.append(pred)
        print('Spread',i,*[round(pred[k][j],6) for k in ['train','held']
                       for j in ['loss','light','dark','detail','low','power']],flush=True)
    winner=choose(values)
    result=dict(selected=winner,results=values,action=req['steps'][winner],held_ok=admissible(values[0],values[winner]),
           calibration=survey['calibration'])
    write(dest/'selection.json',result)
    return result


def source(parent):
    # Keep the same radiometric calibration for the blade of a beard when
    # only distant head hair and the eyeglass gauge have been modified.
    root=WORK/read(WORK/'reflection_colour.json')['best']
    a,b=(read(path/'params.json') for path in (root,parent))
    if 'beard' not in a.get('optical_scene',{}).get('filament',{}):
        return parent
    if any(a[k]!=b[k] for k in ['material','light','camera']) or digest(root/'delta.npy')!=digest(parent/'delta.npy'):
        return parent
    if any(x.shape!=y.shape or not np.allclose(x,y,rtol=1.e-6,atol=3.e-6)
           for x,y in zip(data(root),data(parent))):
        return parent
    return root


def proposal(parent,folder,cfg,view):
    """Recover one rooted path per shaft and compare reflectance and calibre under measured lighting. Reject contrast collapse on independent image regions. Recheck in the current scene with its latest frame and hair."""
    from .lash_fit import revise
    root=source(parent)
    study=folder/'follicles'
    if not (study/'selection.json').exists():
        screen(root,study,view)
    result=read(study/'selection.json')
    group='bracket'
    if not result['held_ok']:
        result=contrast(root,study,view)
        group='spread'
    if not result['held_ok']:
        raise GuideFailure('Unconfirmed contrast of individual moustache or chin strokes')
    path=study/group/('%02d.npz'%result['selected'])
    if digest(path)!=result['action']['data']:
        raise ValueError('Changed beard study')
    def replace(key,p,r):
        if key!='beard':
            return p,r,{}
        with np.load(path) as f:
            if f['p'].shape!=p.shape or np.linalg.norm(f['p'][:,0]-p[:,0],axis=1).max()>=OPT['max_shift_mm']:
                raise ValueError('Inconsistent follicle indexing')
            output=folder/'whiskers.npy'
            np.save(output,f['c'])
            cfg['optical_scene']['filament'][key].update(file=str(output.relative_to(CP)),sha=digest(output))
            return f['p'],f['r'],result['action']
    cfg['quality']=OPT['samples']
    return dict(**revise(parent,folder,cfg,replace),source=root.name,
             options=OPT,boost=BOOST,calibration=result['calibration'],phase=group,selection=result['selected'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    comp=consistency(parent,folder,before,after,['beard','lips'])
    judge=reader(folder/'follicles',selected()[0])
    a,b=[judge(p/'matched.png') for p in (parent,folder)]
    gate=OPT['gates']
    ok=bool(admissible(a,b) and comp['delta_e'][1,0]<comp['delta_e'][0,0]+gate['color']
        and comp['dino'][1]<comp['dino'][0]*gate['dino']
        and comp['aligned'][1]>comp['aligned'][0]-gate['identity']
        and comp['regional'][1,0]<comp['regional'][0,0]*gate['beard'])
    return ok,dict(**comp,comparison=[a,b])


if __name__=='__main__':
    import sys
    from .surface_pass import search
    parent=WORK/read(WORK/'scalp_match.json')['best']
    ready='beard' in read(parent/'params.json').get('optical_scene',{}).get('filament',{})
    reason='' if ready else 'No calibrated beard'
    search(sys.modules[__name__],'scalp_match','whorl_fit','p141_filaments',
           'front face bare_face right45 left45',reason,errors=(GuideFailure,))
