"""Constrain the temporal buzz cut with a camera observation and two projected coverage priors."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .common import ROOT,CP,digest,read,write
from . import falloff as f
OPT={**f.OPT,**read(ROOT/'configs/temporal-transport.json')}
WORK=CP/'feedback'


def frame(axes,n):
    """Two orthonormal image directions perpendicular to each root ray."""
    axes=np.broadcast_to(axes,(n,3)).astype('d')
    norm=np.linalg.norm(axes,axis=1,keepdims=True)
    if (norm<1.e-6).any() or not np.isfinite(axes).all():
        raise ValueError('Null projection axis')
    unit=axes/norm
    u=np.cross([0.,1.,0.],unit)
    if (np.linalg.norm(u,axis=1)<.02).any():
        raise ValueError('Unsupported vertical crop')
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    return np.stack([u,np.cross(unit,u)],axis=1)


def pool(kernel,values):
    h,w=kernel['shape']
    result=np.bincount(kernel['ids'],weights=values,minlength=h*w).reshape(h,w)
    return gaussian_filter(result,kernel['sigma'],mode='reflect')


def channel(p,r,basis,xy,shape,sigma):
    # Chord and mean diameter approximate optical depth only during optimisation.
    # Independent Cycles exposures of the full curve geometry judge every edit.
    x,y=np.floor(xy).astype(int).T
    ids=np.ravel_multi_index((y,x),shape,mode='clip')
    tip=p[:,-1].astype('d')-p[:,0]
    projection=np.einsum('nij,nj->ni',basis,tip)
    width=np.mean(r[:,1:]+r[:,:-1],axis=1).astype('d')
    data=dict(shape=shape,ids=ids,sigma=sigma,projection=projection,basis=basis,width=width)
    area=np.sqrt(np.sum(projection**2,axis=1)+1.e-6)*width
    data['initial']=pool(data,area)
    return data


def objective(step,targets,penalty,opt=OPT):
    """Differentiate a splatted projected-area loss. The per-root penalty regularises invisible shifts."""
    gradient=step*penalty
    loss=.5*np.sum(step*gradient)
    for data,goal,scale in targets:
        change=np.einsum('nij,nj->ni',data['basis'],step[:,:3])
        image=data['projection']+change
        length=np.sqrt(np.sum(image**2,axis=1)+1.e-6)
        diameter=data['width']*(1.+step[:,3])
        diff=pool(data,diameter*length)-goal
        inv=scale/np.square(data['initial']+opt['floor'])
        loss+=.5*np.sum(diff**2*inv)
        # Reflection boundaries yield the same linear kernel in the adjoint.
        grad=gaussian_filter(diff*inv,data['sigma'],mode='reflect').ravel()[data['ids']]
        gradient[:,:3]+=np.einsum('ni,nij->nj',image,data['basis'])*(diameter*grad/length)[:,None]
        gradient[:,3]+=length*grad*data['width']
    return loss,gradient


def goal(field,opt=OPT):
    fitted=f.decreasing(field)
    return gaussian_filter(fitted,(1.2,opt['area_radius']),mode='reflect')


def edit(p,r,solution,mode,opt=OPT):
    if not np.isfinite(mode).all() or len(mode)!=4 or np.any(np.abs(mode)>1.5):
        raise ValueError('Unbounded hair motion')
    move=solution*np.array(mode)
    if move.shape!=(len(p),4) or not np.isfinite(move).all():
        raise ValueError('Unregistered control field')
    shift=move[:,:3]
    peak=opt['max_shift_mm']
    shift*=peak/np.maximum(peak,np.linalg.norm(shift,axis=1,keepdims=True))
    curve=np.linspace(0.,1.,r.shape[1])
    points=p+shift[:,None,:]*curve[None,:,None]
    diameter=np.clip(r[:,0]*(1.+move[:,3]),*opt['width_mm'])/r[:,0]
    diameter[move[:,3]==0.]=1.
    return points.astype(p.dtype),(r*diameter[:,None]).astype(r.dtype)


def constraints(src,view,p,r,data,opt=OPT):
    from .camera import Camera
    from .temporal_crop import targets
    sensor=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    part=next(w for w in targets(view) if w['sign']==data['sign'])
    root=p[:,0]
    ray=root-sensor.origin
    base=sensor.project(.5*(root+p[:,-1]))
    cell=opt['cell_px']*part['px']
    sigma=opt['sensor_sigma_px']*part['px']/cell
    xy=(base-base.min(0))/cell+6.
    shape=(np.ceil(xy.max(0))[::-1].astype(int)+7).tolist()
    front=channel(p,r,frame(ray,len(p)),xy,shape,sigma)
    bias=f.image_prior(src,view,part,p,opt)
    weights=data['w']
    value=np.clip(bias,-.24,.37)*weights
    # Correct only the tone measured on the non-withheld camera blocks.
    before=front['initial']
    target=before+opt['sensor_tone']*pool(front,value*np.mean(r,axis=1)*2.)
    spec=[(front,target,opt['weights'][0])]
    for j,axis in enumerate([[data['sign'],0.,1.],[data['sign'],0.,0.]],1):
        model=channel(p,r,frame(np.array(axis),len(p)),data['xy'],data['shape'],opt['sigma_mm'])
        spec.append((model,goal(model['initial'],opt),opt['weights'][j]))
    return spec


def solve(src,view,p,r,data,opt=OPT):
    from scipy.optimize import minimize
    spec=constraints(src,view,p,r,data,opt)
    bounds=np.array(opt['move_mm']+[opt['relative_width']])[None,:]*data['w'][:,None]
    scale=opt['regularize']*np.array([.93,1.3,.47,1.42])
    def cost(x):
        loss,grad=objective(x.reshape(-1,4),spec,scale,opt)
        return loss,grad.ravel()
    zero=np.zeros(bounds.size)
    initial=cost(zero)[0]
    result=minimize(cost,zero,method='L-BFGS-B',jac=True,bounds=list(zip(-bounds.ravel(),bounds.ravel())),
                    options=dict(maxiter=157,ftol=2.e-8,gtol=.000002))
    if not np.isfinite(result.x).all() or result.fun>=initial:
        raise f.Weak('No valid coverage solution')
    optima=result.x.reshape(-1,4)
    summary=dict(initial=initial,final=result.fun,steps=result.nit,converged=bool(result.success),
        message=result.message,quartiles=np.percentile(optima,[1,25,50,75,99],axis=0))
    return optima,summary


def create(src,lab,view,opt=OPT):
    from .coverage import read_hair
    from .anchor import Contact,stats
    if 'hairline' not in view['ann']:
        raise f.Weak('No photographed hairline')
    p,r=read_hair(src,'scalp')
    def side(sign):
        data=f.domain(p,sign,opt)
        u=data['ids']
        return f.flare(f.density(data,p[u],r[u],opt)),data
    base,part=max([side(-1),side(1)],key=lambda row:row[0])
    if base<opt['guard']['minimum']:
        raise f.Weak('Lower profile imbalance already corrected')
    ids=part['ids']
    x,rad=p[ids],r[ids]
    solution,solver=solve(src,view,x,rad,part,opt)
    print('Side',part['sign'],'analytic loss',solver['initial'],solver['final'],flush=True)
    scalp=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    points,radii,records,curves=[],[],[],[]
    for k,mode in enumerate(opt['options']):
        q,s=edit(x,rad,solution,mode,opt)
        end=scalp.distance(q[:,-1])[0]
        move=np.linalg.norm(q[:,-1]-x[:,-1],axis=1)
        stem=x[:,-1]-x[:,0]
        bent=q[:,-1]-q[:,0]
        original=np.linalg.norm(stem,axis=1)
        length=np.linalg.norm(bent,axis=1)
        cosine=np.sum(stem*bent,axis=1)/np.maximum(length*original,.00001)
        failed=(end<.05)|(cosine<.845)|(length<original*.66)|(length>original*1.47)
        q[failed]=x[failed]
        s[failed]=rad[failed]
        check=stats(scalp.distance(q[:,[0,-1]])[0])
        if check['unattached'] or check['submerged_tips'] or not np.array_equal(q[:,0],x[:,0]):
            raise f.Weak('Edited scalp contact invalid')
        distribution=f.density(part,q,s,opt)
        score=f.flare(distribution)
        motion=np.linalg.norm(q-x,axis=2)
        print('Candidate',k,'reversal',round(score,6),'protected',int(failed.sum()),flush=True)
        records.append(dict(reversal=score,contacts=check,cutoff=int(failed.sum()),
                    peak_mm=motion.max(),changed=int((motion.max(1)>.001).sum())))
        points.append(q)
        radii.append(s)
        curves.append(distribution)
    lab.mkdir(exist_ok=True,parents=True)
    path=lab/'motion.npz'
    np.savez_compressed(path,points=np.stack(points),radii=np.stack(radii),ids=ids,
                        density=np.stack(curves),solution=solution)
    doc=dict(file=path.relative_to(CP).as_posix(),digest=digest(path),initial=len(p),active=len(ids),
             sign=part['sign'],records=records,source=src.name,scene=digest(src/'portrait.blend'),
             options=opt,solver=solver)
    write(lab/'motion.json',doc)
    return doc


def frontal(src,folder,view,opt=OPT):
    doc=folder/'motion.json'
    if not doc.is_file():
        create(src,folder,view,opt)
    info=read(doc)
    if (info['options']!=opt or info['digest']!=digest(CP/info['file'])
          or info['scene']!=digest(src/'portrait.blend')):
        raise ValueError('Changed temple coverage model')
    modes=list(range(len(info['records'])))
    return f.exposure(src,folder/'search',view,info,modes,opt['samples'],opt['seed'])


def rank(scores,values,opt=OPT):
    if len(scores)!=len(values) or not scores or values[0]<=0.:
        raise ValueError('Incomplete temple candidate set')
    limit=opt['guard']
    choices=[i for i,v in enumerate(scores) if i and v['fit']<=scores[0]['fit']*limit['fit']
                       and values[i]<values[0]*limit['improve']]
    return min(choices,key=lambda i:scores[i]['fit']/scores[0]['fit']+.04*values[i]/values[0],default=0)


def angular_pass(rows,opt=OPT):
    if len(rows)!=2 or any(len(x)!=2 for x in rows):
        raise ValueError('Two matched angles are required')
    g=opt['angular']
    before,after=np.array([[v['shadow'] for v in row] for row in rows]).T
    return bool(np.all(after<=before+g['limit']) and np.sum(after)<np.sum(before)*g['loss'])


def angle(src,folder,info,camera,mode,opt=OPT,force=False):
    from .runtime import blender
    from .production_batches import on
    from .coverage import read_hair
    from .feedback import load_rgb
    from .transport import LUMA
    from .hair_profile import trace
    from .generate_textures import png
    cfg=opt['angular']
    path=folder/'request.json'
    plan=dict(sha=digest(src/'portrait.blend'),motion=info,modes=[0,mode],view=camera,
             size=cfg['size'],samples=cfg['samples'],seed=cfg['seed'],
             program=[digest(ROOT/'scripts'/(file+'.py')) for file in ['probe_temporal_transport',
                       'probe_hair_profile','render','publish','studio']])
    if not path.is_file():
        write(path,plan)
    if read(path)!=plan:
        raise ValueError('Mismatched lighting proof')
    report=folder/'profiles.json'
    if not report.is_file():
        blender('Angular hair verification '+camera,'probe_temporal_transport',folder,
                            file=src/'portrait.blend',log=folder/'cycles.log')
    rec=read(report)
    if (rec['input']!=digest(path) or len(rec['images'])!=2 or
                     rec['positions']!=digest(folder/'positions.npz')):
        raise ValueError('Incomplete side pair')
    if len({w['device'] for w in rec['images']})!=1:
        if force:
            raise ValueError('Inconsistent Cycles backend')
        with on('CPU'):
            return angle(src,folder/'cpu',info,camera,mode,opt,True)
    p,_=read_hair(src,'scalp')
    data=f.domain(p,info['sign'],opt)
    with np.load(folder/'positions.npz') as z, np.load(CP/info['file']) as control:
        points=z['xy']
        if not np.array_equal(data['ids'],control['ids']):
            raise ValueError('Different temple follicles')
    offset=data['xy'][:,0]+opt['distance_mm'][0]
    weight=data['w']*np.exp(-.5*((p[data['ids'],0,1]-62.)/7.6)**2)
    x,y,r,t=rec['rect']
    images,rows=[],[]
    for i,(v,j) in enumerate(zip(rec['images'],plan['modes'],strict=True)):
        shot=folder/f'{i:03d}.png'
        if v['mode']!=j or v['sha']!=digest(shot) or v['pose']['index']!=j:
            raise ValueError('Changed side exposure')
        frame=load_rgb(shot)
        rows.append(trace(frame@LUMA,points,offset,weight))
        images.append(frame[y:t,x:r])
    png(folder/'comparison.png',np.hstack(images))
    write(folder/'traces.json',dict(source=digest(report),rows=rows))
    print('Angular reversal',camera,[q['shadow'] for q in rows],flush=True)
    return rows


def study(src,folder,view,opt=OPT):
    scores=frontal(src,folder,view,opt)
    report=folder/'motion.json'
    info=read(report)
    values=[z['reversal'] for z in info['records']]
    mode=rank(scores,values,opt)
    result=dict(source=digest(report),initial=scores,priors=values,selected=mode,verified=False)
    print('Front nominee',mode,flush=True)
    if mode:
        check=f.exposure(src,folder/'check',view,info,[0,mode],opt['confirm_samples'],opt['seed']+382)
        result.update(secondary=check,front_ok=f.preserved(scores[0],scores[mode],opt) and f.preserved(*check,opt))
        side='right' if info['sign']<0 else 'left'
        angles=[side+'45',side+'90']
        rows=[angle(src,folder/camera,info,camera,mode,opt) for camera in angles]
        result.update(cameras=angles,angular=rows,angular_ok=angular_pass(rows,opt))
        result.update(verified=bool(result['front_ok'] and result['angular_ok']))
    write(folder/'decision.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Optimise three projected area fields, anchored to the original hair and lens. Accept only when both frontal tests and the combined 45 and 90 degree Cycles falloff pass."""
    from .coverage import read_hair
    from .lash_fit import revise
    from .shaft_flow import variant
    src=WORK/read(WORK/'swept_hair.json')['best']
    if digest(parent/'delta.npy')!=digest(src/'delta.npy'):
        raise f.Weak('Scalp changed after registration')
    reg=read_hair(src,'scalp')
    lab=folder/'shape'/src.name
    result=study(src,lab,view)
    if not result['verified']:
        raise f.Weak('No improvement consistent with the original and relit cameras')
    doc=read(lab/'motion.json')
    mode=result['selected']
    def adjust(key,p,r):
        if key!='scalp':
            return p,r,None
        if not np.array_equal(reg[0],p) or not np.array_equal(reg[1],r):
            raise f.Weak('Measured hairs changed during the eye fit')
        with np.load(CP/doc['file']) as data:
            q,t=variant(p,r,data,mode)
        if not np.array_equal(q[:,0],p[:,0]):
            raise ValueError('Different hair roots')
        return q,t,doc['records'][mode]
    proof=revise(parent,folder,cfg,adjust)
    cfg['native']=dict(shaft_flow=dict(source=doc,mode=mode,expected=cfg['hair_variant']))
    return dict(diagnostics=proof['diagnostics'],source=src.name,options=OPT['options'][mode],
             tests=result,evidence=digest(lab/'decision.json'),
             limitation='Side falloff reflects a haircut prior. There is no second photograph.')


def criterion(parent,folder,before,after):
    info=read(folder/'changes.json')['updates']
    path=folder/'shape'/info['source']/'decision.json'
    data=read(path)
    if (digest(path)!=info['evidence'] or not data['verified'] or
        data['source']!=digest(path.parent/'motion.json') or not angular_pass(data['angular'])):
        raise ValueError('Unverified side hair falloff')
    return f.criterion(parent,folder,before,after)


def main():
    from .revision import search
    return search('fold_response','temporal_transport','p201_transport',proposal,criterion,
                'front face left45 right45 left90 right90 back',errors=(f.Weak,f.tc.Weak))


if __name__=='__main__':
    main()
