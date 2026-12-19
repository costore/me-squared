"""Resolve the chromatic contribution of the skin below a partially transmitting beard."""
import numpy as np
from .common import ROOT,CP,read,write,digest

WORK=CP/'feedback'
OPT=read(ROOT/'configs/follicular.json')


def schedule(opt=OPT):
    m=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
    matrix=np.vstack([np.zeros(4),m,-m])*opt['units']
    return np.column_stack([matrix+1,np.ones((len(matrix),4))]).tolist()


def sensitivity(values,opt=OPT):
    row=np.asarray(schedule(opt),'f')[1:5,:4]-1.
    if len(values)!=9 or values.ndim!=4 or values.shape[-1]!=3 or not np.isfinite(values).all():
        raise ValueError('Bad control strips')
    central=(values[1:5]-values[5:])*.5
    plus=(values[1:5]+values[5:])*.5
    return np.einsum('khwc,jk->hwcj',central,np.linalg.inv(row)),abs(plus.mean(0)-values[0]).mean(-1)


def polish(r,c,w,light,factor,width,opt=OPT):
    if not 0.<=factor<=1. or not 1.<=width<=1.77:
        raise ValueError('Excess filament correction')
    actual=w[0]*np.clip((light-.035)/.74,0.,1.)
    boost=actual*factor
    radius=r*(1.+(width-1.)*boost[:,None])
    return np.minimum(radius,np.maximum(r,opt['gauge_limit'])),c+boost*(1.-c)


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    from .beard_cut import domain
    rect=domain(view)[0]
    path=series(src,lab,view,'labial_light',dict(names=opt['channels']),schedule(opt),rect,
                opt['seed'],opt['meter_samples'])
    return dict(rect=rect,path=path,stamp=digest(path/'plan.json'),device=read(path/'series.json')[0]['device'])


FIBRES=read(ROOT/'configs/filament-return.json')


def hairs(ctx,i,options=FIBRES):
    from .beard_cut import clearance,modify
    original,r,c=ctx['p'],ctx['r'],ctx['c']
    pat=options['patterns'][i]
    w=ctx['weights']
    p=original.copy()
    size=r.copy()
    if i:
        for number,key in enumerate(['patch','chin'],start=3):
            pos,rad,_=modify(original,r,c,w[number],ctx['light'],[*pat[key],0.,0.])
            p+=pos-original
            size+=rad-r
    visible=w[1]+w[2]+w[4]
    size,tone=polish(size,c,np.array([visible]),ctx['light'],pat['silver'],pat['width'])
    changed=np.max(abs(p-original),axis=(1,2))>1.e-6
    p,info=clearance(p,ctx['surface'],changed,options['tip_mm'])
    return p,size,tone,dict(info,roots=len(p),controls=[i],silver=int(np.sum(tone-c>.06)),
                      max_width_mm=size.max(),trimmed=int(changed.sum()))


def control(common):
    import bpy
    from . import beard_cut
    modify=beard_cut.control({})
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='beard')
    nodes=obj.data.materials[0].node_tree.nodes
    paint=nodes['Filament reflectance'].inputs[2]
    weight=next(n for n in nodes if n.bl_idname=='ShaderNodeMath' and
                n.inputs[0].is_linked and getattr(n.inputs[0].links[0].from_node,'attribute_name','')=='Filament pigment')
    def shoot(opt):
        data=modify(opt)
        pigment=opt['material']
        paint.default_value=(*pigment['pigment'],1.)
        weight.inputs[1].default_value=pigment['scatter']
        bpy.context.view_layer.update()
        return dict(data,paint=list(paint.default_value),diffuse=weight.inputs[1].default_value)
    return shoot


def filaments(src,lab,view,opt=FIBRES):
    from .optical_series import series
    from .beard_cut import context
    initial=read(src/'params.json')['optical_scene']['filament']['beard']
    ctx=context(src,view)
    records=[]
    for i,pat in enumerate(opt['patterns']):
        file=lab/'groom'/f'{i:02d}.npz'
        file.parent.mkdir(exist_ok=True,parents=True)
        p,r,c,info=hairs(ctx,i,opt)
        np.savez_compressed(file,p=p.astype('f'),r=r.astype('f'),c=c.astype('f'))
        mat={k:pat.get(k,initial[k]) for k in ['scatter','pigment']}
        records.append(dict(file=str(file.relative_to(CP)),sha=digest(file),material=mat,info=info))
    dest=series(src,lab/'chart',view,'follicular',{},records,ctx['rect'],opt['seed'],opt['samples'])
    return dict(entries=records,path=dest,plan=digest(dest/'plan.json'),device=read(dest/'series.json')[0]['device'])


class Missing(ValueError):
    pass


def locality(xy,mask,px,opt=OPT):
    """Smooth follicle support. The colour estimate cannot reach unobserved areas."""
    from .regions import blur
    img=np.zeros_like(mask,dtype='f')
    i=np.rint(xy).astype(int)
    keep=(i>=0).all(1)&(i<img.shape[::-1]).all(1)
    np.add.at(img,tuple(i[keep,::-1].T),1.)
    rate=blur(img,opt['support_sigma']*px)*px*px
    extended=blur(img,opt['cast_radius']*px)*px*px
    return mask*(1.-np.exp(-(.8*rate+.2*extended)/.016))


def estimate(goal,current,jac,kernel,weight,px,opt=OPT):
    from .spatial_pbr import lattice,estimate as optimize,dense
    rng=np.random.default_rng(opt['seed'])
    valid=weight*kernel>.025
    idx=np.flatnonzero(valid)
    if len(idx)<401:
        raise Missing('Insufficient follicular support')
    use=rng.choice(idx,min(11500,len(idx)),replace=False)
    y,x=np.unravel_index(use,valid.shape)
    xy=np.repeat(np.stack([x,y],axis=1),3,axis=0)
    size=valid.shape[::-1]
    spacing=px*opt['tile']
    matrix,shape=lattice(xy,size,spacing)
    response=jac[y,x].reshape(-1,4)*np.repeat(kernel[y,x],3)[:,None]
    residual=(goal[y,x]-current[y,x]).ravel()
    confidence=(weight[y,x,None]*np.asarray([.96,1.,.81])).ravel()
    solver=opt['solver']
    limits=dict(limit=solver['limits'],clip=solver['knee'],ridge=solver['ridge'],
                smooth=solver['smooth'],steps=solver['iterate'])
    coef,info=optimize(matrix,shape,response,residual,confidence,limits)
    delta=dense(coef,shape,size,spacing)
    # A smooth anatomical support is distinct from raw local intensity. Do
    # not fit or copy individual strokes or paint the captured specularity.
    return delta*kernel[:,:,None],info


def rank(rows):
    return min(range(len(rows)),key=lambda i:rows[i]['fit']['loss'])


def compare(photo,curr,mask,held,px):
    from .transport import LUMA
    from .beard_cut import discrepancy
    def score(use):
        m=mask*use
        differences=discrepancy(photo@LUMA,curr@LUMA,m,px)
        rgb=np.average(abs(photo-curr).mean(2),weights=m)
        offset=np.average((photo-curr).reshape(-1,3),axis=0,weights=m.ravel())
        chroma=np.linalg.norm(offset-offset.mean())
        bias=np.linalg.norm(offset)
        loss=differences['loss']+.93*rgb+.244*chroma+.124*bias
        return dict(differences,rgb=rgb,chroma=chroma,bias=bias,loss=loss)
    return dict(fit=score(~held),held=score(held))


def acceptable(a,b,g=OPT['gates']):
    return all(b[k]['loss']<a[k]['loss']*g[k] for k in ['fit','held']) and all(
        b['held'][k]<=a['held'][k]*g[k]+.00001 for k in ['shade','detail','texture'])


def samples(parent,folder,view,opt=OPT):
    from .ray_map import invert,capture as trace,install as transfer
    from .gloss import fingerprint,common_capture
    from .camera import Camera
    from .coverage import read_hair
    from .feedback import load_rgb
    from .regions import smooth,blur
    from .beard_cut import domain
    probes=capture(parent,folder/'meter',view,opt)
    fibres=filaments(parent,folder/'fibres',view)
    rays=folder/'rays'
    if not (rays/'measurements.json').is_file():
        invert(parent,rays)
    trace(parent,rays)
    result=transfer(parent,folder,rays)
    common_capture(result,fingerprint(parent))
    rect,fields,held,px=domain(view)
    a,b,x,y=rect
    box=np.s_[b:y,a:x]
    target=view['rgb'][box].astype('f')/255.
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    p,r=read_hair(parent,'beard')
    uv=cam.project(p[:,1])-.5-rect[:2]
    kernel=locality(uv[p[:,0,2]>25.],sum(fields.values()),px,opt)
    def image(directory,i):
        return load_rgb(directory/f'{i:03d}.png')[box]
    control=np.stack([image(probes['path'],i) for i in range(len(schedule(opt)))])
    jac,nonlin=sensitivity(control,opt)
    photos=[image(fibres['path'],i) for i in range(len(fibres['entries']))]
    with np.load(rays/'visibility.npz') as data:
        trust=data['surface'][box]*data['fibre'][box]
    confidence=smooth((trust-.21)/.65)/np.hypot(1.,nonlin/.009)
    confidence*=smooth((np.linalg.norm(jac[:,:,:,:3],axis=(2,3))-.021)/.111)
    return target,fields,held,px,kernel,confidence,jac,photos,probes,fibres


def study(parent,folder,view,opt=OPT):
    from .generate_textures import png
    goal,fields,held,px,kernel,confidence,jac,images,probes,fibres=samples(parent,folder,view,opt)
    total=sum(fields.values())
    train=confidence*(~held)
    evidence=[compare(goal,images[0],total,held,px)]
    changes=[np.zeros_like(kernel[:,:,None]*np.zeros(4,'f'))]
    for img in images:
        response,report=estimate(goal,img,jac,kernel,train,px,opt)
        prediction=np.clip(img+np.einsum('hwck,hwk->hwc',jac,response),0.,1.)
        value=compare(goal,prediction,total,held,px)
        value.update(model=report,quantiles=np.percentile(response[kernel>.43],[5,50,95],axis=0))
        changes.append(response)
        evidence.append(value)
        print('Skin/Bristle',len(changes)-1,value['fit']['loss'],value['held']['loss'],flush=True)
    chosen=rank(evidence)
    proof=dict(baseline=evidence[0],entries=evidence[1:],selection=chosen,
       passed=acceptable(evidence[0],evidence[chosen],opt['gates']),probe=probes,
       material=fibres['entries'][max(0,chosen-1)],filament_plan=fibres['plan'],
       training_samples=int((train*kernel>.025).sum()),held_samples=int(((held*kernel)>.025).sum()))
    write(folder/'assessment.json',proof)
    np.save(folder/'delta_pigment.npy',changes[chosen])
    png(folder/'variation.png',np.clip(.5+changes[chosen][:,:,:3]*2.04,0.,1.))
    return proof


def changes(field,sites,idx,trust):
    from .raster import sample
    keep=((sites>1)&(sites<np.array(field.shape[1::-1])-2)).all(1)&(trust>0.)
    selected=idx[keep]
    delta=sample(field,sites[keep])*np.clip(trust[keep,None],0.,1.)
    active=np.max(abs(delta),axis=1)>1.e-5
    items=selected[active]
    if len(np.unique(items))!=len(items) or not np.isfinite(delta).all():
        raise Missing('Invalid skin correspondence')
    return items,delta[active]


def transfer(parent,folder,view,params,field):
    import cv2 as cv
    from .generate_textures import png,load_level
    from .beard_cut import domain
    from .labial_light import amend
    from .mesh_audit import seam_statistics
    rect=domain(view)[0]
    with np.load(folder/'registered.npz') as data:
        ids,delta=changes(field,data['screen']-rect[:2],data['index'],data['trust'])
    if len(ids)<2115:
        raise Missing('Insufficient measured beard pixels')
    _,_,q,u=load_level(0,1)
    sources={}
    for name in ('albedo','roughness'):
        path=parent/(name+'.png')
        a=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if a.ndim==3:
            a=a[:,:,::-1]
        frame=a.astype('f')/np.iinfo(a.dtype).max
        old=frame.reshape(-1,*frame.shape[2:])
        new=amend(name,old,ids,delta)
        image=new.reshape(frame.shape)
        target=folder/path.name
        png(target,image,16)
        check=[seam_statistics(q,u,pic)['mean_abs_rgb_255'] for pic in (frame,image)]
        if check[1]>check[0]+.009:
            raise Missing('Changes affect a UV boundary')
        sources[name]=dict(source=digest(path),sha=digest(target),seams=check,
              abs_mean=np.mean(abs(new[ids]-old[ids]),axis=0),peak=abs(new[ids]-old[ids]).max())
        del old,new,image,frame,a
    return dict(active=len(ids),channels=sources,registration=digest(folder/'registered.npz'))


def proposal(parent,folder,cfg,view):
    """Use nine measured pigment and surface perturbations to decouple whisker
    tone from the underlying skin. Independent polarized return is not available.
    Modify the connected beard on its measured support, not the contact line.
    """
    from .beard_cut import persist
    proof=study(parent,folder,view)
    if not proof['selection']:
        raise Missing('No improvement predicted below beard')
    optics=proof['material']
    persist(folder,cfg,optics)
    cfg['optical_scene']['filament']['beard'].update(optics['material'])
    layers=transfer(parent,folder,view,cfg,np.load(folder/'delta_pigment.npy'))
    cfg.update(native=dict(follicular=dict(optics=optics,layers=layers)),quality=OPT['samples'])
    return dict(evidence=digest(folder/'assessment.json'),plan=proof['filament_plan'],
                held=proof['passed'],quality=layers,trim=optics['info'],scatter=optics['material'])


def install(folder,spec):
    from .labial_light import install as update
    update(folder,spec['layers'])
    write(folder/'fibres.json',control({})(spec['optics']))


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .beard_cut import domain
    from .feedback import load_rgb
    from .complexion import consistency
    view=selected()[0]
    rect,fields,held,px=domain(view)
    x,y,r,b=rect
    goal=view['rgb'][y:b,x:r].astype('f')/255.
    pairs=[]
    for source in [parent,folder]:
        image=load_rgb(source/'matched.png',view['rgb'].shape[1::-1])[y:b,x:r]
        pairs.append({k:compare(goal,image,v,held,px) for k,v in dict(fields,total=sum(fields.values())).items()})
    a,z=pairs
    config=read(folder/'params.json')['native']['follicular']
    meta=read(folder/'fibres.json')
    proof=read(folder/'assessment.json')
    good=acceptable(a['total'],z['total'])
    signals=consistency(parent,folder,before,after,['beard','lips','skin','head'])
    g=OPT['gates']
    ok=(good and proof['passed'] and meta['root_error_mm']<.00017 and
        meta['sha']==config['optics']['sha'] and meta['roots']==config['optics']['info']['roots'] and
        signals['dino'][1]<signals['dino'][0]*g['dino'] and
        signals['aligned'][1]>signals['aligned'][0]-g['aligned'] and
        signals['regional'][1,0]<signals['regional'][0,0]*g['beard'] and
        signals['delta_e'][1,0]<signals['delta_e'][0,0]+g['color'])
    return bool(ok),dict(before=a,after=z,measured=good,record=meta,**signals)


def main():
    from .revision import search
    from .analyze_photos import selected
    from .beard_cut import InsufficientSupport
    parent=WORK/read(WORK/'beard_cut.json')['best']
    cfg=read(parent/'params.json')
    ann=selected()[0]['ann']
    eligible=all(ann.get(k) for k in ['lip_upper','lip_lower','alar']) and bool(
        cfg.get('optical_scene',{}).get('filament',{}).get('beard'))
    search('beard_cut','follicular','p162_follicular',proposal,criterion,
           'front left45 right45 left90 right90 face bare_face',
           '' if eligible else 'No physical beard attributes',errors=(Missing,InsufficientSupport))


if __name__=='__main__':
    main()
