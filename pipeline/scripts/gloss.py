"""Estimate four coupled skin reflectance responses under the recovered capture lamps."""
import numpy as np
from .common import CP,ROOT,read,write,digest

OPT=read(ROOT/'configs/gloss.json')
WORK=CP/'feedback'


def schedule(opt=OPT):
    v=np.asarray(opt['units'])
    if v.shape!=(4,) or np.any(v<=0.) or np.any(v>=1.):
        raise ValueError('Invalid perturbation amplitude')
    bank=[np.ones(4)]
    for k,d in enumerate(np.diag(v)):
        bank.extend([1.-d,1.+d])
    bank.extend([[.001,1.,1.,1.],opt['test']])
    return np.asarray(bank).tolist()


def control(common):
    import bpy
    from .probe_spatial import controls,apply
    from .build_skin_material import MAIN
    mat=bpy.data.objects[MAIN].data.materials[0]
    handles=controls(mat)
    pores=mat.node_tree.nodes['Pore strength'].inputs[1]
    baseline=pores.default_value
    def edit(trial):
        spec,rough,norm,pit=trial
        apply(handles,np.array([1.,1.,1.,rough,spec,1.,norm,spec]))
        pores.default_value=baseline*pit
        bpy.context.view_layer.update()
        return dict(specular=spec,roughness=rough,tangent=norm,pores=pit)
    return edit


def box(view,opt=OPT):
    w,h=view['rgb'].shape[1::-1]
    px=view['row']['face_width_px']/710.
    mid=view['pts'][13,:2]
    left,top,right,bottom=opt['bounds']
    x=np.asarray(view['ann']['outline'])[:,0]
    return [max(0,round(x.min()+left*np.ptp(x))),
            max(0,round(view['pts'][168,1]+top*px)),
            min(w,round(x.max()-right*np.ptp(x))),
            min(h,round(mid[1]+bottom*px))]


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    rect=box(view,opt)
    controls=schedule(opt)
    f=series(src,lab,view,'gloss',{'names':opt['names']},controls,rect,opt['seed'],opt['samples'])
    return dict(path=f,rect=rect,frames=len(controls),device=read(f/'series.json')[0]['device'])


def response(values,rows):
    if values.shape[0]!=len(rows) or len(rows)!=11 or not np.all(np.isfinite(values)):
        raise ValueError('Incomplete paired skin response')
    result=[]
    for k in range(4):
        i=k*2+1
        step=rows[i+1]-rows[i]
        if step[k]<=0. or np.count_nonzero(step)!=1:
            raise ValueError('Unpaired material controls')
        result.append((values[i+1]-values[i])/step[k])
    return np.stack(result,axis=-1)


def mean(image,valid,scale):
    from .regions import blur
    a=valid.astype('f')
    dims=image.shape[2:]
    if dims:
        x=image.reshape(*image.shape[:2],-1)
        sums=blur(x*a[:,:,None],scale).reshape(image.shape)
    else:
        sums=blur(image*a,scale)
    norm=blur(a,scale).reshape((*valid.shape,*([1]*len(dims))))
    return sums/np.maximum(.000001,norm)


def confidence(values,rows,jac,scale,opt=OPT):
    from .regions import smooth,blur
    x=values[-1]-values[0]
    pred=jac@np.asarray(rows[-1]-1.,'f')
    err=blur(np.mean((pred-x)**2,2).astype('f'),4.3*scale)
    signal=blur(np.mean(x**2,2).astype('f'),4.3*scale)
    hi,lo=opt['validity']
    return smooth((hi-np.sqrt(err/np.maximum(1.e-9,signal)))/(hi-lo))


class WeakResponse(ValueError):
    pass


def features(rgb,weight,px):
    """Two tone scales plus band contrast and a narrow local RMS residual."""
    from .transport import LUMA
    soft=mean(rgb,weight,.83*px)
    y=soft@LUMA
    broad=mean(y,weight,5.35*px)
    hi=(rgb@LUMA-y)*(weight>0)
    rms=np.sqrt(mean(hi**2,weight,3.55*px)+2.1e-6)
    return np.dstack([soft,y-broad,hi,rms])


def heldout(shape,px,opt=OPT):
    y,x=np.ogrid[:shape[0],:shape[1]]
    d=max(8,round(opt['block']*px))
    return (x//d+3*(y//d))%7==2


def distance(a,b,w,opt=OPT):
    if not w.sum():
        raise WeakResponse('No valid skin samples')
    cost=np.asarray(opt['exposure_loss'],'f')[[0,0,0,1,2,2]]
    robust=np.hypot(a-b,cost)-cost
    terms=np.einsum('ijk,ij->k',robust.astype('d'),w)/w.sum()
    return dict(loss=np.dot(terms,opt['feature_weight']),terms=terms,count=int((w>.01).sum()))


def evaluate(img,goal,train,held,px,opt=OPT):
    return {q:distance(features(img,w,px),features(goal,w,px),w,opt)
             for q,w in [('fit',train),('held',held)]}


def infer(bank,goal,weight,px,opt=OPT):
    from .regions import smooth,blur
    from .spatial_pbr import lattice,estimate,dense
    h,w=weight.shape
    rows=np.asarray(schedule(opt),'f')
    jac=response(bank,rows)
    valid=confidence(bank,rows,jac,px,opt)
    # A paired near-specular-free render also measures the observable lamp return.
    observed=np.maximum(np.mean(bank[0]-bank[-2],axis=2),0.)
    low,high=opt['illumination_confidence']
    signal=smooth((blur(observed,3.8*px)-low)/(high-low))
    support=weight*(.09+.91*valid)*(.39+.61*signal)
    test=heldout(weight.shape,px,opt)
    train=support*(~test)
    ids=np.flatnonzero(train>.014)
    if len(ids)<190:
        raise WeakResponse('Too few active skin calibration sites')
    rng=np.random.default_rng(opt['seed'])
    prob=np.sqrt(train.ravel()[ids].astype('d'))
    ids=rng.choice(ids,min(len(ids),opt['site_count']),replace=False,p=prob/prob.sum())
    coords=np.c_[ids%w,ids//w]
    take=lambda data:features(data,train,px).reshape(-1,6)[ids]
    space=px*opt['lattice']
    matrix,shape=lattice(np.repeat(coords,6,axis=0),(w,h),space)
    delta=take(goal)-take(bank[0])
    # Evaluate central differences *after* nonlinear feature extraction.
    design=np.stack([.5*(take(bank[2*k+2])-take(bank[2*k+1])) for k in range(4)],axis=-1)
    scale=train.ravel()[ids,None]*np.float32(opt['feature_weight'])
    coefficients,stats=estimate(matrix,shape,design.reshape(-1,4),delta.ravel(),scale.ravel(),opt)
    grid=dense(coefficients,shape,(w,h),space)
    valid_field=blur(np.clip(support,0.,1.),3.65*px)*smooth(weight/.22)
    y,x=np.ogrid[:h,:w]
    border=np.minimum(np.minimum(x,w-1-x),np.minimum(y,h-1-y))
    field=grid*np.asarray(opt['units'],'f')*(valid_field*smooth(border/(11.*px)))[:,:,None]
    pred=np.einsum('hwci,hwi->hwc',jac,field).astype('f')
    train=weight*(~test)
    held=weight*test
    fit_goal=features(goal,train,px)
    scores={}
    for amount in opt['gains']:
        img=np.clip(bank[0]+amount*pred,0.,1.)
        scores[amount]=distance(features(img,train,px),fit_goal,train,opt)['loss']
    gain=min(scores,key=scores.get)
    before=evaluate(bank[0],goal,train,held,px,opt)
    after=evaluate(np.clip(bank[0]+gain*pred,0.,1.),goal,train,held,px,opt)
    q=lambda value:np.percentile(value[weight>.1],[2,10,50,90,98],axis=0)
    diag=dict(stats=stats,fit_gains=scores,gain=gain,held_before=before['held']['loss'],
              held_after=after['held']['loss'],before=before,after=after,percentiles=[2,10,50,90,98],
              reliability=q(valid),specular_contribution=q(observed),delta=q(field*gain))
    return (gain*field).astype('f'),diag


def amend(name,old,ids,delta):
    value=old.copy()
    if name=='film':
        value[ids,:2]*=1.+delta[:,[2,0]]
    else:
        value[ids]*=1.+delta[:,{'specular':0,'roughness':1,'pores':3}[name]]
    return np.clip(value,0.,1.,out=value)


def common_capture(calibration,candidate):
    for k in ('geometry','lens','sculpt','albedo'):
        if calibration[k]!=candidate[k]:
            raise ValueError('Changed material measurement source '+k)
    if any(calibration['camera'][k]!=candidate['camera'][k] for k in ('zoom','shift_x','shift_y')):
        raise ValueError('Changed camera during material calibration')
    return True


def fingerprint(src):
    cfg=read(src/'params.json')
    return dict(geometry=digest(src/'delta.npy'),albedo=digest(src/'albedo.png'),
                lens=digest(src/'optics.npz'),sculpt=cfg['material']['bake_dir'],camera=cfg['camera'])


def register(parent,folder):
    import shutil
    from . import ray_map
    root=WORK/read(WORK/'fibre_guard.json')['best']
    path=folder/'rays'
    cache=CP/'rehearsal'/'skin-uv'/root.name
    src=dict(sha=digest(root/'portrait.blend'),parent=root.name,options=ray_map.OPT)
    if not (path/'measurements.json').is_file():
        if (cache/'measurements.json').is_file() and read(cache/'source.json')==src:
            shutil.copytree(cache,path,dirs_exist_ok=True)
        else:
            ray_map.invert(root,path)
    ray_map.capture(root,path)
    record=read(path/'measurements.json')
    common_capture(record,fingerprint(parent))
    ray_map.install(parent,folder,src=path)
    return record['regions']['surface']


def skin_sites(folder,view,opt=OPT):
    from .evaluate import sample_regions
    from .regions import masks,smooth,blur,inflate
    from .reflectance import protected
    x,y,r,b=box(view,opt)
    px=view['row']['face_width_px']/710.
    masks2=sample_regions(view)
    m=masks(view)
    cut=np.s_[y:b,x:r]
    anatomical=(masks2['skin']|masks2['lips']).astype('f')
    exclude=np.maximum.reduce([m['frame'],m['eyes'],m['nostrils'],m['brow'],m['scalp']])
    safe=anatomical*(1.-inflate(exclude,3.48*px))*(1.-.83*protected(view))
    with np.load(folder/'rays/visibility.npz') as d:
        weight=safe*smooth(d['surface']/.51)*smooth(d['fibre']/.87)
    weight=weight*blur(weight,2.17*px)
    regions={k:v[cut] for k,v in masks2.items() if k in ('skin','periocular','nose','lips','forehead')}
    return weight[cut].astype('f'),regions,px,cut


def study(parent,folder,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    import cv2 as cv
    cv.setNumThreads(6)
    root=WORK/read(WORK/'direct_balance.json')['best']
    response_source=capture(root,folder/'paths',view,opt)
    rays=register(parent,folder)
    common_capture(fingerprint(root),fingerprint(parent))
    weight,areas,px,cut=skin_sites(folder,view,opt)
    bank=np.stack([load_rgb(response_source['path']/f'{i:03d}.png')[cut] for i in range(len(schedule(opt)))])
    ref=view['rgb'][cut].astype('f')/255.
    prediction,record=infer(bank,ref,weight,px,opt)
    record.update(rays=rays,probe=response_source,atlas=digest(folder/'registered.npz'),
                  channels=opt['names'],trial_hash=digest(response_source['path']/'series.json'),
                  reference=digest(parent/'portrait.blend'))
    write(folder/'fit.json',record)
    png(folder/'sensitivity.png',np.column_stack([weight,*[.5+v/(2.*u) for v,u
                        in zip(prediction.transpose(2,0,1),opt['units'])]]))
    png(folder/'reflection.png',.05+np.maximum(0.,bank[0]-bank[-2])*6.,16)
    np.save(folder/'material.npy',prediction)
    return record


def approve(first,last,info,opt=OPT):
    rules=opt['guard']
    return (all(last['all'][s]['loss']<first['all'][s]['loss'] for s in ('fit','held'))
         and all(last[k]['held']['loss']<first[k]['held']['loss']*rules[k]
                   for k in ('skin','periocular','forehead') if k in first)
         and info['dino'][1]<info['dino'][0]*rules['dino']
         and info['aligned'][1]>info['aligned'][0]-rules['shared'])


def bake(parent,folder,cfg,opt=OPT):
    import cv2 as cv
    from .generate_textures import RAW,load_level,png,pad,_gutter
    from .dermal_solver import shared_indices
    from .mesh_audit import match_seams
    from .intrinsic import atlas_image
    from .raster import sample
    from .release_maps import channels
    from .analyze_photos import selected
    valid=np.load(RAW/'valid.npy')
    x,y,r,b=box(selected()[0],opt)
    field=np.load(folder/'material.npy')
    if field.shape!=(b-y,r-x,4):
        raise ValueError('Incorrect skin response domain')
    with np.load(folder/'registered.npz') as mapping:
        use,ids=shared_indices(valid,mapping['index'])
        pix=mapping['screen'][use]-np.array([x,y],'f')
        trust=mapping['trust'][use]
    interior=(pix[:,0]>=1.)&(pix[:,0]<r-x-1)&(pix[:,1]>=1.)&(pix[:,1]<b-y-1)
    delta=sample(field,pix[interior])*np.clip(trust[interior,None],0.,1.)
    ids=ids[interior]
    active=np.max(np.abs(delta),1)>1.e-6
    ids=ids[active]
    delta=delta[active]
    if len(ids)<1200 or not np.isfinite(delta).all():
        raise WeakResponse('Insufficient calibrated skin area')
    indices=_gutter(valid,23)
    _,_,q,u=load_level(0,1)
    mat=cfg['material']
    reference=channels(parent,mat)
    report={}
    for key in ('roughness','specular','pores','film'):
        path=reference[key]
        data=cv.imread(str(path),-1)
        if data.dtype!=np.uint16:
            raise ValueError('Expected a linear 16 bit reflectance map')
        old=data[valid].astype('f')/65535.
        if key=='film':
            old=old[:,::-1].copy()
        updated=amend(key,old,ids,delta)
        padded=pad(atlas_image(valid,updated),valid,23,indices)
        final=match_seams(q,u,padded,8.)
        dst=folder/(key+'.png')
        png(dst,final,16)
        report[key]=dict(source=digest(path),sha=digest(dst),
                         changes=np.mean(np.abs(updated[ids]-old[ids]),axis=0),
                         percentiles=np.percentile(updated[ids],[1,50,99],axis=0))
        del data,padded,final,old,updated
    mat['epidermis'].update(map=(folder/'film.png').relative_to(CP).as_posix(),sha=report['film']['sha'])
    return dict(active=len(ids),maps=report,provenance='Multiplicative response to measured rendering perturbations, inferred from a single exposure.')


def proposal(parent,folder,cfg,view):
    """Jointly adjust dielectric and coat response, roughness, normal intensity and pore amplitude. Maintain the previous albedo."""
    fit=study(parent,folder,view)
    if fit['before']['fit']['loss']<=fit['after']['fit']['loss']:
        raise WeakResponse('No improvement predicted by measured skin derivatives')
    spec=bake(parent,folder,cfg)
    cfg['native']=dict(gloss=spec)
    return dict(study=fit,transfer=spec,albedo_retained=digest(folder/'albedo.png')==digest(parent/'albedo.png'))


def install(folder,spec):
    import bpy
    from .build_skin_material import MAIN
    nodes=bpy.data.objects[MAIN].data.materials[0].node_tree.nodes
    for key,slot in [('roughness','roughness'),('specular','specular'),
                     ('pores','Regional pore weight'),('film','Epidermal film')]:
        path=folder/(key+'.png')
        if digest(path)!=spec['maps'][key]['sha']:
            raise ValueError('Calibrated map was modified')
        node=nodes[slot]
        old=node.image
        node.image=bpy.data.images.load(str(path),check_existing=False)
        node.image.colorspace_settings.name='Non-Color'
        if not old.users:
            bpy.data.images.remove(old)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .complexion import consistency
    view=selected()[0]
    weight,zones,px,cut=skin_sites(folder,view)
    goal=view['rgb'][cut].astype('f')/255.
    test=heldout(weight.shape,px)
    def score(ref):
        img=load_rgb(ref/'matched.png',view['rgb'].shape[1::-1])[cut]
        result={}
        for key,area in {'all':np.ones_like(weight),**zones}.items():
            w=area*weight
            if min(w[test].sum(),w[~test].sum())>90.:
                result[key]=evaluate(img,goal,w*(~test),w*test,px)
        return result
    a,b=score(parent),score(folder)
    consistency_measures=consistency(parent,folder,before,after,['head','skin','periocular','lips','eyes'])
    return bool(approve(a,b,consistency_measures)),dict(before=a,after=b,**consistency_measures)


def main():
    from .revision import search
    search('shaft_density','gloss','p155_film',proposal,criterion,
           'front face bare_face skin eye left45 right45',errors=(WeakResponse,))


if __name__=='__main__':
    main()
