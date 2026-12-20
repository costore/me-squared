"""Extend lateral cheek texture in millimetres with correlated fields fitted to adjacent skin.

No re-use of source texel locations. Measured albedo, roughness and normal statistics
guide each side separately. All extended values are explicitly inferred.
"""
import cv2 as cv
import numpy as np
from .common import CP,TEX,ROOT,read,write,digest
from .regions import smooth,blur

OPT=read(ROOT/'configs/lateral-skin.json')
WORK=CP/'feedback'


class Weak(ValueError):
    pass


def domain(p,observation,opt=OPT):
    x,y,z=p.T
    if observation.shape!=y.shape or not np.isfinite(observation).all():
        raise ValueError('Observation and geometry differ')
    low,high=opt['support']
    a,b,c,d,e,h,j,k,t,r=opt['xyz']
    w=smooth((abs(x)-a)/(b-a))*smooth((y-c)/(d-c))*smooth((h-y)/(h-e))
    w*=smooth((z-j)/(k-j))*smooth((r-z)/(r-t))
    return w*(1.-smooth((observation-low)/(high-low)))


def synthesize(patches,shape,seed):
    """Randomize phase jointly over the channels so pigment and roughness stay coupled."""
    from scipy.fft import rfft2,irfft2
    rng=np.random.default_rng(seed)
    acc=None
    for patch in patches:
        h,w,c=patch.shape
        if h>shape[0] or w>shape[1] or c!=4 or min(w,h)<8 or not np.isfinite(patch).all():
            raise ValueError('Malformed donor spectrum')
        window=np.outer(np.hanning(h),np.hanning(w)).astype('f')
        x=patch.astype('f')-(window[...,None]*patch.astype('f')).sum((0,1))/window.sum()
        kernel=x*(window/np.linalg.norm(window))[...,None]
        transform=rfft2(kernel,s=shape,axes=(0,1),workers=3)
        phase=rfft2(rng.standard_normal(shape,dtype='f'),workers=3)
        phase/=np.maximum(abs(phase),1.e-8)
        phase[0,0]=0
        transform*=phase[...,None]
        if acc is None:
            acc=transform
        else:
            acc+=transform
    if acc is None:
        raise ValueError('Missing skin calibration')
    return irfft2(acc,s=shape,axes=(0,1),workers=3)*np.float32(np.sqrt(np.prod(shape)/len(patches)))


def deficit(target,current,extra,opt=OPT):
    return np.minimum(opt['gain_limit'],np.sqrt(np.maximum(0.,target**2-current**2))/np.maximum(1.e-8,extra))


def amend(image,name,ids,weight,delta,settings,opt=OPT):
    pigment,normal,lipid=settings
    a=image.copy()
    x=a.reshape(-1,*a.shape[2:])
    luminance,rough=opt['peak']
    if name=='albedo':
        x[ids]+=weight[:,None]*np.clip(pigment*delta[:,:3],-luminance,luminance)
    elif name=='roughness':
        x[ids]+=weight*np.clip(lipid*delta[:,3],-rough,rough)
    elif name=='film':
        x[ids,0]*=1.+weight*normal*.593
        x[ids,1]+=weight*lipid*.0068
    elif name=='pores':
        x[ids]*=1.+weight*normal*.422
    else:
        raise ValueError('Unknown material channel '+name)
    return np.clip(a,0.,1.,out=a)


def coordinate(p,opt=OPT):
    height,radius=opt['cylinder_mm']
    x,y,z=p.T
    return np.column_stack([radius*np.arctan2(z-height,abs(x)),y]).astype('f')


def donors(layers,valid,opt=OPT):
    """Find distinct windows; do not let a mole, beard or projected shadow seed all patches."""
    from .gloss import mean
    if not valid.any():
        raise Weak('No observed donor patches')
    step=opt['spacing_mm']
    window=max(23,int(round(opt['donor_side_mm']/step))|1)
    half=window//2
    values=np.where(valid[:,:,None],layers,0.).astype('f')
    centre=mean(values,valid,2.63/step)
    difference=values-centre
    scale=np.maximum(.0001,np.median(abs(difference[valid]),axis=0)*1.4826)
    factor=3.05*scale
    detail=factor*np.tanh(difference/factor)
    detail[~valid]=0.
    coverage=cv.boxFilter(valid.astype('f'),-1,(window,window),borderType=cv.BORDER_CONSTANT)
    candidates=coverage>=.941
    h,w=valid.shape
    if not candidates.any():
        raise Weak('Insufficient clean cheek support')
    distance=cv.distanceTransform(valid.astype('u1'),cv.DIST_L2,5)
    excess=cv.boxFilter((abs(difference[:,:,:3]).max(2)>.048).astype('f'),-1,(window,window))
    criterion=coverage-.27*excess+.086*np.minimum(1.,distance/half)
    yy,xx=np.ogrid[:h,:w]
    candidates&=(yy>=half)&(yy<h-half)&(xx>=half)&(xx<w-half)
    patches=[]
    windows=[]
    for j in range(opt['donor_count']):
        if not candidates.any():
            break
        y,x=np.unravel_index(np.argmax(np.where(candidates,criterion,-np.inf)),valid.shape)
        patches.append(detail[y-half:y+half+1,x-half:x+half+1].copy())
        windows.append(dict(column=x,row=y,fraction=coverage[y,x],outliers=excess[y,x]))
        candidates&=((yy-y)**2+(xx-x)**2)>(window*.392)**2
    if len(patches)<opt['minimum']['windows']:
        raise Weak('Too few measured windows')
    return patches,windows


def distribution(data,mask):
    if np.count_nonzero(mask)<64:
        raise Weak('No reference frequencies in a lateral band')
    centre=np.median(data[mask],axis=0)
    return np.median(abs(data[mask]-centre),axis=0)*1.4826


def texture(points,layers,observation,weights,sign,opt=OPT):
    from .gloss import mean
    from .raster import sample
    x,y,z=points.T
    a,b,c,d,e,h=opt['anchors']
    reference=(abs(x)>a)&(abs(x)<b)&(y>c)&(y<d)&(z>e)&(z<h)&(observation>opt['donor_threshold'])
    if (np.count_nonzero(reference)<opt['minimum']['donor'] or np.count_nonzero(weights)<
          opt['minimum']['target'] or np.any(x*sign<0.)):
        raise Weak('Missing independent support on one side')
    coords=coordinate(points,opt)
    dx=opt['spacing_mm']
    margin=opt['margin_mm']
    origin=np.floor(coords.min(0)-margin)
    uv=(coords-origin)/dx
    size=np.ceil(uv.max(0)[::-1]+margin/dx+1).astype(int)
    sites=np.rint(uv).astype(int)
    cells=sites[:,1]*size[1]+sites[:,0]
    def grid(values):
        return np.bincount(cells,weights=values,minlength=int(np.prod(size))).reshape(size).astype('f')
    total=grid(None)
    donor=grid(reference)
    measured=blur(donor,1.13)/np.maximum(.01,blur(total,1.13))>.992
    core=blur(total,.71)>.19
    img=np.stack([grid(t) for t in layers.T],2)/np.maximum(1.,total[:,:,None])
    known=np.stack([grid(t*reference) for t in layers.T],2)/np.maximum(1.,donor[:,:,None])
    known=mean(known,donor>0,.74)
    img=mean(img,total>0,.74)
    collection,windows=donors(known,measured,opt)
    field=synthesize(collection,size,opt['seed']+sign*591)
    coords_u=np.broadcast_to(np.arange(size[1],dtype='f')*dx+origin[0],size)
    region=(grid(weights)/np.maximum(1.,total)>.65)&core
    bins=np.arange(9.,55.,5.)
    valid=np.array([np.count_nonzero(region&(abs(coords_u-t)<5.))>265 for t in bins])
    bins=bins[valid]
    if len(bins)<3:
        raise Weak('Narrow side sampling area')
    def kernel(t):
        return region&(abs(coords_u-t)<5.)
    sources=np.array([distribution(img,measured)])
    details=np.zeros_like(field)
    records=[]
    last_raw,last_src,last_field=img,known,field
    for distance in opt['test_scales_mm']:
        fine=mean(img,core,distance/dx)
        proj=mean(known,measured,distance/dx)
        current=blur(field,distance/dx)
        src=distribution(last_src-proj,measured)
        influence=last_field-current
        noise=distribution(influence,region)
        estimates=last_raw-fine
        existing=np.array([distribution(estimates,kernel(u)) for u in bins])
        target=src*np.array(opt['cutoff'])
        gain=deficit(target,existing,noise,opt)
        factors=np.stack([np.interp(coords_u[0],bins,k) for k in gain.T],1).astype('f')
        details+=influence*factors[None]
        records.append(dict(mm=distance,reference=src,goal=target,measured=existing,
                      latitudes=bins,noise=noise,gain=gain))
        last_raw,last_src,last_field=fine,proj,current
    # Remove any first-order change in colour in the synthesized zone.
    details-=mean(details,core,4.6/dx)
    shift=sample(np.ascontiguousarray(details),uv[weights>0])
    shift-=np.average(shift,axis=0,weights=weights[weights>0])
    return shift,dict(hits=int(reference.sum()),reference_spread=sources[0],
           calibration=windows,bands=records,active=int(np.count_nonzero(weights)),
           dispersion=np.std(shift,0),origin_mm=origin,grid=size)


def materials(src):
    from .release_maps import channels
    maps=channels(src,read(src/'params.json')['material'])
    files={name:maps['base_color' if name=='albedo' else name] for name in ('albedo','pores','film','roughness')}
    if any(p.stem!=k for k,p in files.items()):
        raise Weak('Missing fitted cheek channels')
    return files


def checked(doc,path,sig):
    if doc['input']!=sig or doc['sha']!=digest(path):
        raise ValueError('Changed the registered lateral material')
    return doc


def make_field(src,lab,view=None,opt=OPT):
    from .build_data import maps_for_surface
    from .palpebral import map_data
    cv.setNumThreads(4)
    target=lab/'field.npz'
    file=lab/'field.json'
    sources=materials(src)
    sig=dict(geom=digest(src/'delta.npy'),maps={k:digest(p) for k,p in sources.items()},
        observation=digest(TEX/'observation.png'),version=src.name,settings=opt)
    if file.is_file():
        return checked(read(file),target,sig)
    lab.mkdir(exist_ok=True,parents=True)
    pos,valid,outer,_,_=maps_for_surface(src)
    raw=pos[valid]
    del pos
    x,y,z=raw.T
    region=(np.abs(x)>=34)&(np.abs(x)<85.)&(y>-65)&(y<61)&(z>14)&(z<99)&outer
    ids=np.flatnonzero(valid)[region]
    points=raw[region]
    del raw,x,y,z
    pts=np.unravel_index(ids,valid.shape)
    support=cv.imread(str(TEX/'observation.png'),cv.IMREAD_GRAYSCALE)[pts].astype('f')/255.
    margin=cv.distanceTransform(valid.astype('u1'),cv.DIST_L2,5)[pts]
    weight=domain(points,support,opt)*smooth((margin-3.5)/13.)
    layers=np.column_stack([map_data(sources[k])[pts] for k in ('albedo','roughness')])
    print('Skin profile',len(points),'out of view',int(np.count_nonzero(weight)),flush=True)
    delta=np.zeros_like(layers)
    charts=[]
    for sign in [-1,1]:
        roi=points[:,0]*sign>0
        shift,record=texture(points[roi],layers[roi],support[roi],weight[roi],sign,opt)
        delta[roi&(weight>0)]=shift
        charts.append(dict(record,sign=sign))
        print('Skin side',sign,'spectrum',record['hits'],np.round(record['dispersion'],6),flush=True)
    active=weight>0
    if not np.isfinite(delta).all() or (weight[support>=opt['support'][1]]!=0.).any():
        raise ValueError('Overlap with photographed features')
    # Save an independent physical grid for Cycles. Keep a margin around all bands.
    x,y,z=points.T
    probe=(np.abs(x)>40.)&(np.abs(x)<78.)&(z>24.)&(z<96.)&(y>-27.)&(y<13.)&(margin>2.)
    at=np.random.default_rng(opt['seed']).permutation(np.flatnonzero(probe))[:334870]
    tmp=target.with_suffix('.partial.npz')
    np.savez_compressed(tmp,index=ids[active].astype('i'),w=weight[active],delta=delta[active],
                  p=points[at],coverage=weight[at],observation=support[at])
    tmp.replace(target)
    write(file,dict(input=sig,sha=digest(target),charts=charts,name=target.relative_to(CP).as_posix(),
        active=int(active.sum()),protected=int((support>=opt['support'][1]).sum()),
        highest_active_observation=float(support[active].max()),proof_points=int(len(at)),
        limitation='Cylindrical sampling gives an approximate physical scale. Unobserved colours, film, relief weights and their spatial arrangement are inferred.'))
    return read(file)


def prepare(src,lab,view=None,opt=OPT):
    from .palpebral import map_data
    from .pigment_delta import export
    from .generate_textures import png
    data=make_field(src,lab,view,opt)
    recipe=lab/'field.json'
    sig=dict(field=digest(recipe),settings=opt['gains'])
    index=lab/'trials.json'
    sources=materials(src)
    if index.exists():
        result=read(index)
        if result['input']!=sig:
            raise ValueError('Misregistered lateral texture')
        for record in result['trials'][1:]:
            for key,proof in record['channels'].items():
                if (digest(CP/record['folder']/(key+'.png'))!=proof['sha'] or
                          proof['source']!=data['input']['maps'][key]):
                    raise ValueError('Changed texture for lateral study')
        return result
    with np.load(CP/data['name']) as field:
        ids,w,d=field['index'],field['w'],field['delta']
    mask=np.zeros((4096,4096),'f')
    mask.ravel()[ids]=w
    png(lab/'inferred.png',mask,16)
    trials=[dict(folder=(src if not j else lab/f'gain{j}').relative_to(CP).as_posix(),
                setting=setting,channels={},index=j) for j,setting in enumerate(opt['gains'])]
    for key,active in sources.items():
        old=map_data(active)
        for trial in trials[1:]:
            dst=CP/trial['folder']
            marker=dst/(key+'.json')
            if marker.exists():
                proof=read(marker)
                if (proof['source']!=data['input']['maps'][key] or digest(dst/(key+'.png'))!=proof['sha']):
                    raise ValueError('Invalid checkpoint for cheek material')
            else:
                corrected=amend(old,key,ids,w,d,trial['setting'],opt)
                proof=export(active.parent,dst,key,corrected)
                del corrected
            trial['channels'][key]=proof
        del old
        print('Profile variants',key,len(trials)-1,flush=True)
    write(index,dict(input=sig,trials=trials,mask=digest(lab/'inferred.png')))
    return read(index)


def expose(src,lab,base,direction,spec,trials,cpu=False):
    from .optical_series import check
    from .runtime import blender
    from .production_batches import on
    report=read(lab/'field.json')
    plan=dict(camera=direction,model=digest(src/'portrait.blend'),size=spec['size'],samples=spec['samples'],
            seed=spec['seed'],trials=trials,field=report['name'],sha=report['sha'],
            scripts={n:digest(ROOT/'scripts'/(n+'.py')) for n in
                ['probe_lateral_skin','publish','render','labial_light','studio']})
    config=base/'plan.json'
    if not config.exists():
        write(config,plan)
    if read(config)!=plan:
        raise ValueError('Different cheek measurements requested')
    status=base/'series.json'
    if not status.is_file():
        blender('Cheek variation '+direction,'probe_lateral_skin',base,file=src/'portrait.blend',log=base/'cycles.log')
    rows=read(status)
    if not check(base,rows):
        if cpu:
            raise ValueError('Unpaired devices in profile validation')
        with on('CPU'):
            return expose(src,lab,base/'cpu',direction,spec,trials,True)
    box=read(base/'crop.json')
    if (box['file']!=digest(base/'camera.npz') or box['input']!=digest(config)
          or not all(t['index']==z['trial'] and z['rays']==box['file'] for t,z in zip(trials,rows,strict=True))):
        raise ValueError('Mismatched lateral material or camera')
    return base


def controls(src,lab,view,opt=OPT):
    plan=prepare(src,lab,view,opt)
    spec=opt['probe']
    return [expose(src,lab,lab/'profile'/name,name,spec,plan['trials']) for name in spec['cameras']]


def screen_grid(points,z,observation,opt=OPT):
    step=opt['spacing_mm']*1.47
    uv=np.rint((points-points.min(0))/step).astype(int)
    shape=uv.max(0)[::-1]+1
    ids=uv[:,1]*shape[1]+uv[:,0]
    def mapping(val):
        return np.bincount(ids,weights=val,minlength=int(np.prod(shape))).astype('f').reshape(shape)
    count=mapping(None)
    depth=mapping(z)/np.maximum(1.,count)
    known=mapping(observation)/np.maximum(1.,count)
    use=(count>0)&(blur((count>0).astype('f'),5.)>.48)
    use[:12]=False
    use[-12:]=False
    ranges=[(34.,45.),(46.,58.),(59.,69.),(81.,91.)]
    bands=[use&(depth>l)&(depth<h) for l,h in ranges]
    bands[-1]&=known>=opt['donor_threshold']
    if min(int(g.sum()) for g in bands)<180:
        raise Weak('Not enough support to compare lateral skin')
    return dict(shape=shape,index=ids,step=step,count=count,bands=bands)


def contrast(values,grid,opt=OPT):
    from .gloss import mean
    shape=grid['shape']
    image=np.bincount(grid['index'],weights=values,minlength=int(np.prod(shape))).astype('f').reshape(shape)
    image/=np.maximum(grid['count'],1.)
    core=grid['count']>0
    last=mean(image,core,.60)
    energies=[]
    for r in opt['neighbourhood_mm']:
        level=mean(image,core,r/grid['step'])
        energies.append([distribution(last-level,idx) for idx in grid['bands']])
        last=level
    available=np.array(energies).T
    return dict(energy=available[:-1],anchor=available[-1],
            light=np.array([np.median(image[idx]) for idx in grid['bands']]))


def measure(base,actual,opt=OPT):
    safety=.00061
    levels=np.array(actual['energy'])
    reference=np.asarray(base['anchor'])
    ratio=(levels+safety)/(reference+safety)
    # Prefer slightly lower contrast toward the temple. The fully visible
    # medial cheek has direct texture evidence at these spatial scales.
    aim=opt['gate']['coverage']
    score=np.log(ratio/aim)
    change=np.max(abs(np.asarray(actual['light'])-base['light']))
    balance=float(np.mean(abs(score)@np.array([.27,.31,.29,.13])))
    drift=np.max(abs(np.array(actual['anchor'])-reference))
    return dict(loss=balance,average=np.mean(levels),peak=np.quantile(ratio,.92),
          tone=change,high=actual['high'],drift=drift,raw=actual)


def improved(base,trial,opt=OPT):
    g=opt['gate']
    return bool(trial['loss']<g['error']*base['loss'] and trial['tone']<g['change'] and
         trial['high']<g['high'] and trial['average']>g['minimum_energy']*base['average']
          and trial['peak']<max(g['tail'],base['peak']*1.035) and trial['drift']<opt['landmark_gap'])


def choose(profiles,opt=OPT):
    if len(profiles)<2 or len({len(p) for p in profiles})>1 or not profiles[0]:
        raise ValueError('A complete matched pair of cheek cameras is required')
    valid=[k for k in range(1,len(profiles[0])) if all(improved(p[0],p[k],opt) for p in profiles)]
    return min(valid,key=lambda k:sum(p[k]['loss']+p[k]['tone']*1.52 for p in profiles),default=0)


def inspect(lab,path,opt=OPT):
    from .feedback import load_rgb
    from .transport import LUMA
    from .generate_textures import png
    from .raster import sample
    plan=read(path/'plan.json')
    with np.load(path/'camera.npz') as z:
        xy=z['xy']
        ids=z['index']
    with np.load(lab/'field.npz') as z:
        xyz=z['p'][ids]
        grid=screen_grid(coordinate(xyz,opt),xyz[:,2],z['observation'][ids],opt)
    x,y,r,b=read(path/'crop.json')['bounds']
    if (np.any(xy.min(0)<[x+1,y+1]) or np.any(xy.max(0)>[r-2,b-2])):
        raise Weak('Off-frame skin projection')
    records=[]
    contact=[]
    for i,row in enumerate(read(path/'series.json')):
        file=path/f'{i:03d}.png'
        if row['sha']!=digest(file) or row['trial']!=plan['trials'][i]['index']:
            raise ValueError('Unexpected material plate')
        image=load_rgb(file)
        data=sample(image@LUMA,xy)
        rec=contrast(data,grid,opt)
        if not i:
            base=rec
            original=data
        rec['high']=float(np.quantile(abs(data-original),.99))
        result=measure(base,rec,opt)
        records.append(result)
        print(plan['camera'],row['trial'],'cheek',np.round([result[k] for k in
               ('loss','average','peak','tone','high','drift')],6),flush=True)
        contact.append(image[y:b,x:r])
    png(path/'comparison.png',np.vstack(contact))
    write(path/'bands.json',dict(input=digest(path/'series.json'),projection=digest(path/'camera.npz'),
        measures=records,settings=plan['trials'],plate=digest(path/'comparison.png')))
    return records


def verify(src,lab,mode,spec,opt=OPT):
    controls=read(lab/'trials.json')['trials']
    variants=[controls[k] for k in [0,mode]]
    checks=[]
    for name in spec['cameras']:
        path=expose(src,lab,lab/'verify'/name,name,spec,variants)
        rec=inspect(lab,path,opt)
        ok=improved(*rec,opt)
        checks.append(dict(camera=name,profile=rec,passed=ok,
                    source=digest(path/'bands.json'),report=(path/'bands.json').relative_to(CP).as_posix()))
        print('Independent light',name,ok,flush=True)
    return checks


def study(src,lab,view,opt=OPT):
    folders=controls(src,lab,view,opt)
    data=[inspect(lab,path,opt) for path in folders]
    choice=choose(data,opt)
    print('Lateral nominee',choice,flush=True)
    record=dict(field=digest(lab/'field.json'),trials=digest(lab/'trials.json'),
           initial=data,selected=choice,passed=False,checks=[])
    if choice:
        pairs=verify(src,lab,choice,opt['confirm'],opt)
        record.update(checks=pairs,passed=all(p['passed'] for p in pairs))
    write(lab/'review.json',record)
    return read(lab/'review.json')


def validate_outcome(report,opt=OPT):
    k=report['selected']
    trials=report['initial']
    checks=report['checks']
    if not report['passed'] or not k:
        return False
    if (choose(trials,opt)!=k or len(trials)!=len(opt['probe']['cameras']) or
             [m['camera'] for m in checks]!=opt['confirm']['cameras']):
        raise ValueError('Missing an independent cheek view')
    for record in checks:
        path=CP/record['report']
        if (not improved(*record['profile'],opt) or not record['passed']
                  or record['source']!=digest(path) or read(path)['measures']!=record['profile']
                  or read(path)['input']!=digest(path.parent/'series.json')
                  or [t['index'] for t in read(path)['settings']]!=[0,k]):
            raise ValueError('Mismatched independent cheek evidence')
    return True


def proposal(parent,folder,cfg,view):
    """Estimate cross-channel skin spectra from adjacent observed cheek areas. Fill missing bands in poorly observed regions, preserving measured complexion and markings. Check 45 and 90 degree angles under independent sampling on both sides."""
    from .pigment_delta import adopt
    import shutil
    lab=folder/'spectrum'/parent.name
    result=study(parent,lab,view)
    if not validate_outcome(result):
        raise Weak('Lateral texture failed a lighting or independent angle test')
    trial=read(lab/'trials.json')['trials'][result['selected']]
    files=materials(parent)
    for k,path in files.items():
        dst=folder/(k+'.png')
        if not dst.exists() or digest(dst)!=digest(path):
            shutil.copyfile(path,dst)
    proof={k:adopt(folder,parent,k,trial) for k in files}
    cfg['material']['epidermis'].update(map=(folder/'film.png').relative_to(CP).as_posix(),sha=proof['film']['sha'])
    cfg['native']=dict(surface_response=dict(channels=proof,choice=trial['index']))
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(channels=proof,selected=trial['index'],gains=trial['setting'],
        evidence=digest(lab/'review.json'),inferred=digest(lab/'inferred.png'),
        limitation='No side photos. Material checks estimate continuity, not identity, on the hidden side.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    record=read(folder/'changes.json')['updates']
    lab=folder/'spectrum'/parent.name
    test=read(lab/'review.json')
    if (record['evidence']!=digest(lab/'review.json') or not validate_outcome(test)
         or record['selected']!=test['selected'] or digest(lab/'inferred.png')!=record['inferred']
         or test['field']!=digest(lab/'field.json') or test['trials']!=digest(lab/'trials.json')):
        raise ValueError('Missing lateral surface evidence')
    for k,info in record['channels'].items():
        if digest(folder/(k+'.png'))!=info['sha']:
            raise ValueError('Changed lateral map')
    stats=consistency(parent,folder,before,after,['skin','cheek_left','cheek_right','head'])
    g=OPT['gate']
    rms=np.array([[t['regions'][k]['mae_rgb'] for k in ('skin','cheek_left','cheek_right')]
                  for t in (before,after)])
    ok=(np.all(rms[1]<=rms[0]*g['photo']) and stats['dino'][1]<=stats['dino'][0]*g['dino']
        and np.all(stats['delta_e'][1,:3]<stats['delta_e'][0,:3]+g['skin'])
        and stats['aligned'][1]>=stats['aligned'][0]-g['identity'])
    return bool(ok),dict(photo_mae=rms,profiles=test['checks'],**stats)


def main():
    from .revision import search
    return search('temple_light','lateral_skin','p205_cheek',proposal,criterion,
                 'front face bare_face right45 left45 right90 left90 skin',errors=(Weak,))


if __name__=='__main__':
    main()
