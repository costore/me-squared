"""Compare cheek-scale short-wave relief priors. No changes to measured pigmentation."""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,TEX,read,write,digest
from .regions import smooth
WORK=CP/'feedback'
OPT=read(ROOT/'configs/cheek-relief.json')


def normals(v):
    n=np.column_stack([v,np.ones(len(v),dtype=v.dtype)])
    return .5+.5*n/np.linalg.norm(n,axis=1,keepdims=True)


def slopes(image):
    n=2.*image-1.
    return n[:,:2]/np.maximum(.48,n[:,2:])


def compose(old,mold,weight,recipe,opt=OPT):
    """Blend surface slopes. The third parameter is reserved for a separate procedural strength map."""
    gain,release,pores=recipe
    if (not 0<=gain<=1. or not 0<=release<=1. or not 0<=pores<=1. or
            not np.all((weight>=0.)&(weight<=1.)) or not np.isfinite(mold).all() or
            mold.shape!=(len(old),2) or weight.shape!=(len(old),)):
        raise ValueError('Unbounded skin prior')
    out=old.copy()
    if not gain and not release:
        return out
    active=weight>0.
    original=slopes(old[active])
    v=original+weight[active,None]*(gain*mold[active]-release*original)
    v*=np.minimum(1.,opt['max_slope']/np.maximum(.0001,np.linalg.norm(v,axis=1,keepdims=True)))
    out[active]=normals(v)
    return out


def area(pos,lip,opt=OPT):
    if lip.shape!=(len(pos),):
        raise ValueError('Missing lip protection')
    x,y,z=pos.T
    def window(x,stops):
        a,b,c,d=stops
        return smooth((x-a)/(b-a))*smooth((d-x)/(d-c))
    a,b=opt['z_mm']
    return (window(abs(x),opt['x_mm'])*window(y,opt['y_mm'])*smooth((z-a)/(b-a))
             *(1.-smooth(lip/.23)))


def materials(src):
    from .release_maps import channels
    maps=channels(src,read(src/'params.json')['material'])
    return {name:maps[name] for name in ['micro_normal','pores']}


def slopes_on_surface(src,lab,opt=OPT):
    """Integrate the calibrated prior over this UV footprint, then reconstruct metrical gradients."""
    from .palpebral import map_data
    from .microrelief import tangent_normals
    from .build_data import maps_for_surface
    from .pigment_delta import export
    cv.setNumThreads(3)
    lab.mkdir(exist_ok=True,parents=True)
    library=CP/opt['field']
    source=library/'inferred_height.png'
    meta=library/'micro_detail.json'
    if not source.is_file() or not meta.is_file():
        raise Weak('No signed skin mold on this run')
    library_info=read(meta)
    if abs(library_info['height_range_mm']-opt['prior_height_mm'])>.00001:
        raise ValueError('Unregistered physical height scale')
    maps=materials(src)
    doc=lab/'trials.json'
    cfg=dict(settings=opt,geometry=digest(src/'delta.npy'),prior=digest(source),scale=digest(meta),
            materials={k:digest(v) for k,v in maps.items()})
    if doc.exists():
        stored=read(doc)
        if stored['input']!=cfg:
            raise ValueError('A changed mold or upper skin area owns the experiment')
        for item in stored['trials'][1:]:
            for key,value in item['channels'].items():
                if value['sha']!=digest(CP/item['folder']/(key+'.png')) or value['source']!=digest(maps[key]):
                    raise ValueError('Revised relief texture changed')
        return stored
    pos,valid,outer,_,_=maps_for_surface(src)
    x,y,z=pos[valid].T
    mask=(abs(x)>14.)&(abs(x)<68.)&(y>-26.)&(y<20.)&(z>45.)&outer
    idx=np.flatnonzero(valid)[mask]
    lip=cv.imread(str(TEX/'lip.png'),cv.IMREAD_GRAYSCALE).ravel()[idx].astype('f')/255.
    w=area(pos.reshape(-1,3)[idx],lip,opt)
    margin=cv.distanceTransform(valid.astype('u1'),cv.DIST_L2,5).ravel()[idx]
    w*=smooth((margin-opt['min_margin'])/opt['fade_margin'])
    available=w>.00005
    idx=idx[available]
    w=w[available]
    if len(idx)<9000 or not np.isfinite(w).all():
        raise Weak('No resolved cheek detail')
    height=(map_data(source)-.5)*opt['prior_height_mm']
    # Do not apply this displacement to the head. Its tangent derivative is the only new detail.
    derived=tangent_normals(pos,height,valid).reshape(-1,3)[idx]
    change=derived[:,:2]/np.maximum(.51,derived[:,2:])
    if not np.isfinite(change).all():
        raise ValueError('Unbounded signed gradient at UV chart')
    del pos,x,y,z
    base=map_data(maps['micro_normal'])
    pits=map_data(maps['pores'])
    shape=base.reshape(-1,3)
    prev=shape[idx]
    gain=pits.ravel()[idx]
    core=w>.85
    def stats(s):
        a=np.linalg.norm(s[core],axis=1)
        return dict(rms=np.sqrt(np.mean(a**2)),quantiles=np.percentile(a,[10,50,90,99]))
    print('Cheek samples',len(idx),'core',int(core.sum()),stats(slopes(prev)),stats(change),flush=True)
    rows=[dict(channels={},folder=src.relative_to(CP).as_posix())]
    measured=stats(change)
    history=[stats(slopes(prev))]
    for i,mix in enumerate(opt['mixes'][1:],1):
        dest=lab/'variants'/str(i)
        shape[idx]=compose(prev,change,w,mix,opt)
        pits.ravel()[idx]=gain*(1.-w*mix[2])
        if (not np.array_equal(base.reshape(-1,3)[idx],shape[idx]) or
              np.max(abs(pits.ravel()[idx]-gain))<.0001):
            raise ValueError('Material update was not written')
        revised=stats(slopes(shape[idx]))
        history.append(revised)
        proof={key:export(maps[key].parent,dest,key,data) for key,data in [('pores',pits),('micro_normal',base)]}
        rows.append(dict(folder=dest.relative_to(CP).as_posix(),channels=proof))
        print('Mold',i,'RMS',round(float(revised['rms']),6),flush=True)
    write(doc,dict(input=cfg,trials=rows,statistics=history,prior=measured,samples=len(w),
             rms_height_um=1000*np.std(height.ravel()[idx][core]),
             citation='A. Haro, B. Guenter and I. Essa, EGWR 2001. Geometry prior only.'))
    return read(doc)


class Weak(ValueError):
    pass


MACRO=read(ROOT/'configs/macro-relief.json')


def expose(src,dest,plans,area,seed,samples,cpu=False):
    from .optical_series import check
    from .runtime import blender
    from .production_batches import on
    request=dict(size=MACRO['width'],model=digest(src/'portrait.blend'),rect=area,
            samples=samples,seed=seed,trials=plans,scripts={n:digest(ROOT/'scripts'/(n+'.py'))
                     for n in ['probe_cheek_relief','macro_tilt','labial_light','publish','studio','render','plates']},
            camera=digest(ROOT/'configs/macro-tilt.json'))
    doc=dest/'plan.json'
    if not doc.is_file():
        write(doc,request)
    if read(doc)!=request:
        raise ValueError('Different skin chart or camera')
    if not (dest/'series.json').exists():
        blender('Cheek mold chart','probe_cheek_relief',dest,file=src/'portrait.blend',log=dest/'cycles.log')
    rows=read(dest/'series.json')
    if not check(dest,rows):
        if cpu:
            raise ValueError('Mixed exposure devices')
        with on('CPU'):
            return expose(src,dest/'cpu',plans,area,seed,samples,True)
    for item,t in zip(rows,plans,strict=True):
        if (item['focus']!=rows[0]['focus'] or item['stop']!=rows[0]['stop']
            or item['channels']!=t['channels'] or item['recipe']!=t['recipe'] or
            item['samples']!=samples or item['seed']!=seed or not item['denoise']):
            raise ValueError('Different recipe, sampling or lens')
    return dest


def plans(lab,idx=None):
    data=read(lab/'field/trials.json')
    truth=read(lab/'physical/trials.json')
    items=data['trials']
    keys=list(range(len(items))) if idx is None else [0,idx]
    current=[dict(items[k],recipe=k) for k in keys]
    return [*current,dict(truth['trials'][1],recipe=-1)]


def batch(src,folder,trials,k,opt=OPT):
    from .production_batches import on
    area=MACRO['regions'][k]
    samples=opt['confirm_samples' if k else 'probe_samples']
    seed=opt['confirm_seed' if k else 'probe_seed']+k*13
    def draw(base,cpu=False):
        return [expose(src,base/str(delta),trials,area,seed+delta,samples,cpu)
                   for delta in MACRO['shifts']]
    group=draw(folder)
    a,b=[read(t/'series.json')[0] for t in group]
    if a['device']!=b['device']:
        with on('CPU'):
            group=draw(folder/'paired',True)
            a,b=[read(t/'series.json')[0] for t in group]
    if (a['seed']==b['seed'] or any(a[key]!=b[key] for key in
                  ('position','lens','device','samples','focus','stop'))):
        raise ValueError('Unpaired macro exposures')
    return group


def pilot(src,folder,view=None,opt=OPT):
    lab=folder.parent.parent
    slopes_on_surface(src,lab/'field',opt)
    slopes_on_surface(src,lab/'physical',dict(opt,mixes=[[0,0,0],[1.,1.,1.]]))
    return batch(src,folder/'test',plans(lab),0,opt)


def relate(pairs,opt=MACRO):
    """Fit reproducible band energies. Phase of another subject's relief is not a target."""
    from .grain_study import OPT as bands
    if (len(pairs)<3 or any(v.shape!=pairs[0].shape or v.ndim!=3 or len(v)!=2
            or min(v.shape[1:])<72 or not np.isfinite(v).all() for v in pairs)):
        raise ValueError('Two registered macro samples per material are required')
    def blur(x,s):
        return cv.GaussianBlur(x,(0,0),s)
    base=pairs[0].mean(0)
    change=abs(base-blur(base,3.6))
    weight=smooth((.044-cv.dilate(change,np.ones((7,7),'u1')))/.026)[18:-18,18:-18].astype('d')
    if np.mean(weight)<.34:
        raise Weak('Occlusion, hair or steep features cover the skin crop')
    weight/=np.sum(weight)
    def mean(t):
        return float(np.sum(t*weight))
    def describe(pair):
        powers=[]
        reliable=[]
        noise=[]
        for l,h in bands['bands_px']:
            a,b=[(blur(im,l)-blur(im,h))[18:-18,18:-18] for im in pair]
            a,b=a-mean(a),b-mean(b)
            energy=mean(a*b)
            coherence=energy/max(1.e-13,mean(a*a)**.5*mean(b*b)**.5)
            reliable.append(coherence)
            powers.append(max(1.e-13,energy))
            noise.append(.5*mean((a-b)**2))
        drift=blur(.5*(pair[0]+pair[1])-base,3.7)[18:-18,18:-18]
        return dict(power=np.array(powers),repeat=np.array(reliable),stochastic=noise,
                delta=np.sqrt(mean(drift**2)))
    scores=list(map(describe,pairs))
    target=scores[-1]
    if min(target['repeat'])<.12:
        raise Weak('Surface prior is unresolved at this lens and sample budget')
    w=np.asarray(opt['weights'])*np.maximum(.05,target['repeat'])
    for k in scores:
        ratio=np.sqrt(k['power']/target['power'])
        distance=np.average(abs(np.log(ratio)),weights=w)
        good=(k['delta']<=opt['low_delta'] and np.all(k['repeat']>.10)
            and np.average(k['repeat'],weights=w)>=opt['minimum_fidelity']*np.average(
                  scores[0]['repeat'],weights=w))
        k.update(ratio=ratio,distance=distance,qualified=bool(good))
    return scores


def choose(rows,field,opt=MACRO):
    candidates={}
    a,b=opt['normal_budget']
    ref=field['prior']['rms']
    for i,row in enumerate(rows):
        if not i:
            continue
        rms=field['statistics'][i]['rms']/ref
        if (row['qualified'] and row['distance']<rows[0]['distance']*opt['closeness']
              and a<rms<b):
            candidates[i]=row['distance']+.08*abs(np.log(rms))+row['delta']
    return min(candidates,key=candidates.get) if candidates else None


def retain(first,second,opt=MACRO):
    pairs=[first,second]
    return bool(all(r[1]['qualified'] and r[1]['distance']<=opt['max_loss']*r[0]['distance'] for r in pairs)
          and sum(r[1]['distance'] for r in pairs)<sum(r[0]['distance'] for r in pairs)*opt['closeness'])


def metrics(folder,paths):
    from .transport import LUMA
    from .feedback import load_rgb
    from .generate_textures import png
    rows=read(paths[0]/'series.json')
    images=[np.stack([load_rgb(t/f'{i:03d}.png') for t in paths]) for i in range(len(rows))]
    scores=relate([v@LUMA for v in images])
    for item,row in zip(scores,rows,strict=True):
        item.update(recipe=row['recipe'])
        print('Transmitted fine relief',row['recipe'],np.round([item['distance'],item['delta'],
              *item['ratio'],np.mean(item['repeat'])],6),item['qualified'],flush=True)
    png(folder/'comparison.png',np.vstack([np.mean(pair,axis=0) for pair in images]))
    write(folder/'macro.json',dict(data=scores,measurements=[digest(t/'series.json') for t in paths]))
    return scores[:-1]


def signed(old,new,opt=MACRO):
    g=opt['gate']
    def guard(a,b):
        return (all(b[k]<=a[k]*g['photo'] for k in ('residual','prior_error'))
              and b['contrast']>=a['contrast']*opt['preserve_detail']
              and b['contrast']<=max(1.06,a['contrast']*1.018)
              and abs(b['drift']-a['drift'])<=.0014)
    return len(old)==len(new)==2 and all(guard(a,b) for a,b in zip(old,new))


def mask(view):
    from .evaluate import sample_regions
    from .transport import LUMA
    from .codec_prior import BASE
    regions=sample_regions(view)
    y,x=np.mgrid[:view['rgb'].shape[0],:view['rgb'].shape[1]]
    px=view['row']['face_width_px']/710.
    low=view['pts'][168,1]+82.*px
    high=view['pts'][2,1]+60.*px
    valid=regions['skin']&(y>=low)&(y<high)
    weights=[]
    for key in ['cheek_left','cheek_right']:
        w=valid&regions[key]
        if w.sum()<1300:
            raise Weak('No resolved cheek skin')
        weights.append(smooth(cv.distanceTransform(w.astype('u1'),cv.DIST_L2,5)/(7.*px)))
    a=np.maximum(*weights)>0.
    i,j=np.nonzero(a)
    box=[int(max(0,j.min()-18)),int(max(0,i.min()-18)),
        int(min(a.shape[1],j.max()+19)),int(min(a.shape[0],i.max()+19))]
    source=np.log(np.maximum(.04,view['rgb'].astype('f')@LUMA/255.))
    goal=source
    if (BASE/'prior.json').exists():
        d=read(BASE/'prior.json')
        if d['active'] and d['photo']==view['row']['sha256'] and digest(BASE/'guidance.npz')==d['sha']:
            with np.load(BASE/'guidance.npz') as z:
                goal=source+.65*np.log(np.maximum(.045,z['guide'])/np.maximum(.045,z['luma']))
    return box,source,goal,weights,px


def captured(src,lab,view,trials,opt=MACRO):
    from .pigment_delta import capture
    from .feedback import load_rgb
    from .skin_phase import measure
    from .transport import LUMA
    box,source,goal,weights,px=mask(view)
    path=capture(src,lab,view,trials,box,opt['native_seed'],opt['native_samples'],conditions=((False,False),))
    rows=[]
    for j in range(2):
        rgb=load_rgb(path/f'{j:03d}.png')
        actual=np.log(np.maximum(.04,rgb@LUMA))
        rows.append([measure(source,goal,actual,w,px) for w in weights])
    print('Registered cheeks',np.round([[r['residual'],r['prior_error'],r['contrast'],r['drift']]
                 for t in rows for r in t],6),flush=True)
    return dict(checks=rows,verified=signed(*rows),digest=digest(path/'series.json'))


def study(parent,folder,view,opt=OPT):
    src=WORK/read(WORK/'skin_gradient.json')['best']
    lab=folder.parent.parent
    exam=lab/'panel'/src.name
    for key,p in materials(src).items():
        if (digest(materials(parent)[key])!=digest(p) or
                 digest(src/'delta.npy')!=digest(parent/'delta.npy')):
            raise Weak('The calibration applies to a different cheek')
    results=pilot(src,exam,view,opt)
    scores=metrics(exam/'test',results)
    field=read(lab/'field/trials.json')
    idx=choose(scores,field)
    decision=dict(choice=idx,passed=False,source=src.name,train=digest(exam/'test/macro.json'),
                  field=digest(lab/'field/trials.json'),prior=digest(lab/'physical/trials.json'))
    print('Proposed cheek transfer',idx,flush=True)
    if idx is not None:
        rows=[]
        for k in (1,2):
            test=folder/str(k)
            exposures=batch(parent,test,plans(lab,idx),k,opt)
            rows.append(metrics(test,exposures))
        decision.update(validation=rows)
        if retain(*rows):
            evidence=captured(parent,folder/'photo',view,plans(lab,idx)[:2])
            decision.update(passed=evidence['verified'],evidence=evidence)
    write(folder/'decision.json',decision)
    return decision


def proposal(parent,folder,cfg,view):
    """Replace part of the procedural cheek finish with measured short-wave slope statistics. Preserve both original cheeks, pigment and all macro-scale normals. Recheck the transmitted power on two new 4K regions and the full image."""
    from .pigment_delta import adopt
    import shutil
    lab=folder/'verify'/parent.name
    verdict=study(parent,lab,view)
    if not verdict['passed']:
        raise Weak('Measured slope transfer did not jointly pass macro and photographic gates')
    trial=read(folder/'field/trials.json')['trials'][verdict['choice']]
    checks={}
    for key,path in materials(parent).items():
        target=folder/(key+'.png')
        if not target.is_file() or digest(path)!=digest(target):
            shutil.copyfile(path,target)
        checks[key]=adopt(folder,parent,key,trial)
    info=cfg['material']['epidermis']['detail']
    info.update(map=(folder/'micro_normal.png').relative_to(CP).as_posix(),
                sha=checks['micro_normal']['sha'],molds=True)
    cfg['native']=dict(surface_response=dict(channels=checks,choice=verdict['choice']))
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(source=parent.name,choice=verdict['choice'],channels=checks,
              evidence=digest(lab/'decision.json'),provenance='A. Haro, B. Guenter and I. Essa, EGWR 2001. Synthesised subpixel relief. No measured subject pores or imported color.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    log=read(folder/'changes.json')['updates']
    doc=folder/'verify'/parent.name/'decision.json'
    decision=read(doc)
    if (log['evidence']!=digest(doc) or not decision['passed'] or log['choice']!=decision['choice']
          or decision['field']!=digest(folder/'field/trials.json')
          or decision['prior']!=digest(folder/'physical/trials.json')
          or decision['train']!=digest(folder/'panel'/decision['source']/'test/macro.json')
          or not retain(*decision['validation']) or not signed(*decision['evidence']['checks'])
          or digest(parent/'albedo.png')!=digest(folder/'albedo.png')):
        raise ValueError('Unverified relief projection')
    for name,path in materials(folder).items():
        if digest(path)!=log['channels'][name]['sha']:
            raise ValueError('Unverified measured material')
    regions=['cheek_left','cheek_right','skin','head']
    stats=consistency(parent,folder,before,after,regions)
    g=MACRO['gate']
    errors=np.array([[t['regions'][k]['mae_rgb'] for k in regions[:3]] for t in (before,after)])
    ok=(np.all(errors[1]<=errors[0]*g['photo']) and stats['dino'][1]<=stats['dino'][0]*g['dino']
          and np.all(stats['delta_e'][1,:3]<=stats['delta_e'][0,:3]+g['colour'])
          and stats['aligned'][1]>=stats['aligned'][0]-g['identity']
          and after['loss']<=before['loss']*g['max_loss'])
    return bool(ok),dict(regional_error=errors,macro=decision['validation'],**stats)


def main():
    from .revision import search
    return search('fold_balance','cheek_relief','p210_mold',proposal,criterion,
                  'front face right45 left45 skin bare_face',errors=(Weak,))


if __name__=='__main__':
    main()
