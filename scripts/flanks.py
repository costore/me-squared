"""Recover focused studio emitters from the two shoulders of an optical shadow."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
import cv2 as cv
from .common import CP,ROOT,read,write,digest
from . import spotlight,rim_light
from .feedback import WORK,load_rgb
from .practicals import sections,scan,to_linear,to_display
from .transport import LUMA
from .regions import blur

OPT=read(ROOT/'configs/flanks.json')


class NoBeam(ValueError):
    pass


def irradiate(points,lamps,focus,opening,visible):
    """Approximate a Cycles disk's spread via angle of incidence. Actual powers use real EXRs."""
    if not .1<opening<=180.:
        raise ValueError('Invalid opening')
    incoming=points[None]-lamps[:,None]
    axis=focus[None]-lamps
    axis/=np.maximum(1.e-9,np.linalg.norm(axis,axis=1,keepdims=True))
    parallel=np.einsum('bek,bk->be',incoming,axis)
    offset=np.linalg.norm(incoming-axis[:,None]*parallel[...,None],axis=2)
    delta=offset/np.maximum(parallel,1.e-7)/np.tan(.5*np.deg2rad(opening))
    return np.clip(1.-delta,.0,1.)*visible


def centre(values,w):
    return values-np.sum(values*w,axis=-1,keepdims=True)/np.maximum(.00001,np.sum(w,axis=-1,keepdims=True))


def residual(reference,frame,weight):
    delta=np.log((reference+.072)/(frame+.072))
    return centre(delta,weight)


def beam_rank(fields,target,weight):
    f=centre(fields,weight)
    x=np.sum(weight*f*target,axis=(1,2))
    z=np.sum(weight*f*f,axis=(1,2))
    # Disfavor light that is lost completely at grazing incidence.
    return x/np.sqrt((z+.000025*weight.sum())*(np.sum(weight*target**2)+.000001))


def select(fields,target,weight,count,correlation):
    """Pursue complementary physically measured directions with nonnegative contributions."""
    from scipy.optimize import nnls
    cols=centre(fields,weight).reshape(len(fields),-1)*np.sqrt(weight.ravel())[None]
    goal=(target*np.sqrt(weight)).ravel()
    n=np.linalg.norm(cols,axis=1)
    unit=cols/np.maximum(.00001,n[:,None])
    norm=np.sqrt(n*n+.000059*np.sum(weight))
    active=np.ones(len(cols),bool)
    left=goal.copy()
    ids=[]
    for _ in range(count):
        score=(cols@left)/norm
        score[~active]=-1.
        j=int(np.argmax(score))
        if score[j]<=max(.000001,.014*np.linalg.norm(goal)):
            break
        ids.append(j)
        active&=(unit@unit[j])<correlation
        active[j]=False
        a=cols[ids].T.astype('d')
        left=goal-a@nnls(a,goal)[0]
    return ids


def grouped(lamps):
    """Split the existing fill by side, brightness, extent and previous beam stop."""
    result=[]
    for ids in spotlight.group(lamps):
        buckets={}
        for i in ids:
            obj=lamps[i]
            if obj['position'] is None:
                k='world'
            elif 'spread' in obj:
                k='projected'
            else:
                v=np.array(obj['position'])-obj['target']
                k=(int(v[0]>0),int(v[2]/np.linalg.norm(v)>.856),int(obj['diameter']>.089))
            buckets.setdefault(k,[]).append(i)
        result.extend(buckets.values())
    return result


def conserve(fixed,fields,prior,actual):
    """Register measured responses at the actual scene without redefining the new beams."""
    active=prior>0.
    estimate=np.einsum('hwci,i->hwc',fields,prior)
    ambient=np.maximum(.0,np.minimum(fixed,actual))
    share=np.divide(actual-ambient,estimate,out=np.zeros_like(ambient),where=estimate>1.e-9)
    values=fields.copy()
    values[...,active]*=np.minimum(share,1.71)[...,None]
    total=np.einsum('hwci,i->hwc',values,prior)
    return np.maximum(.0,actual-total),values


def spread(x,factors):
    from scipy.ndimage import gaussian_filter1d
    return [gaussian_filter1d(x,sigma,axis=-1) for sigma in factors]


def acquire(parent,lab,view,opt=OPT):
    from .runtime import blender
    traces=rim_light.trace(parent,lab,view)
    batch=lab/'exposures'
    batch.mkdir(exist_ok=True,parents=True)
    cfg=read(parent/'params.json')
    original=cfg['light']['calibrated']
    path=batch/'lights.json'
    if not path.exists():
        positions,summary,directions=layout(parent,lab,view,opt)
        lamps=[rim_light.beam(row['incident'],row['focus'],row['width'],row['degrees']) for row in positions]
        if len(lamps)<4:
            raise NoBeam('No useful angular support at the cheek')
        print('Exposure bank',len(lamps),'new sources',flush=True)
        write(path,dict(scene=digest(parent/'portrait.blend'),settings=opt,trace=traces,
             original=original,blocks=grouped(original),emitters=lamps,
             selected=positions,diagnostic=summary,examined=directions))
    spec=read(path)
    if spec['settings']!=opt or spec['trace']!=traces or spec['scene']!=digest(parent/'portrait.blend'):
        raise ValueError('Stale measured receiver')
    if not (batch/'results.json').exists():
        blender('Oblique lamp transport','probe_spot',batch,file=parent/'portrait.blend',log=batch/'cycles.log')
    return batch


def candidates(x,y,u,ref,prev,weights,points,irr,occ,valid,lamps,index,count,opt):
    """Search multiple beams through either shoulder with physically fixed occluders."""
    h,w=weights.shape
    diff=residual(ref,prev,weights)
    lit=(1.-opt['occlusion_mix']*occ.astype('f'))*irr
    norm=np.maximum(.1,irr.max(axis=(1,2)))
    lit/=norm[:,None,None]
    probes=spread(lit,opt['convergence'])
    labels=np.linspace(0.,1.,h)
    actions=[]
    rows=[]
    for point in opt['positions']:
        taper=np.exp(-.5*((labels-point)/.173)**2)
        wt=weights*taper[:,None]
        for distance in opt['flanks']:
            region=np.exp(-.5*((u-distance)/.32)**2)
            focus_weights=taper[:,None]*region*valid
            if focus_weights.sum()<1.:
                continue
            focus=np.average(points.reshape(-1,3),axis=0,weights=focus_weights.ravel())
            local=[]
            for pred in probes:
                local.append(beam_rank(pred,diff,wt))
            # Include complementary directions as well as the maxima near a single arc.
            score=np.maximum(*local)
            top=rim_light.select(lamps,score,opt['number_per_interval'],3.1)
            dirs=np.array([lamps[i]['position'] for i in top])
            for width,angle in opt['sources']:
                for pidx,field in enumerate(probes):
                    f=irradiate(points.reshape(-1,3),dirs,focus,angle,field[top].reshape(len(top),-1))
                    f=f.reshape(len(top),h,w)
                    valid_flux=f*valid
                    size_px=(np.sum(valid_flux,axis=(1,2))**2/np.maximum(1.e-12,np.sum(valid_flux**2,axis=(1,2))))
                    for j,i in enumerate(top):
                        if size_px[j]<.029*h*w:
                            continue
                        candidate=dict(incident=lamps[i],focus=focus,width=width,degrees=angle,
                             target_index=index,point=point,local=distance,visibility_pixels=size_px[j],angular=pidx)
                        actions.append(candidate)
                        rows.append(f[j])
    if not rows:
        raise NoBeam('No visible surface at the requested elevation')
    fields=np.stack(rows)
    order=select(fields,diff,weights,count,opt['correlation'])
    rank=beam_rank(fields,diff,weights)
    chosen=[dict(actions[i],correlation=rank[i]) for i in order]
    return chosen,len(rows)


def layout(parent,folder,view,opt):
    marks=view['ann']['cast_shadow_bands']
    scene=load_rgb(parent/'matched.png',view['rgb'].shape[1::-1])@LUMA
    photo=view['rgb'].astype('f')@LUMA/255.
    previous=read(folder/'spec.json')
    lamps=previous['layout']
    sites=np.load(folder/'receiver.npy')
    h,w=sites.shape[:2]
    records=[]
    emitted=[]
    total=0
    with np.load(folder/'angular.npz') as bank:
        irr=bank['irradiance'].reshape(len(lamps),h,w).astype('f')
        occ=bank['occlusion'].reshape(len(lamps),h,w)
        ok=bank['visible'].reshape(h,w)
        points=bank['points'].reshape(h,w,3)
    start=0
    for i,maximum in zip(opt['angles'],opt['maxima'],strict=True):
        xy,weight,u,_=sections([marks[i]],1.)
        lines=np.s_[start:start+len(xy)]
        start+=len(xy)
        if not np.allclose(xy,sites[lines]):
            raise ValueError('Changed target coordinates')
        valid=ok[lines]
        # Reserve whole arc segments so their centre and flanks all stay
        # out of the angular screen and the subsequent flux inverse problem.
        hold=rim_light.withheld(marks,i)
        wt=weight*valid*(~hold[:,None])
        ref,prev=scan(photo,xy),scan(scene,xy)
        best,n=candidates(xy[...,0],xy[...,1],u,ref,prev,wt,points[lines],irr[:,lines],occ[:,lines],
                       valid,lamps,i,maximum,opt)
        for row in best:
            if not any(action['incident']==row['incident'] and action['width']==row['width']
                   and np.allclose(action['focus'],row['focus']) for action in emitted):
                emitted.append(row)
        records.append(dict(region=i,profiles=len(xy),held=int(hold.sum()),estimated=len(best),candidates=n))
        total+=n
    return emitted,records,total


def unit_cut(u,w,lines,num):
    """Normalised radiometric contrast operators for each separate arc."""
    upper=w*(abs(u)>.69)
    core=w*(abs(u)<.23)
    border=upper.sum(1)
    middle=core.sum(1)
    out=np.zeros((num,*w.shape))
    per=upper/np.maximum(.00001,border[:,None])-core/np.maximum(.00001,middle[:,None])
    for i in range(num):
        m=np.minimum(border,middle)*(lines==i)
        if m.sum()<=0.:
            raise NoBeam('No reliable arc and shoulders')
        out[i]=per*(m/m.sum())[:,None]
    return out


def loss(theta,data,pressure,opt=OPT):
    """Differentiate emitter gains through gamma, CIE Lab and shadow contrast."""
    from .irradiance import display,pseudo_huber,spectrum,profiles
    from .spectral_balance import colour,distance,patch_cost
    x=theta.reshape(-1,4)
    gains,pull=spectrum(x,opt['spectrum'])
    radiance=data['fixed']+np.einsum('nci,ic->nc',data['field'],gains)
    img,jac=display(radiance,data['gamma'],data['exposure'])
    w=data['points']
    n=len(w)
    gradient=np.zeros_like(img)
    rgb=img[:n]
    raw=data['reference']
    lab,reverse=colour(rgb)
    diff=lab-data['lab']
    a,da=distance(diff,w,.031)
    b,db=patch_cost(diff,w,data['patch'],.025)
    c,dc=pseudo_huber(rgb-raw[:n],w[:,None]/3.,.048)
    value=a+.81*b+.76*c
    gradient[:n]=reverse(da+.81*db)+.76*dc
    masks=data['arc_weight']
    grey=(img[n:]@LUMA).reshape(masks.shape)
    ref=(raw[n:]@LUMA).reshape(masks.shape)
    gaps=grey-ref
    step,d1=profiles(gaps,masks,data['u'])
    shape,d2=profiles(np.log((grey+.097)/(ref+.097)),masks,data['u'])
    lines=data['lines']
    delta=np.sum(lines*gaps[None],(1,2))
    q=np.asarray(opt['line_weights'])
    # Each angle has a separate centre. Match both even if the wider
    # shadow has more pixels. Keep far tails bounded by Charbonnier loss.
    norm=np.hypot(.036,delta)
    weight=.036*q/len(q)
    r=weight@(norm-.036)
    dr=np.einsum('i,ijk->jk',weight*delta/norm,lines)
    value+=pressure*(step+.246*shape+.572*r)
    gradient[n:]=pressure*(d1+.246*d2/(grey+.097)+.572*dr).ravel()[:,None]*LUMA
    exposure=2.**data['exposure']
    overflow=np.maximum(.0,radiance[:n]*exposure-.933)
    value+=.116*np.sum(w[:,None]*overflow**2)
    channel=gradient*jac
    channel[:n]+=.232*exposure*w[:,None]*overflow
    grad=pull(np.einsum('nci,nc->ic',data['field'],channel))
    # Coefficients on the old lighting are relative. New lights enter
    # at zero watts and their spectra start with a neutral prior.
    strength=np.where(data['initial']>0,opt['regularization'],opt['ridge_light'])
    drift=x[:,0]-data['initial']
    value+=np.sum(strength*drift**2)+.0000024*np.sum(x[:,1:]**2)
    grad[:,0]+=2.*drift*strength
    grad[:,1:]+=.0000048*x[:,1:]
    return value,grad.ravel()


def pick(start,rows,opt=OPT):
    limits=opt['guards']
    def cost(b):
        return (b['error']+52.*b['shadow']+51.*b['broad']+128.*b['absolute']+3.35*b['lab']+69.*b['chroma'])
    def allowed(z):
        return (not np.any(np.asarray(z['dark'])<np.asarray(start['dark'])-limits['other_band'])
                and z['error']<start['error']*limits['decrease']
                and z['shadow']<start['shadow']*.996
                and z['broad']<=start['broad']*limits['broad']
                and z['absolute']<start['absolute']*limits['single']
                and z['lab']<=start['lab']+limits['color']
                and z['chroma']<=start['chroma']*1.045 and z['clip']<=start['clip']+.0011
                and cost(z)<cost(start))
    return min([i for i,z in enumerate(rows) if allowed(z)],key=lambda j:cost(rows[j]),default=None)


def prepare(parent,view,folder,opt=OPT):
    from . import spectral_balance as sb
    from .evaluate import sample_regions
    from .shadow_constraints import operator
    cv.setNumThreads(5)
    cfg=read(parent/'params.json')
    a,F,prior,spec=spotlight.exposures(folder)
    if len(spec['original'])!=len(cfg['light']['calibrated']) or spec['original']!=cfg['light']['calibrated']:
        raise ValueError('Unequal incident field')
    size=a.shape[1::-1]
    camera=cfg['camera']
    current=load_rgb(parent/'matched.png',size)
    raw=to_linear(current,camera['gamma'],camera['exposure'])
    base=prior[:,0].astype('f')
    fixed,field=conserve(a,F,base,raw)
    del F
    skin=cv.resize(sample_regions(view)['skin'].astype('f'),size,interpolation=cv.INTER_AREA)
    sites=spotlight.prepare(view,a,opt)
    iy,ix=np.unravel_index(sites['sites'],a.shape[:2])
    if np.any(sites['tile'][iy,ix]):
        raise ValueError('Sampling includes held light blocks')
    weights=sites['weights']*(.35+1.48*skin[iy,ix])
    sites['weights']=weights/weights.sum()
    obj=spotlight.organize(sites,fixed,field)
    step=max(2,int(29*sites['px']))
    num=len(weights)
    bands=view['ann']['cast_shadow_bands']
    mapping=[]
    for i,mark in enumerate(bands):
        number=len(sections([mark],1.)[0])
        mapping.extend([opt['angles'].index(i) if i in opt['angles'] else -1]*number)
    training=np.array(mapping)[~sites['check']]
    obj.update(lab=sb.colour(obj['reference'][:num])[0],gamma=camera['gamma'],exposure=camera['exposure'],
               lines=unit_cut(obj['u'],obj['arc_weight'],training,len(opt['angles'])),
               patch=iy//step*(1+size[0]//step)+ix//step,initial=base)
    check=sites['check']
    region=dict(weight=sites['visible'],hold=sites['tile'],xy=sites['arcs'][check],
                mask=sites['strip'][check],u=sites['u'],scale=sites['px'],skin=skin*sites['tile'])
    operator_mask=operator([bands[k] for k in opt['angles']],size,size[0]/view['rgb'].shape[1])
    beta=np.array(opt['line_weights'])
    original=sites['target']
    def contrast(rgb):
        return 255.*np.einsum('bhw,hw->b',operator_mask,rgb@LUMA)
    reference=contrast(original)
    def judge(value):
        delta=contrast(value)
        return dict(**sb.score(original,value,region),dark=delta,error=np.average(abs(reference-delta),weights=beta))
    def predict(power):
        flux=fixed+np.einsum('hwci,ic->hwc',field,power.astype('f'))
        return to_display(flux,camera['gamma'],camera['exposure'])
    return obj,spec,judge,predict,current,reference


def solve(data,pressure,prior=None,restrict=None,opt=OPT):
    from scipy.optimize import minimize
    initial=data['initial']
    n=len(initial)
    if prior is None:
        prior=np.zeros((n,4))
        prior[:,0]=initial
    bounds=[]
    tint=opt['spectrum']
    for i,legacy in enumerate(initial):
        if restrict is not None and not legacy and i not in restrict:
            bounds.extend([(0.,0.)]*4)
            continue
        power=(opt['lower'],opt['upper']) if legacy else (0.,opt['control_cap'])
        bounds.extend([power]+[(-1.,1.)]*3)
    q=minimize(loss,prior.ravel().copy(),args=(data,pressure,opt),jac=True,bounds=bounds,
          method='L-BFGS-B',options=dict(ftol=5.e-11,gtol=8.e-9,maxcor=18,maxiter=opt['iterations']))
    if not np.isfinite(q.x).all() or not np.isfinite(q.fun):
        raise NoBeam('Unstable angular solution')
    return q.x.reshape(-1,4),dict(status=q.message,iterations=q.nit,objective=q.fun)


def simulate(parent,lab,view,opt=OPT,out=None):
    from .irradiance import spectrum
    from .generate_textures import png
    out=out or lab/'recovery'
    out.mkdir(exist_ok=True,parents=True)
    transport=lab/'exposures'
    obj,job,judge,predict,current,goal=prepare(parent,view,transport,opt)
    baseline=judge(current)
    origin=obj['initial']
    x=np.zeros((len(origin),4))
    x[:,0]=origin
    result=[]
    stamp=dict(appearance=digest(parent/'matched.png'),basis=digest(transport/'results.json'),opt=opt)
    def show(i,row):
        print('Correction',i,*[round(row[k],6) for k in ['error','lab','absolute','broad','chroma','shadow','clip']],
                    np.round(row['dark'],3),flush=True)
    print('Sources',len(origin),'existing',int(origin.sum()),'target',goal,flush=True)
    show('original',baseline)
    follow=x.copy()
    for i,pressure in enumerate(opt['contrasts']):
        path=out/f'step_{i:02d}.json'
        if not path.exists():
            trial,info=solve(obj,pressure,follow,opt=opt)
            new=np.flatnonzero(origin==0.)
            order=new[np.argsort(-trial[new,0])]
            keep=order[:opt['max_spots']]
            limited,detail=solve(obj,pressure,trial,keep,opt)
            write(path,dict(inputs=stamp,unrestricted=trial,active=keep,solver=info,limited=limited,detail=detail))
        state=read(path)
        if state['inputs']!=stamp:
            raise ValueError('Different lamp inverse problem')
        follow=np.asarray(state['unrestricted'])
        restricted=np.asarray(state['limited'])
        for blend in opt['gains']:
            # Interpolate flux, including all spectral components together.
            gain=spectrum(restricted,opt['spectrum'])[0]
            value=origin[:,None]+blend*(gain-origin[:,None])
            score=judge(predict(value))
            row=dict(score,pressure=pressure,power=value,blend=blend,step=i,
                     active=int((value[origin==0.].max(1)>1.e-5).sum()))
            result.append(row)
            show(len(result)-1,row)
    winner=pick(baseline,result,opt)
    record=dict(inputs=stamp,base=baseline,target=goal,tested=result,winner=winner)
    if winner is not None:
        best=result[winner]
        lamps=spotlight.restore(best['power'],job['original'],job['blocks'],job['emitters'])
        png(out/'forecast.png',predict(best['power']))
        record.update(lamps=lamps,selection=best)
    write(out/'solution.json',record)
    return record


STUDY=read(ROOT/'configs/flank-solve.json')


def bracket(job,gain,angles):
    x=np.asarray(gain)
    n=len(job['blocks'])
    start=np.zeros_like(x)
    start[:n]=1.
    return [spotlight.restore(np.maximum(.0,start+v*(x-start)),job['original'],job['blocks'],job['emitters'])
           for v in [0.]+list(angles)]


def confirmed(a,b,info,opt=OPT):
    gate=opt['guards']
    return bool(pick(a,[b],opt)==0 and info['dino'][1]<info['dino'][0]*gate['dino']
        and info['aligned'][1]>info['aligned'][0]-gate['identity']
        and info['regional'][1,0]<info['regional'][0,0]*gate['eye']
        and info['delta_e'][1,1]<=info['delta_e'][0,1]+gate['color'])


def reader(parent,view,opt=OPT):
    from .shadow_constraints import operator
    from .spectral_balance import score
    from .evaluate import sample_regions
    a=view['rgb'].astype('f')/255.
    h,w=a.shape[:2]
    size=(w,h)
    settings=spotlight.prepare(view,a,opt)
    check=settings['check']
    region=dict(weight=settings['visible'],hold=settings['tile'],xy=settings['arcs'][check],
               mask=settings['strip'][check],u=settings['u'],scale=settings['px'],
               skin=sample_regions(view)['skin']*settings['tile'])
    op=operator([view['ann']['cast_shadow_bands'][i] for i in opt['angles']],size,1.)
    def evaluate(image):
        return 255.*np.einsum('bhw,hw->b',op,image@LUMA)
    goal=evaluate(a)
    def measure(path):
        b=load_rgb(path,size)
        dark=evaluate(b)
        return dict(**score(a,b,region),dark=dark,error=np.average(abs(goal-dark),weights=opt['line_weights']))
    return measure


def mismatched(records):
    if not records or any(row['device'] not in ('GPU','CPU') for row in records):
        raise ValueError('Missing physical device provenance')
    if len(set(row['device'] for row in records))<2:
        return []
    return [i for i,row in enumerate(records) if row['device']!='CPU']


def consistent_exposure(parent,preview):
    """Save the original run and regenerate its HIP subset on CPU after a mid-series fault."""
    from .runtime import blender
    import shutil
    records=read(preview/'captured.json')
    missing=mismatched(records)
    if not missing:
        return preview
    cpu=preview/'same_device'
    cpu.mkdir(exist_ok=True)
    shutil.copyfile(preview/'bracket.json',cpu/'bracket.json')
    if not (cpu/'captured.json').is_file():
        for i,record in enumerate(records):
            if i in missing:
                continue
            for ext in ('json','png'):
                name=f'{i:02d}.'+ext
                shutil.copyfile(preview/name,cpu/name)
        device=os.environ.get('PORTRAIT_DEVICE')
        try:
            os.environ['PORTRAIT_DEVICE']='CPU'
            blender('Paired oblique control','probe_flanks',cpu,file=parent/'portrait.blend',log=cpu/'cycles.log')
        finally:
            if device is None:
                del os.environ['PORTRAIT_DEVICE']
            else:
                os.environ['PORTRAIT_DEVICE']=device
    if mismatched(read(cpu/'captured.json')):
        raise ValueError('Mismatched execution devices')
    return cpu


def camera(parent,lab,view,opt=OPT,study=STUDY):
    from .runtime import blender
    bank=acquire(parent,lab,view,opt)
    spec=read(bank/'lights.json')
    low=lab/'low'
    params=opt|study['solver']
    if not (low/'solution.json').exists():
        simulate(parent,lab,view,params,out=low)
    coarse=read(low/'solution.json')
    if (coarse['inputs']['opt']!=params or coarse['inputs']['appearance']!=digest(parent/'matched.png')
        or coarse['inputs']['basis']!=digest(bank/'results.json')):
        raise ValueError('Changed power estimates')
    if coarse['winner'] is None:
        raise NoBeam('All proposed lamps changed skin or colour beyond tolerance')
    preview=lab/'camera'
    preview.mkdir(exist_ok=True)
    doc=preview/'bracket.json'
    if not doc.is_file():
        lights=bracket(spec,coarse['selection']['power'],study['factors'])
        cfg=read(parent/'params.json')
        write(doc,dict(steps=lights,scene=digest(parent/'portrait.blend'),cfg=study,
              solution=digest(low/'solution.json'),show=bool(cfg['light'].get('show_lamps',False))))
    record=read(doc)
    if record['solution']!=digest(low/'solution.json') or record['cfg']!=study:
        raise ValueError('Unregistered lamp calibration')
    if not (preview/'captured.json').exists():
        blender('Oblique aperture','probe_flanks',preview,file=parent/'portrait.blend',log=preview/'cycles.log')
    series=consistent_exposure(parent,preview)
    captures=read(series/'captured.json')
    if len(captures)!=len(record['steps']):
        raise ValueError('Incomplete lamp control series')
    measure=reader(parent,view,opt)
    rows=[]
    for i,data in enumerate(captures):
        path=series/('%02d.png'%i)
        if data['image']!=digest(path) or data['job']!=digest(doc):
            raise ValueError('Changed sample')
        values=measure(path)
        print('Lamp',i,*[round(values[k],6) for k in ['error','lab','absolute','broad','chroma','shadow','clip']],
                  np.round(values['dark'],2),flush=True)
        rows.append(values)
    chosen=pick(rows[0],rows[1:],opt)
    idx=chosen+1 if chosen is not None else 0
    result=dict(choice=idx,rows=rows,lamps=record['steps'][idx],source=parent.name,
              powers=digest(low/'solution.json'),captures=digest(series/'captured.json'),
              device=captures[0]['device'],series=str(series.relative_to(lab)))
    write(preview/'selection.json',result)
    return result


def reference(parent):
    # Hair may change between the angular measurement and the final camera.
    # Only reuse an incident field for the identical physical frame and face.
    previous=WORK/read(WORK/'wire_profile.json')['best']
    original,new=(read(p/'params.json') for p in (previous,parent))
    if any(original[k]!=new[k] for k in ('material','light','camera','glasses')):
        return parent
    for x in ['albedo.png','delta.npy','optics.npz','specular.png','roughness.png','subsurface.png']:
        if digest(previous/x)!=digest(parent/x):
            return parent
    for name in ['bevel','detailed','axis_shift_rad','color_gain']:
        if original['optical_scene'].get(name)!=new['optical_scene'].get(name):
            return parent
    return previous


def proposal(parent,folder,cfg,view):
    """Trace the new metal frame against both cheeks. Register disc coverage in a physical light field, recover powers on the two shadow shoulders, then measure contrast and skin colour on the entire rendered face."""
    src=reference(parent)
    lab=folder/'oblique'
    test=camera(src,lab,view)
    if not test['choice']:
        raise NoBeam('The real exposure changed too much skin or retained both shadows')
    chosen=test['lamps']
    rim_light.apply(cfg,dict(lamps=chosen,selected=dict(gamma=cfg['camera']['gamma'])))
    cfg['quality']=OPT['samples']
    return dict(preview=test['choice'],source=src.name,shadow=read(lab/'trace.json'),
                radiometry=digest(lab/'camera/selection.json'),receipt=digest(lab/'low/solution.json'),
                calibrated_sources=len(chosen),controls=STUDY,options=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    judge=reader(parent,view)
    a,b=[judge(p/'matched.png') for p in (parent,folder)]
    stats=consistency(parent,folder,before,after,['eyes','skin','glasses','nose'])
    return confirmed(a,b,stats),dict(**stats,base=a,result=b)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    parent=WORK/read(WORK/'whorl_fit.json')['best']
    cfg=read(parent/'params.json')
    from .analyze_photos import selected
    arcs=(selected()[0].get('ann') or {}).get('cast_shadow_bands',[])
    ready=len(arcs)>max(OPT['angles']) and cfg.get('light',{}).get('calibrated') and (parent/'optics.npz').exists()
    reason='' if ready else 'No registered frame projections on skin'
    search(sys.modules[__name__],'whorl_fit','flanks','p142_illuminance',
           'front left45 right45 face bare_face',reason,errors=(NoBeam,))
