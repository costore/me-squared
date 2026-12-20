"""Recover spectral powers of measured off-camera light slots, holding linear luminance fixed."""
import numpy as np
from .common import ROOT,CP,read,write,digest
WORK=CP/'feedback'
OPT=read(ROOT/'configs/aperture-colour.json')
Y=np.array(OPT['illumination'])
CHANNELS=np.array([[1.,-Y[0]/Y[1],0.],[0.,-Y[2]/Y[1],1.]])
GREEN=np.array([-.5,1.,-.5])


def transfer(rgb,q):
    """Protect positivity without independently clipping any one primary."""
    if (np.shape(q)!=(len(rgb),2) or rgb.shape!=(len(rgb),3) or
           np.min(rgb)<.056 or np.max(rgb)>1.16 or not np.isfinite(q).all()):
        raise ValueError('Invalid aperture colour transfer')
    delta=q@CHANNELS
    budget=np.where(delta<0.,(rgb-.048)/np.maximum(1.e-11,-delta),np.inf)
    scale=np.minimum(1.,budget.min(1,keepdims=True))
    return rgb+scale*delta


def fit(photo,base,basis,prior,w,opt=OPT):
    from scipy.optimize import minimize
    from .irradiance import pseudo_huber
    use=w>.000001
    if not np.any(use) or prior.ndim!=2 or basis.shape!=(len(w),len(prior),3):
        raise ValueError('Missing independent lamp responses')
    coeff=opt['solver']
    gain=basis[use].astype('d')
    err=base[use]-photo[use]
    weight=w[use,None]/np.sum(w[use])
    strength=(np.mean(gain**2,axis=2)*weight).sum(0)
    ridge=(.16*strength.mean()+strength)*coeff['ridge']
    max_step=coeff['maximum']
    def objective(x):
        q=x.reshape(-1,2)
        change=q@CHANNELS
        shifted=err+np.einsum('nkc,kc->nc',gain,change)
        raw,dr=pseudo_huber(shifted,weight,coeff['huber'])
        t=shifted-(shifted@Y)[:,None]
        hue,dh=pseudo_huber(t,weight,coeff['huber']*.57)
        av=(shifted@GREEN)[:,None]
        green,dg=pseudo_huber(av,weight,coeff['huber']*.431)
        gradient=.34*dr+.72*(dh-dh.sum(1,keepdims=True)*Y)+1.93*dg*GREEN
        jac=np.einsum('nkc,nc->kc',gain,gradient)
        clip=np.minimum(0.,prior+change-.067)
        regular=np.sum((q*q)*ridge[:,None])+.34*np.sum(clip**2)
        pull=2.*q*ridge[:,None]+(jac+.68*clip)@CHANNELS.T
        return .34*raw+.72*hue+1.93*green+regular,pull.ravel()
    init=np.zeros(len(prior)*2)
    start=objective(init)[0]
    result=minimize(objective,init,method='L-BFGS-B',jac=True,bounds=[(-max_step,max_step)]*len(init),
            options=dict(maxiter=coeff['iterations'],ftol=1.e-13,gtol=1.e-10,maxls=45))
    return result.x.reshape(-1,2),dict(loss=[start,result.fun],status=result.message,steps=result.nit,energy=strength)


def evaluate(target,image,w):
    mask=w>.01
    w=w[mask]
    if not mask.any():
        raise ValueError('No iris support for spectrum')
    def avg(x):
        return float(np.average(x,weights=w))
    def chroma(q):
        return q-(q@Y)[:,None]
    a,b=target[mask],image[mask]
    err=b-a
    source=a@GREEN
    reflected=b@GREEN
    limit=float(np.percentile(source,98.))
    deviation=np.maximum(.0,reflected-max(.013,limit)-.0021)
    excess=float(np.sqrt(avg(deviation**2)))
    green=avg(abs(reflected-source))
    raw=avg(abs(err).mean(1))
    tone=avg(abs(chroma(err)).mean(1))
    light=avg(abs(err@Y))
    balance=abs(avg(reflected-source))
    cost=.53*raw+.91*tone+.82*green+1.73*excess+.42*balance
    return dict(error=cost,excess=excess,green=green,raw=raw,balance=balance,tone=tone,light=light)


def source():
    name=WORK/'p147_strips'
    if not (name/'strips.json').is_file():
        return None
    item=read(name/'strips.json')['parameters']
    if not (WORK/'ocular_strips.json').is_file() or read(WORK/'ocular_strips.json')['best']!=name.name:
        return None
    if not item['bank'] or 'levels' not in item['step']:
        return None
    return name


def inputs(parent,view):
    from .ocular_strips import region,read_images
    from .irradiance import display
    from .practicals import to_linear
    from .feedback import load_rgb
    path=parent/'reflection/codes'
    if not (path/'records.json').is_file():
        raise ValueError('Missing coded exposures')
    records=read(path/'records.json')
    if len({r['device'] for r in records})>1:
        path=path/'paired_cpu'
        records=read(path/'records.json')
    spec=read(path/'plan.json')
    doc=read(parent/'strips.json')['parameters']
    prior=read(parent/'params.json')
    optics=prior['optical_scene']['detailed']['window']['panels']
    if spec['emitters']!=doc['emitters'] or spec['bank']!=doc['bank']:
        raise ValueError('Lamp calibration disagrees with active lights')
    lamps=[]
    for i,c in enumerate(doc['emitters']):
        lamps.append(dict(name='Optical slot • %02d'%i,color=c['color'],radiance=c['radiance']))
    for item in doc['bank']:
        c=optics[item['index']]
        lamps.append(dict(name='Window bank • %02d'%item['index'],color=c['color'],radiance=c['radiance']))
    for lamp,amount in zip(lamps,doc['step']['levels'],strict=True):
        lamp['radiance']*=amount
    rgb=np.asarray([l['color'] for l in lamps])
    c=prior['camera']
    gamma,exposure=c['gamma'],c['exposure']
    frame=region(view)
    a,b,x,y=frame['box']
    code=np.asarray([trial['levels'] for trial in spec['steps']])[:16]
    images=[]
    for i,img in enumerate(read_images(path,frame)):
        if i==16:
            break
        if digest(path/f'{i:03d}.png')!=records[i]['sha'] or records[i]['plan']!=digest(path/'plan.json'):
            raise ValueError('Changed calibrated photometry')
        images.append(to_linear(img,gamma,exposure))
    raw=code-code.mean(0)
    design=raw/np.sum(raw*raw,axis=0)
    samples=np.asarray(images)
    impulse=np.einsum('tk,thwc->hwkc',design,samples,optimize=True)
    previous=load_rgb(parent/'matched.png',frame['size'])[b:y,a:x]
    luminance,jacobian=display(to_linear(previous,gamma,exposure),gamma,exposure)
    energy=np.asarray(doc['step']['levels'])
    field=np.maximum(.0,impulse)*(energy[:,None]/rgb)*jacobian[:,:,None,:]
    return dict(field=field.reshape(-1,len(lamps),3),weights=(np.amax(frame['fields'],axis=0)*frame['split'][0]).ravel(),
           target=frame['rgb'].reshape(-1,3),current=previous.reshape(-1,3),rgb=rgb,lamps=lamps,
           records=digest(path/'records.json'),frame=frame)


def estimate(parent,lab,view,opt=OPT):
    data=inputs(parent,view)
    variables,score=fit(data['target'],data['current'],data['field'],data['rgb'],data['weights'],opt)
    n=len(read(parent/'strips.json')['parameters']['emitters'])
    output=dict(lamps=data['lamps'],coeff=variables,basis=data['records'],inverse=score,new_slots=n)
    write(lab/'estimates.json',output)
    return output


def mixtures(fit,opt=OPT):
    rgb=np.array([k['color'] for k in fit['lamps']])
    neutral=np.broadcast_to((rgb@Y)[:,None],rgb.shape)
    levels=[]
    for intensity,floor in opt['trials']:
        c=transfer(rgb,np.array(fit['coeff'])*intensity)
        # Saturated green strokes in the incoming field are absent in dark eye regions.
        # The optional path to achromatic illumination preserves radiant luminance.
        tint=np.clip((c@GREEN-opt['solver']['neutral'])*5.,0.,1.)
        w=tint*floor
        physical=c+w[:,None]*(neutral-c)
        levels.append(physical.tolist())
    return levels


def control(params):
    import bpy
    lamps=params['lamps']
    sockets=[]
    prior=[]
    for item in lamps:
        obj=bpy.data.objects[item['name']]
        if not obj.get('measured_lens_reflection') or not obj.get('lighting_only'):
            raise ValueError('Attempt to modify a non-optical surface')
        emission=next(n for n in obj.data.materials[0].node_tree.nodes if n.type=='EMISSION')
        s,p=emission.inputs['Color'],emission.inputs['Strength']
        if abs(p.default_value-item['radiance'])>.0002 or not np.allclose(s.default_value[:3],item['color']):
            raise ValueError('Unexpected spectrum on the input scene')
        sockets.append((s,p,item['radiance']))
        prior.append(np.asarray(item['color']))
    y=np.array(prior)@Y
    def apply(target):
        rgb=np.array(target)
        if rgb.shape!=np.shape(prior) or rgb.min()<.043 or rgb.max()>1.75 or not np.allclose(y,rgb@Y,atol=.000001):
            raise ValueError('Unsafe light source update')
        for (color,power,level),coeff in zip(sockets,rgb,strict=True):
            maximum=float(max(1.,np.max(coeff)))
            color.default_value=(*list(coeff/maximum),1.)
            power.default_value=level*maximum
        return dict(count=len(sockets),flux_drift=float(abs(y-rgb@Y).max()))
    return apply


def install(folder,parameters):
    info=control(parameters)(parameters['rgb'])
    write(folder/'aperture_colour.json',info)


def analysis(view):
    from .ocular_strips import region,judge
    from .feedback import load_rgb
    frame=region(view)
    a,b,c,d=frame['box']
    optical=judge(frame)
    def evaluate_path(path):
        rgb=load_rgb(path,frame['size'])[b:d,a:c]
        colour={k:[evaluate(frame['rgb'],rgb,w*support) for w in frame['fields']]
                    for k,support in zip(['fit','held'],frame['split'])}
        return dict(**colour,streak=optical(rgb))
    return evaluate_path


def exposures(parent,lab,view,est,rows,seed,samples):
    from .optical_series import series
    from .ocular_strips import region
    layout=region(view)
    where=series(parent,lab,view,'aperture_colour',dict(lamps=est['lamps']),rows,layout['box'],seed,samples)
    measure=analysis(view)
    data=[]
    for i in range(len(rows)):
        q=measure(where/f'{i:03d}.png')
        data.append(q)
        print('Conserved radiance',i,*[round(np.mean([e[k] for e in q[mode]]),6)
            for mode in ('fit','held') for k in ('error','excess','raw','green')],flush=True)
    write(lab/'assessment.json',dict(rows=data,proof=digest(where/'series.json')))
    return data


def bracket(parent,lab,view,opt=OPT):
    proposal=estimate(parent,lab,view,opt)
    photos=exposures(parent,lab/'spectra',view,proposal,mixtures(proposal,opt),opt['seed'],opt['samples'])
    return photos


class BadSpectrum(ValueError):
    pass


def avg(a,key):
    return float(np.mean([r[key] for r in a]))


def eligible(a,b,test=False,opt=OPT):
    g=opt['limits']
    if len(b)!=2 or len(a)!=2:
        return False
    return bool(avg(b,'error')<g['held' if test else 'error']*avg(a,'error') and
        avg(b,'excess')<=avg(a,'excess')*g['green']+.00004 and
        avg(b,'balance')<avg(a,'balance')*g['balance']+.00052 and
        all(y['error']<=x['error']*g['side'] and y['raw']<=x['raw']*g['raw']
                and y['light']<=x['light']*g['light'] for x,y in zip(a,b,strict=True)))


def pass_filter(a,b,split):
    old,new=[row['streak'][split] for row in (a,b)]
    return (eligible(a[split],b[split],split=='held') and avg(new,'loss')<avg(old,'loss')*1.024
                   and avg(new,'sustained')<=avg(old,'sustained')*1.036)


def choice(rows):
    good=[i for i,row in enumerate(rows) if i and pass_filter(rows[0],row,'fit')]
    return min(good,key=lambda i:avg(rows[i]['fit'],'error'),default=0)


def selection(parent,lab,view,opt=OPT):
    original=source()
    if original is None:
        raise BadSpectrum('No measured short and long aperture pair')
    scores=bracket(original,lab,view,opt)
    index=choice(scores)
    result=dict(source=original.name,application=parent.name,selected=index,accepted=False,
                trials=digest(lab/'spectra/assessment.json'))
    if index and pass_filter(scores[0],scores[index],'held'):
        est=read(lab/'estimates.json')
        variants=mixtures(est,opt)
        proof=exposures(parent,lab/'proof',view,est,[variants[0],variants[index]],
                        opt['proof_seed'],opt['proof_samples'])
        result.update(accepted=all(pass_filter(*proof,mode) for mode in ('fit','held')),
                options=dict(lamps=est['lamps'],rgb=variants[index]),proof=digest(lab/'proof/assessment.json'))
    write(lab/'contact.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Infer each lamp's spectral contribution from measured coded exposures. Suppress spurious green glints while preserving per-emitter scene-linear luminance and testing both eyes on new exposures."""
    lab=folder/'spectrum'
    info=selection(parent,lab,view)
    if not info['accepted']:
        raise BadSpectrum('Variance exceeded the independent gain from equal-luminance spectral correction')
    cfg['native']=dict(aperture_colour=info['options'])
    return dict(parameters=cfg['native'],measured=digest(lab/'contact.json'),settings=OPT,
                inferred='Reconstructed light spectra are non-unique three-channel approximations.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    test=analysis(selected()[0])
    a,b=[test(d/'matched.png') for d in (parent,folder)]
    m=consistency(parent,folder,before,after,['eyes','glasses','periocular'])
    g=OPT['limits']
    ok=(all(pass_filter(a,b,k) for k in ('fit','held')) and m['dino'][1]<m['dino'][0]*g['dino']
            and m['regional'][1,0]<m['regional'][0,0]*g['eyes']
            and m['aligned'][1]>m['aligned'][0]-g['aligned']
            and m['delta_e'][1,0]<m['delta_e'][0,0]+.116)
    return bool(ok),dict(before=a,after=b,**m)


def main():
    from .revision import search
    search('bridge_fit','aperture_colour','p149_aperture',proposal,criterion,
            'front eye face bare_face right45 left45',
            '' if source() else 'No measured short and long aperture pair',errors=(BadSpectrum,))


if __name__=='__main__':
    main()
