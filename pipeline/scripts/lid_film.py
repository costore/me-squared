"""Estimate bounded pigment and roughness response in the upper periorbital skin."""
import cv2 as cv
import numpy as np
from .common import ROOT,CP,read,write,digest
from .raster import sample
from .palpebral import map_data
from .transport import LUMA
from .regions import blur
from . import lid_pigment as lids, response_field as rf, pigment_delta as pigments

WORK=CP/'feedback'
OPT={**lids.OPT,**read(ROOT/'configs/lid-film.json')}


def upper(data,eligible=None):
    """Limit chart and trial weights to the two upper tissue regions."""
    zones=data['zone'][:,:,:2].copy()
    if zones.shape[-1]!=2 or np.any((zones>0.).sum(2)>1):
        raise ValueError('Overlapping left and right lid domains')
    area=zones.max(2)
    guard=np.minimum(data['guard'],cv.dilate(area,np.ones((7,7),'u1')))
    trace=data['trace'].copy()
    if eligible is not None:
        trace*=eligible
    sites=data['sites']
    return dict(data,zone=zones,area=area,guard=guard,trace=trace,
               weight=trace*sample(area,sites),support=trace*sample(guard,sites))


def film(tex,ctx,field,amount,limit,mask='weight'):
    if (limit<=0 or limit>.1 or not np.isfinite(amount) or not np.isfinite(field).all()
            or field.shape!=ctx['area'].shape or tex.ndim!=2):
        raise ValueError('Invalid signed roughness response')
    shift=np.clip(sample(field,ctx['sites'],cv.INTER_CUBIC)*amount,-limit,limit)
    out=tex.copy()
    flat=out.reshape(-1)
    ids=ctx['index']
    flat[ids]=np.clip(flat[ids]+ctx[mask]*shift,0.,1.)
    return out


def detect(base,bright,dark,weight,opt=OPT):
    if (weight.sum()<100. or any(z.shape!=weight.shape or not np.all(np.isfinite(z))
                              for z in [base,bright,dark,weight])):
        raise ValueError('Invalid measured optical signal')
    ref,p,n=[np.log(np.maximum(.035,x)) for x in (base,bright,dark)]
    d=.5*(p-n)
    bias=.5*(p+n)-ref
    def scale(x):
        return float(np.sqrt(np.average(x*x,weights=weight)))
    s,e=scale(d),scale(bias)
    return d,dict(signal_rms=s,bias_rms=e,usable=s>=opt['signal_floor'] and e<=s*opt['linearity'])


def compose(base,ctx,choice,images):
    if len(choice)!=2 or any(i<0 or (i and i not in images) for i in choice):
        raise ValueError('Missing single-lid candidate')
    tex=base.copy()
    sites=sample(ctx['zone'],ctx['sites'])
    if np.any((sites>0.).sum(1)>1):
        raise ValueError('One UV address would be edited twice')
    for j,i in enumerate(choice):
        if i:
            ids=ctx['index'][(sites[:,j]>0.)&(ctx['weight']>0.)]
            ix=np.unravel_index(ids,base.shape[:2])
            tex[ix]=images[i][ix]
    return tex


def relit(base,changed,ctx,opt=OPT):
    bounds=opt['relight']
    a,b=[np.log(np.maximum(.035,x)) for x in [base,changed]]
    drift=b-a
    def band(x):
        return x-blur(x,2.28*ctx['px'])
    x,y=band(a),band(b)
    rows=[]
    for m in np.moveaxis(ctx['zone'],2,0):
        ratio=float(np.sqrt(np.average(y*y,weights=m)/max(1.e-10,np.average(x*x,weights=m))))
        step=abs(float(np.average(drift,weights=m)))
        high=float(np.percentile(np.abs(drift[m>.30]),99.7))
        lo,hi=bounds['band']
        ok=lo<=ratio<=hi and step<=bounds['mean'] and high<=bounds['extreme']
        rows.append(dict(mean=step,high=high,band_ratio=ratio,passed=ok))
    return rows


def context(parent,folder,view):
    from .feedback import load_rgb
    src=lids.source()
    if (not (parent/'optics.npz').is_file() or not (src/'optics.npz').is_file() or
          any(digest(parent/k)!=digest(src/k) for k in ('optics.npz','delta.npy','roughness.png'))):
        raise rf.Unavailable('Missing the calibrated lid surface, lens or roughness')
    data=lids.inputs(src,folder,view)
    keep=np.ones(len(data['trace']),bool)
    if digest(src/'albedo.png')!=digest(parent/'albedo.png'):
        keep=lids.unchanged(map_data(src/'albedo.png'),map_data(parent/'albedo.png'),data['index'])
    ctx=upper(data,keep)
    if ctx['weight'].sum()<.93*upper(data)['weight'].sum():
        raise rf.Unavailable('The preceding material edits overlap the upper lids')
    x,y,r,t=data['box']
    ctx['fitted']=np.log(np.maximum(.045,load_rgb(parent/'matched.png')[y:t,x:r]@LUMA))
    return ctx


def calibrate(src,folder,view,opt=OPT):
    """Measure the signed optical response using a separate roughness chart per candidate parent."""
    from .feedback import load_rgb
    ctx=context(src,folder,view)
    path=folder/'response'/src.name
    test=path/'roughness.json'
    spec=dict(domain=digest(folder/'calibration/derivative.json'),model=digest(src/'portrait.blend'),
             parent=digest(src/'roughness.png'),settings={k:opt[k] for k in (
                    'seed','roughness_amplitude','roughness_probe_cap','calibration_samples',
                    'signal_floor','linearity')})
    settings=dict(opt,chart_amplitude=opt['roughness_amplitude'],chart_limit=opt['roughness_probe_cap'])
    code=rf.excitation(ctx,settings)
    if not test.exists():
        base=map_data(src/'roughness.png')
        trials=[dict(folder=str(src.relative_to(CP)),channels={})]
        for i,sign in enumerate([1.,-1.]):
            tex=film(base,ctx,code,sign,opt['roughness_probe_cap'],'support')
            dest=path/f'plate_{i:02d}'
            info=pigments.export(src,dest,'roughness',tex)
            trials.append(dict(folder=str(dest.relative_to(CP)),channels=dict(roughness=info)))
        write(test,dict(input=spec,trials=trials))
    chart=read(test)
    if spec!=chart['input'] or any(digest(CP/t['folder']/'roughness.png')!=t['channels']['roughness']['sha']
                             for t in chart['trials'][1:]):
        raise ValueError('Unverified roughness stimulus')
    shot=pigments.capture(src,path/'pair',view,chart['trials'],ctx['box'].tolist(),
                 opt['seed'],opt['calibration_samples'],conditions=((False,False),))
    x,y,r,t=ctx['box']
    frames=[load_rgb(shot/f'{i:03d}.png')[y:t,x:r]@LUMA for i in range(3)]
    field,res=detect(*frames,ctx['area'],opt)
    meta=path/'estimate.json'
    rec=dict(measurement=digest(shot/'series.json'),chart=digest(test),result=res,
             regions=[detect(*frames,m,opt)[1] for m in np.moveaxis(ctx['zone'],2,0)])
    if not meta.exists():
        write(meta,rec)
    if read(meta)!=rec:
        raise ValueError('Roughness response changed')
    print('Signed surface response',rec['result'],rec['regions'],flush=True)
    ctx.update(roughness_field=field,code=code*ctx['guard'],response=rec,measurement=digest(meta))
    return ctx


def balance(ctx,signal,gain,limit,opt=OPT):
    """Suppress DC introduced by clipping in non-uniformly lit eyelid tissue."""
    if gain<0 or not np.isfinite(signal).all() or not 0.<limit<=.1:
        raise ValueError('Invalid signed correction')
    radius=opt['balance_radius']*ctx['px']
    field=np.clip(gain*signal,-limit,limit)
    weight=ctx['area']
    field-=blur(field*weight,radius)/np.maximum(blur(weight,radius),.07)
    field[cv.dilate(weight,np.ones((7,7),'u1'))<=0.]=0.
    return np.clip(field,-limit,limit)


def solve(ctx,opt=OPT):
    """Estimate each measurable response with independent phase and amplitude constraints."""
    prior=ctx['goal']
    target=prior+opt['camera_gain']*(prior-blur(prior,ctx['px']*opt['camera_radius']))
    # Existing subpixel normal variation need not be in phase with a single
    # JPEG. Preserve most of the rendered band in the pigment fit.
    current=ctx['fitted']
    ridge=current-blur(current,opt['band_radius']*ctx['px'])
    def fit(probe,observed,limit,which,retention=0.):
        residual=target-current+retention*ridge
        step,info=rf.recover(probe,observed,residual,ctx['guard'],ctx['px'],
                             dict(opt,limit=limit))
        strength=np.maximum(opt['guard_floor'],blur(ctx['guard'],ctx['px']*2.2))
        step/=strength
        for valid,m in zip(which,np.moveaxis(ctx['zone'],2,0),strict=True):
            if valid:
                step-=m*np.sum(m*step)/max(1.,np.sum(m*m))
            else:
                step[cv.dilate(m,np.ones((7,7),'u1'))>0.]=0.
        step[cv.dilate(ctx['area'],np.ones((7,7),'u1'))<=0.]=0.
        return np.clip(step,-limit,limit),info
    code,first=fit(ctx['excitation'],ctx['delta'],opt['limit'],[True,True],opt['retained_band'])
    visible=[v['usable'] for v in ctx['response']['regions']]
    roughness,second=None,None
    if ctx['response']['result']['usable'] and any(visible):
        try:
            roughness,second=fit(ctx['code'],ctx['roughness_field'],opt['roughness_limit'],visible)
        except rf.Unavailable:
            pass
    return code,roughness,dict(pigment=first,roughness=second,roughness_regions=visible)


def trial_steps(summary,opt=OPT):
    return [s for s in opt['steps'] if not s[1] or summary['roughness'] is not None]


def validate(src,record):
    for key,info in record['channels'].items():
        if (digest(src/(key+'.png'))!=info['source'] or
            digest(CP/record['folder']/(key+'.png'))!=info['sha']):
            raise ValueError('The measured pigment or roughness changed')


def trials(parent,folder,ctx,opt=OPT):
    from .generate_textures import png
    source=dict(model=digest(parent/'portrait.blend'),calibration=ctx['measurement'],settings=opt)
    doc=folder/'trial-set.json'
    if doc.exists():
        data=read(doc)
        if source!=data['source']:
            raise ValueError('A different material calibration owns this series')
        for variant in data['trials']:
            validate(parent,variant)
        return data
    step,second,summary=solve(ctx,opt)
    base=map_data(parent/'albedo.png')
    if second is not None:
        original=map_data(parent/'roughness.png')
    variants=[dict(folder=str(parent.relative_to(CP)),channels={})]
    values=trial_steps(summary,opt)
    for i,(amount,gloss) in enumerate(values[1:],1):
        dest=folder/'variants'/f'{i:02d}'
        change=balance(ctx,step,amount,opt['limit'],opt)
        output=rf.project(base,ctx['weight'],ctx,change,1.,opt['limit'])
        channels=dict(albedo=pigments.export(parent,dest,'albedo',output))
        if second is not None:
            slope=balance(ctx,second,gloss,opt['roughness_limit'],opt)
            material=film(original,ctx,slope,1.,opt['roughness_limit'])
            channels.update(roughness=pigments.export(parent,dest,'roughness',material))
        variants.append(dict(folder=str(dest.relative_to(CP)),channels=channels))
    png(folder/'pigment.png',.5+step*ctx['area']/(2.*opt['limit']))
    if second is not None:
        png(folder/'roughness.png',.5+second*ctx['area']/(2.*opt['roughness_limit']))
    write(doc,dict(source=source,trials=variants,steps=values,summary=summary))
    return read(doc)


def combination(src,folder,ctx,indices,data):
    active=set(indices)-{0}
    if not active or len(indices)!=2:
        raise ValueError('Missing selected eyes')
    trials=data['trials']
    dest=folder/('joint_'+'_'.join(map(str,indices)))
    channels={}
    for key in trials[max(active)]['channels']:
        base=map_data(src/(key+'.png'))
        options={i:map_data(CP/trials[i]['folder']/(key+'.png')) for i in active}
        mixed=compose(base,ctx,indices,options)
        if np.any(base!=mixed):
            channels[key]=pigments.export(src,dest,key,mixed)
    if 'albedo' not in channels:
        raise ValueError('Empty joint lid solution')
    return dict(folder=str(dest.relative_to(CP)),channels=channels)


def portrait(src,lab,view,trials,ctx,opt=OPT,cpu=False):
    """Use a bare-eye studio control. The second rig has no photographic target."""
    from .runtime import blender
    from .waterline import border
    from .production_batches import on
    from .optical_series import check
    from .exposure_cache import retain_cpu
    from .feedback import load_rgb
    from .generate_textures import png
    size=list(view['rgb'].shape[1::-1])
    box=ctx['box'].tolist()
    variants=[dict(v,index=i,params=[i,True,False],bare=True,hide_brows=False) for i,v in enumerate(trials)]
    spec=dict(model=digest(src/'portrait.blend'),trials=variants,box=box,
            resolution=size,border=border(box,size),samples=opt['samples'],seed=opt['relight_seed'],
            optics='05 • Spectacles',studio=digest(ROOT/'configs/skin-transport.json'))
    path=lab/'plan.json'
    if not path.exists():
        write(path,spec)
    if spec!=read(path):
        raise ValueError('Changed lighting study')
    if not (lab/'series.json').exists():
        blender('Lid studio pair','probe_lid_film','relight',lab,file=src/'portrait.blend',log=lab/'cycles.log')
    rows=read(lab/'series.json')
    if not check(lab,rows):
        if cpu:
            raise ValueError('Independent lamp exposures used different backends')
        retain_cpu(lab)
        with on('CPU'):
            return portrait(src,lab/'cpu',view,trials,ctx,opt,True)
    for v,w in zip(variants,rows,strict=True):
        validate(src,v)
        if (w['geometry']['channels']!=v['channels'] or not w['geometry']['bare']
            or w['geometry']['hide_brows']):
            raise ValueError('Different skin channels or geometry')
    a,b,c,d=box
    frames=[load_rgb(lab/f'{i:03d}.png')[b:d,a:c] for i in range(2)]
    png(lab/'bare.png',np.vstack(frames))
    return dict(rows=relit(*[z@LUMA for z in frames],ctx,opt),measurement=digest(lab/'series.json'))


def scrutinize(base,changed,studio,indices,opt=OPT):
    return [i if i and s['passed'] and rf.at_scale(a,b,opt) else 0
            for i,a,b,s in zip(indices,base,changed,studio,strict=True)]


def confirm(src,folder,view,ctx,indices,data,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    settings=opt['proof']
    native=list(view['rgb'].shape[1::-1])
    h=settings['height']
    dest=folder/('proof_'+'_'.join(map(str,indices)))
    controls=[data['trials'][0],combination(src,folder,ctx,indices,data)]
    rois=[rf.phase.extent(view,k) for k in settings['crops']]
    x,y,r,t=map(int,ctx['box'])
    rect=[max(x,min(k[0] for k in rois)-11),max(y,min(k[1] for k in rois)-11),
          min(r,max(k[2] for k in rois)+11),min(t,max(k[3] for k in rois)+11)]
    folder4k=pigments.capture(src,dest/'full',view,controls,rect,settings['seed'],settings['samples'],
                       conditions=((False,False),),target=[round(h*native[0]/native[1]),h])
    a,b,c,d=read(folder4k/'plan.json')['box']
    stats,frames=[],[]
    for i in range(2):
        rgb=load_rgb(folder4k/f'{i:03d}.png')
        stats.append(rf.resolution(ctx,rgb,rect,native,rois,opt))
        frames.append(rgb[b+12:d-12,a+12:c-12].copy())
    png(dest/'proof.png',np.vstack(frames))
    print('4K upper lids',[[round(q['residual'],6) for q in row] for row in stats],flush=True)
    studio=portrait(src,dest/'studio',view,controls,ctx,opt)
    accepted=scrutinize(*stats,studio['rows'],indices,opt)
    print('Studio checks',studio['rows'],'joint',indices,accepted,flush=True)
    row=dict(requested=indices,accepted=accepted,rows=stats,studio=studio,
            resolution=digest(folder4k/'series.json'),trial=controls[-1])
    write(dest/'report.json',row)
    return row


def study(src,folder,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    ctx=calibrate(src,folder.parent.parent,view,opt)
    data=trials(src,folder,ctx,opt)
    path=pigments.capture(src,folder/'search',view,data['trials'],ctx['box'].tolist(),
                  opt['trial_seed'],opt['samples'],conditions=((False,False),))
    x,y,r,t=ctx['box']
    frames=[load_rgb(path/f'{k:03d}.png')[y:t,x:r] for k in range(len(data['trials']))]
    rows=[rf.evaluate(ctx,v,opt) for v in frames]
    initial=rf.select(rows,opt)
    for j,scores in enumerate(rows):
        print('Upper lid response',j,np.round([[v[key]['residual'],v[key]['contrast']]
                 for v in scores for key in ['search','second']],6).tolist(),flush=True)
    print('Proposed',initial,flush=True)
    png(folder/'study.png',np.vstack([view['rgb'][y:t,x:r].astype('f')/255.,*frames]))
    choice=folder/'choice.json'
    write(choice,dict(rows=rows,initial=initial,measurements=digest(path/'series.json'),
                      trial_set=digest(folder/'trial-set.json')))
    result=dict(verified=False,steps=data['steps'],selected=[0,0],source=digest(choice),attempts=[])
    indices=initial
    while any(indices):
        proof=confirm(src,folder,view,ctx,indices,data,opt)
        result['attempts'].append(proof)
        if proof['accepted']==indices:
            result.update(verified=True,selected=indices,trial=proof['trial'])
            break
        if np.count_nonzero(proof['accepted'])>=np.count_nonzero(indices):
            raise ValueError('A failed lid may only be discarded')
        indices=proof['accepted']
    write(folder/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Measure upper eyelid transfer through the lens. Study roughness separately and check the selected patches with a new seed at full size and an independent lamp without glasses."""
    diagnostic=folder/'diagnostic'/parent.name
    response=study(parent,diagnostic,view)
    if not response['verified']:
        raise rf.Unavailable('No upper lid correction passed all contrast and lighting checks')
    trial=response['trial']
    validate(parent,trial)
    channels={name:pigments.adopt(folder,parent,name,trial) for name in trial['channels']}
    cfg['native']=dict(lid_film=dict(channels=channels))
    return dict(selection=response['selected'],strengths=[response['steps'][i] for i in response['selected']],
                evidence=digest(diagnostic/'solution.json'),signs=read(folder/'response'/parent.name/'estimate.json'),
                limitation='Roughness remains a conditional material estimate. No wrinkle depth is inferred.')


def criterion(parent,folder,before,after):
    from .feedback import load_rgb
    from .complexion import consistency
    from .analyze_photos import selected
    edit=read(folder/'changes.json')['updates']
    lab=folder/'diagnostic'/parent.name
    result=read(lab/'solution.json')
    spec=read(folder/'prepared.json')['statistics']['channels']
    if (not result['verified'] or result['source']!=digest(lab/'choice.json') or
        digest(lab/'solution.json')!=edit['evidence'] or result['selected']!=edit['selection'] or
        spec.keys()!=result['trial']['channels'].keys()):
        raise ValueError('Changed lid selection or proof')
    validate(parent,result['trial'])
    for k,q in spec.items():
        if (q['sha']!=digest(folder/(k+'.png')) or q['sha']!=result['trial']['channels'][k]['sha']
                or q['source']!=digest(parent/(k+'.png'))):
            raise ValueError('Different upper lid material')
    ctx=context(parent,folder,selected()[0])
    x,y,r,t=ctx['box']
    values=[rf.evaluate(ctx,load_rgb(p/'matched.png')[y:t,x:r],OPT) for p in (parent,folder)]
    passed={OPT['zones'][j]:all(rf.improvement(values[0][j][key],values[1][j][key],OPT)
                  for key in ('search','second')) for j in np.flatnonzero(result['selected'])}
    diff=consistency(parent,folder,before,after,['periocular','eyes','skin','brows','glasses'])
    gate=OPT['gate']
    valid=(bool(passed) and all(passed.values()) and
        diff['dino'][1]<=diff['dino'][0]*gate['dino'] and
        diff['aligned'][1]>=diff['aligned'][0]-gate['aligned'] and
        (diff['delta_e'][1,0]-diff['delta_e'][0,0])<OPT['guard_skin'] and
        (diff['delta_e'][1,1]-diff['delta_e'][0,1])<OPT['guard_eyes'] and
        np.all(diff['regional'][1,:2]<=diff['regional'][0,:2]*OPT['guard_feature']))
    return bool(valid),dict(qualified=passed,patches=values,channels=spec,**diff)


def main():
    from .native_pass import perform
    return perform('lid_pigment','lid_film','p199_film',proposal,criterion,
        'front face eye bare_face left45 right45 skin',rf.Unavailable)


if __name__=='__main__':
    main()
