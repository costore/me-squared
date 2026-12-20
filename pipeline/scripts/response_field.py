"""Calibrate per-frequency albedo transfer with an antithetic Cycles exposure pair."""
from . import ray_map
import cv2 as cv
import numpy as np
from .common import ROOT,CP,read,write,digest
from .regions import smooth,blur
from .transport import LUMA
from . import skin_phase as phase

WORK=CP/'feedback'
OPT=read(ROOT/'configs/response-field.json')


class Unavailable(ValueError):
    pass


def gate(x,pair):
    a,b=pair
    return smooth((x-a)/(b-a))


def visibility(surface,error,fibre,tone,px,opt=OPT):
    if (not surface.shape==tone.shape==error.shape==fibre.shape or tone.ndim!=2 or not px>0.):
        raise ValueError('Mismatched incidence fields')
    result=gate(surface,opt['depth_gate'])*(1.-gate(error,opt['colour_gate']))
    result*=gate(fibre,opt['hair_gate'])*gate(tone,opt['dark_gate'])
    # Darkness relative to a smooth surround also detects spots on pale skin.
    low=blur(tone,1.14*px)
    isolate=blur(tone,7.41*px)-low
    gx,gy=cv.Sobel(low,cv.CV_32F,1,0),cv.Sobel(low,cv.CV_32F,0,1)
    slope=np.hypot(gx,gy)*px*.125
    protect=np.maximum(isolate/opt['max_dark'],slope/opt['max_slope'])
    size=max(1,int(round(px*2.1)))*2+1
    blocked=cv.dilate(smooth((protect-.43)/.57),cv.getStructuringElement(cv.MORPH_ELLIPSE,(size,size)))
    return result*(1.-blocked)


def derivative(base,positive,negative,weight,opt=OPT):
    if not (base.shape==positive.shape==negative.shape==weight.shape and weight.sum()>100):
        raise ValueError('Insufficient coverage in radiometric pair')
    ref,p,n=[np.log(np.maximum(.035,v)) for v in (base,positive,negative)]
    change=.5*(p-n)
    bias=.5*(p+n)-ref
    def rms(v):
        return float(np.sqrt(np.average(v*v,weights=weight)))
    s=rms(change)
    e=rms(bias)
    if s<opt['minimum_signal'] or e>opt['max_nonlinearity']*s:
        raise ValueError('The paired difference does not isolate incremental pigmentation')
    return change,dict(bias_rms=e,signal_rms=s,ratio=e/s)


def recover(probe,measured,error,valid,px,opt=OPT):
    """Estimate a complex response independently in supported camera neighbourhoods."""
    from scipy.ndimage import gaussian_filter
    if not (probe.shape==measured.shape==error.shape==valid.shape and min(valid.shape)>20 and px>0):
        raise ValueError('Invalid local transfer field')
    size=max(30,round(opt['tile']*.5*px)*2)
    hop=max(6,round(opt['hop']*px))
    pad=size//2
    taper=np.sqrt(np.outer(np.hanning(size),np.hanning(size)))
    fr=np.fft.fftfreq(size)*px
    dist=np.hypot(fr[:,None],fr[None,:])
    a,b,c,d=opt['cutoff']
    active=gate(dist,(a,b))*(1.-gate(dist,(c,d)))
    def extension(x):
        return np.pad(x-blur(x,px*2.8),pad,mode='reflect')
    x,y,z=[extension(v) for v in (probe,measured,error)]
    mask=np.pad(valid,pad)
    result=np.zeros(x.shape,'d')
    norm=np.zeros_like(result)
    def avg(f):
        return gaussian_filter(f,opt['spatial_sigma'],mode='wrap')
    stats=[]
    minimum=taper.sum()*.076
    for i in range(0,valid.shape[0],hop):
        for j in range(0,valid.shape[1],hop):
            ix=np.s_[i:i+size,j:j+size]
            local=taper*mask[ix]
            if local.sum()<minimum:
                continue
            X,Y,R=np.fft.fft2([local*x[ix],local*y[ix],local*z[ix]])
            cross=avg(X*Y.conjugate())
            energy=avg(abs(X)**2)
            observed=avg(abs(Y)**2)
            coherence=abs(cross)**2/np.maximum(1.e-10,energy*observed)
            filt=gate(coherence,opt['coherence'])*active
            if filt.sum()<.025*active.sum():
                continue
            inverse=cross/(observed+opt['damping']**2*energy+.000017)
            step=np.fft.ifft2(R*filt*inverse).real
            result[ix]+=taper*step
            norm[ix]+=taper**2
            stats.append([np.sum(filt)/np.sum(active),np.average(abs(inverse),weights=filt)])
    if not stats:
        raise Unavailable('No locally identifiable transfer')
    field=(result/np.maximum(norm,.17))[pad:-pad,pad:-pad]
    field=field-blur(field,px*3.7)
    # Reject responses next to the crop boundary where derivative windows
    # cannot distinguish reflected illumination from spatial texture.
    y,x=np.indices(field.shape)
    margin=np.minimum(np.minimum(y,field.shape[0]-1-y),np.minimum(x,field.shape[1]-1-x))
    field*=smooth((margin/px-3.)/7.)
    np.clip(field,-opt['limit'],opt['limit'],out=field)
    return field.astype('f'),dict(used=len(stats),gain=np.percentile(stats,[10,50,90],axis=0))


def anchor():
    return WORK/read(WORK/'brow_separation.json')['best']


def locate(src,lab,view,opt=OPT):
    from .regions import linear
    from .raster import sample
    from .evaluate import sample_regions
    from .palpebral import map_data
    from .generate_textures import load_level,png
    from .lid_continuity import divisions,keep
    if not (src/'optics.npz').is_file():
        raise Unavailable('No camera-registered optical frame')
    rays=lab/'rays'/src.name
    ray_map.capture(src,rays)
    meta=lab/'calibration/coordinates.json'
    output=meta.with_suffix('.npz')
    spec=dict(source=src.name,rays=digest(rays/'valid.json'),photo=view['row']['sha256'],
              pigment=digest(src/'albedo.png'),settings=opt)
    if meta.exists():
        if read(meta)['spec']!=spec or digest(output)!=read(meta)['sha']:
            raise ValueError('The measured response domain differs')
        return meta
    atlas=map_data(src/'albedo.png')
    rect=phase.extent(view,opt['box'])
    a,b,c,d=rect
    crop=np.s_[b:d,a:c]
    raw=ray_map.exposure(rays,'bare')[crop]
    screen,weight=ray_map.recover(raw,atlas.shape[:2])
    colour=ray_map.exposure(rays,'control')[crop]
    strands=ray_map.exposure(rays,'visible')[crop][:,:,2]
    fibre=np.clip(strands/np.maximum(.016,raw[:,:,2]),0.,1.)
    error=np.linalg.norm(linear(sample(atlas,screen))-colour,axis=2)
    photo=view['rgb'][crop].astype('f')/255.
    px=view['row']['face_width_px']/710.
    visible=visibility(weight,error,fibre,photo@LUMA,px,opt)
    tags=sample_regions(view)
    regions=[]
    for zone in opt['zones']:
        ok=tags[zone][crop]
        clearance=cv.distanceTransform(ok.astype('u1'),cv.DIST_L2,5)/px
        confidence=smooth((clearance-opt['guard'])/opt['fade'])*visible
        regions.append(confidence)
    layers=np.stack(regions,axis=2)
    area=layers.max(axis=2)
    if np.min(layers.sum(axis=(0,1)))<opt['minimum_mass']:
        raise Unavailable('Too little matched tissue under the fitted optical frame')
    # Let the calibration extend a little beyond the area under evaluation,
    # without crossing occlusions, islands or sensitive features.
    guard=cv.dilate(area,np.ones((13,13),'u1'))*visible
    pts=screen[guard>.003]
    x,y=np.maximum(0,np.floor(pts.min(axis=0)-6.)).astype(int)
    r,t=np.minimum(atlas.shape[1::-1],np.ceil(pts.max(axis=0)+6.)).astype(int)
    local=(screen-[x,y]).astype('f')
    cells=ray_map.OPT['uv_edge_texel_limit']
    back,trust=ray_map.reverse(local,weight,(t-y,r-x),weight.shape,cells)
    iy,ix=np.nonzero((trust>.58)&(sample(guard,back)>.001))
    pos=back[iy,ix]
    drift=np.linalg.norm(sample(local,pos)-np.c_[ix,iy],axis=1)
    valid=smooth((.464-drift)/.358)*smooth((trust[iy,ix]-.58)/.30)
    _,_,q,uv=load_level(0,1)
    valid*=keep(np.c_[ix+x,iy+y],divisions(q,uv,atlas.shape[:2]))
    use=valid>.001
    sites=pos[use]
    trace=valid[use].astype('f')
    index=((iy[use]+y)*atlas.shape[1]+ix[use]+x).astype('i')
    coverage=trace*sample(guard,sites)
    stats=dict(rgb_error=np.percentile(error[area>.16],[50,90,99.]),
              colour_support=float(area.sum()),confidence=layers.sum(axis=(0,1)),texels=len(index),
              reciprocal=np.percentile(drift[use],[50,90,99.]))
    if stats['rgb_error'][1]>.022 or stats['reciprocal'][1]>.326:
        raise Unavailable('The inverse surface projection is ambiguous')
    meta.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output,sites=sites,index=index,trace=trace,support=coverage.astype('f'),
                        guard=guard,zone=layers,area=area,box=rect)
    png(meta.parent/'support.png',layers)
    write(meta,dict(spec=spec,sha=digest(output),statistics=stats))
    print('Skin response support',stats,flush=True)
    return meta


def project(tex,mask,tissue,field,gain,limit):
    from .raster import sample
    if not np.isfinite(field).all() or limit>.1 or limit<=0.:
        raise ValueError('Invalid calibrated pigment step')
    result=tex.copy()
    raw=result.reshape(-1,3)
    points=tissue['sites']
    change=np.clip(sample(field,points,cv.INTER_CUBIC)*gain,-limit,limit)
    factor=np.exp(change*mask).astype('f')
    raw[tissue['index']]*=factor[:,None]
    return np.clip(result,0.,1.,out=result)


def acquire(src,lab,view,opt=OPT):
    from . import pigment_delta
    from .palpebral import map_data
    if src!=anchor():
        raise ValueError('A different sculpt owns the response chart')
    domain=locate(src,lab,view,opt)
    base=domain.parent
    tex=map_data(src/'albedo.png')
    trials=[dict(folder=str(src.relative_to(CP)),channels={})]
    with np.load(domain.with_suffix('.npz')) as z:
        tissue=dict(z)
    box=tissue['box'].tolist()
    code=excitation(tissue,opt)
    for i,sign in enumerate((1.,-1.),1):
        dest=base/f'excitation_{i}'
        image=project(tex,tissue['support'],tissue,code,sign,opt['chart_limit'])
        proof=pigment_delta.export(src,dest,'albedo',image)
        trials.append(dict(folder=str(dest.relative_to(CP)),channels=dict(albedo=proof)))
    return pigment_delta.capture(src,base/'paired',view,trials,box,opt['seed'],opt['calibration_samples'],
                                  conditions=((False,False),))


def excitation(tissue,opt=OPT):
    rng=np.random.default_rng(opt['seed'])
    code=rng.normal(0.,1.,tissue['guard'].shape).astype('f')
    code-=blur(code,2.1)
    return np.clip(code*opt['chart_amplitude'],-opt['chart_limit'],opt['chart_limit'])


def calibrate(src,lab,view,opt=OPT):
    from .feedback import load_rgb
    from .optical_series import check
    folder=lab/'calibration'
    path=folder/'paired'
    if not (path/'series.json').is_file():
        path=acquire(src,lab,view,opt)
    else:
        locate(src,lab,view,opt)
        if not check(path,read(path/'series.json')):
            path=acquire(src,lab,view,opt)
        spec=read(path/'plan.json')
        if (spec['model']!=digest(src/'portrait.blend') or spec['seed']!=opt['seed']
             or spec['samples']!=opt['calibration_samples'] or len(spec['trials'])!=3):
            raise ValueError('Mismatched spectral illumination chart')
        if any(t.get('channels') and digest(CP/t['folder']/'albedo.png')!=t['channels']['albedo']['sha']
              for t in spec['trials']):
            raise ValueError('Unrecognised calibration pigment')
    coords=folder/'coordinates.npz'
    with np.load(coords) as z:
        tissue=dict(z)
    proof=dict(observation=digest(path/'series.json'),domain=digest(coords))
    file=folder/'derivative.npz'
    info=file.with_suffix('.json')
    if not info.is_file():
        a,b,c,d=tissue['box']
        y=[load_rgb(path/f'{i:03d}.png')[b:d,a:c]@LUMA for i in range(3)]
        diff,stats=derivative(*y,tissue['area'],opt)
        np.savez_compressed(file,transfer=diff)
        write(info,dict(spec=proof,sha=digest(file),checks=stats))
        print('Differential Cycles signal',stats,flush=True)
    if read(info)['sha']!=digest(file) or read(info)['spec']!=proof:
        raise ValueError('Invalid stored illumination measurement')
    with np.load(file) as z:
        tissue.update(delta=z['transfer'],excitation=excitation(tissue,opt)*tissue['guard'])
    return tissue


def inputs(parent,lab,view,opt=OPT):
    from .feedback import load_rgb
    from .codec_prior import BASE
    from .palpebral import map_data
    src=anchor()
    if not (BASE/'prior.json').exists() or not read(BASE/'prior.json')['active']:
        raise Unavailable('A bounded JPEG estimate is required for this texture study')
    if any(not (src/f).is_file() or not (parent/f).is_file() or digest(src/f)!=digest(parent/f)
           for f in ['optics.npz','delta.npy','bindings.npz']):
        raise Unavailable('The projection or combing changed after the measured controls')
    guide_meta=read(BASE/'prior.json')
    if guide_meta['photo']!=view['row']['sha256'] or digest(BASE/'guidance.npz')!=guide_meta['sha']:
        raise ValueError('JPEG prior for a different portrait')
    ctx=calibrate(src,lab,view,opt)
    if parent!=src:
        values=[map_data(p/'albedo.png').reshape(-1,3)[ctx['index']] for p in (src,parent)]
        if not np.array_equal(*values):
            raise Unavailable('Material changed inside the measured area')
    a,b,c,d=ctx['box']
    crop=np.s_[b:d,a:c]
    with np.load(BASE/'guidance.npz') as z:
        photo,guide,sure=[z[k][crop] for k in ('luma','guide','valid')]
    ctx['zone']*=sure[:,:,None]
    ctx['area']*=sure
    truth=np.log(np.maximum(.04,view['rgb'][crop].astype('f')@LUMA/255.))
    goal=truth+opt['restore_fraction']*np.log(np.maximum(.04,guide)/np.maximum(.04,photo))
    sample=np.log(np.maximum(.04,load_rgb(parent/'matched.png')[crop]@LUMA))
    px=view['row']['face_width_px']/710.
    ctx.update(px=px,truth=truth,goal=goal,fitted=sample)
    return ctx


def solve(ctx,opt=OPT):
    prior=ctx['goal']
    goal=prior+opt['camera_gain']*(prior-blur(prior,ctx['px']*opt['camera_radius']))
    step,stats=recover(ctx['excitation'],ctx['delta'],goal-ctx['fitted'],ctx['guard'],ctx['px'],opt)
    # A zero-mean log change in each anatomical domain keeps its light level.
    for m in np.moveaxis(ctx['zone'],-1,0):
        step-=m*np.sum(m*step)/max(np.sum(m*m),1.)
    return np.clip(step,-opt['limit'],opt['limit']),stats


def trials(parent,folder,ctx,opt=OPT):
    from .palpebral import map_data
    from .raster import sample
    from . import pigment_delta
    from .generate_textures import png
    spec=dict(model=digest(parent/'portrait.blend'),source=parent.name,
         chart=digest(folder.parent.parent/'calibration/derivative.json'),settings=opt)
    f=folder/'trial-set.json'
    if f.exists():
        doc=read(f)
        if (doc['input']!=spec or any(t['channels'] and
                 digest(CP/t['folder']/'albedo.png')!=t['channels']['albedo']['sha'] for t in doc['trials'])):
            raise ValueError('A different skin chart owns these calibrated materials')
        return doc['trials']
    step,stats=solve(ctx,opt)
    tex=map_data(parent/'albedo.png')
    rows=[dict(folder=str(parent.relative_to(CP)),channels={})]
    area=sample(ctx['area'],ctx['sites'])*ctx['trace']
    for i,amount in enumerate(opt['steps'][1:],1):
        updated=project(tex,area,ctx,step,amount,opt['limit'])
        dest=folder/'variants'/f'{i:02d}'
        proof=pigment_delta.export(parent,dest,'albedo',updated)
        rows.append(dict(folder=str(dest.relative_to(CP)),channels=dict(albedo=proof)))
    png(folder/'strength.png',.5+step*ctx['area']/(2.*opt['limit']))
    np.savez_compressed(folder/'direction.npz',step=step)
    write(f,dict(input=spec,trials=rows,summary=stats))
    print('Estimated frequency inversion',stats,flush=True)
    return rows


def shoot(parent,folder,view,opt=OPT):
    from .pigment_delta import capture
    ctx=inputs(parent,folder.parent.parent,view,opt)
    variants=trials(parent,folder,ctx,opt)
    return capture(parent,folder/'search',view,variants,ctx['box'].tolist(),opt['trial_seed'],
                opt['samples'],((False,False),))


def improvement(a,b,opt=OPT):
    g=opt['gate']
    low,high=g['contrast']
    return bool(b['residual']<a['residual']*(1.-opt['minimum_gain']) and
        b['prior_error']<a['prior_error']*(1.-opt['minimum_gain']) and
        b['spectral']<max(.047,a['spectral']*1.009) and
        b['bands'][0]['corr']>=a['bands'][0]['corr']+.012 and
        low<=b['contrast']<=high and abs(b['drift']-a['drift'])<g['drift'])


def select(data,opt=OPT):
    """A held-out failure reverts the zone. Never search a second time on those pixels."""
    ids=[]
    for j,initial in enumerate(data[0]):
        a=initial['search']
        def score(i):
            b=data[i][j]['search']
            return (b['residual']/a['residual']+b['prior_error']/a['prior_error']+
                  .68*b['spectral']+.44*abs(.95-b['contrast']))
        ok=[i for i,b in enumerate(data) if i and improvement(a,b[j]['search'],opt)]
        i=min(ok,key=score,default=0)
        ids.append(i if i and improvement(initial['second'],data[i][j]['second'],opt) else 0)
    return ids


def spatial_gain(layers,ids,opt=OPT):
    if (layers.ndim!=3 or len(ids)!=layers.shape[2] or
                 any(i<0 or i>=len(opt['steps']) for i in ids)):
        raise ValueError('Invalid region choice')
    return layers@np.asarray(opt['steps'],'f')[ids]


def evaluate(ctx,image,settings=OPT):
    yy,xx=np.indices(ctx['area'].shape)
    m=ctx['px']
    odd=(xx//max(1,round(28*m))+yy//max(1,round(26*m)))%2
    signal=np.log(np.maximum(.04,image@LUMA))
    def rate(w):
        return phase.measure(ctx['truth'],ctx['goal'],signal,w,m)
    return [dict(search=rate(q*(odd==0)),second=rate(q*(odd==1))) for q in np.moveaxis(ctx['zone'],-1,0)]


def examine(parent,folder,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    path=shoot(parent,folder,view,opt)
    ctx=inputs(parent,folder.parent.parent,view,opt)
    a,b,c,d=ctx['box']
    images=[load_rgb(path/f'{i:03d}.png')[b:d,a:c] for i in range(len(opt['steps']))]
    data=[evaluate(ctx,im,opt) for im in images]
    for i,row in enumerate(data):
        print('Measured zones',i,np.round([[t['search'][k] for k in ('residual','contrast','spectral','drift')]
            +[t['search']['bands'][0]['corr']] for t in row],5).ravel(),flush=True)
    choice=select(data,opt)
    doc=dict(exposures=digest(path/'series.json'),rows=data,proposed=choice,
             trials=digest(folder/'trial-set.json'))
    png(folder/'study.png',np.vstack([view['rgb'][b:d,a:c].astype('f')/255.,*images]))
    write(folder/'choice.json',doc)
    return doc


def resolution(ctx,image,box,native,crops,opt=OPT):
    # Compare on the common sensor grid. The extra 4K contrast is measured
    # separately and only guards against aliasing or loss of fine detail.
    h,w=image.shape[:2]
    if abs(w-native[0]*h/native[1])>1. or w<native[0] or image.ndim!=3:
        raise ValueError('Inconsistent in-camera refinement scale')
    x,y,r,t=ctx['box']
    if min(box[0]-x,box[1]-y,r-box[2],t-box[3])<0:
        raise ValueError('A requested 4K patch falls outside the measured area')
    sensor=cv.resize(image,tuple(native),interpolation=cv.INTER_AREA)[y:t,x:r]
    values=np.log(np.maximum(.04,sensor@LUMA))
    out=[]
    for j,region in enumerate(crops):
        a,b,c,d=region
        a=max(a,box[0]+6)
        b=max(b,box[1]+6)
        c=min(c,box[2]-6)
        d=min(d,box[3]-6)
        roi=np.s_[b-y:d-y,a-x:c-x]
        mask=ctx['zone'][roi][:,:,j]
        if mask.sum()<360:
            raise Unavailable('No verified high-resolution skin exposures')
        raw=phase.measure(ctx['truth'][roi],ctx['goal'][roi],values[roi],mask,ctx['px'])
        p,k,z,g=np.rint(np.r_[a,b,c,d]*np.tile([w/native[0],h/native[1]],2)).astype(int)
        tone=np.log(np.maximum(.04,image[k:g,p:z]@LUMA))
        u=cv.resize(mask,(z-p,g-k))
        raw.update(extra=np.sqrt(np.average((tone-blur(tone,.75))**2,weights=u)))
        out.append(raw)
    return out


def at_scale(a,b,opt=OPT):
    lo,hi=opt['gate']['energy']
    return bool(improvement(a,b,opt) and lo*a['extra']<=b['extra']<=hi*a['extra'])


def prepare_trial(parent,folder,ctx,indices,opt=OPT):
    from .palpebral import map_data
    from .raster import sample
    from .pigment_delta import export
    specs=read(folder/'trial-set.json')['trials']
    if len(set(indices))==1:
        return specs[indices[0]]
    label='_'.join(str(i) for i in indices)
    dest=folder/f'joint_{label}'
    tex=map_data(parent/'albedo.png')
    with np.load(folder/'direction.npz') as z:
        step=sample(z['step'],ctx['sites'],cv.INTER_CUBIC)
    # Independent domains are disjoint in the source frame. Apply the
    # clamp before fading across a protected boundary for each zone.
    support=sample(ctx['zone'],ctx['sites'])
    params=np.asarray(opt['steps'],'f')[indices]
    valid=spatial_gain(ctx['zone'],indices,opt)
    if not valid.max()>0.:
        raise ValueError('Empty combined skin revision')
    delta=np.clip(step[:,None]*params,-opt['limit'],opt['limit'])
    move=(delta*support).sum(1)*ctx['trace']
    tex.reshape(-1,3)[ctx['index']]*=np.exp(move)[:,None]
    evidence=export(parent,dest,'albedo',np.clip(tex,0.,1.,out=tex))
    return dict(folder=str(dest.relative_to(CP)),channels=dict(albedo=evidence))


def confirm(src,folder,view,ctx,indices,opt=OPT):
    from .feedback import load_rgb
    from .pigment_delta import capture
    from .generate_textures import png
    settings=opt['proof']
    native=list(view['rgb'].shape[1::-1])
    height=settings['height']
    shape=[round(height*native[0]/native[1]),height]
    rois=[phase.extent(view,k) for k in settings['crops']]
    x,y,r,t=ctx['box']
    box=[max(int(x),min(k[0] for k in rois)-11),max(int(y),min(k[1] for k in rois)-11),
         min(int(r),max(k[2] for k in rois)+11),min(int(t),max(k[3] for k in rois)+11)]
    origin=read(folder/'trial-set.json')['trials'][0]
    joint=prepare_trial(src,folder,ctx,indices,opt)
    dst=folder/('proof_'+'_'.join(str(v) for v in indices))
    series=capture(src,dst,view,[origin,joint],box,settings['seed'],settings['samples'],
                   conditions=((False,False),),target=shape)
    left,top,right,bottom=read(series/'plan.json')['box']
    frames,stats=[],[]
    for i in range(2):
        rgb=load_rgb(series/f'{i:03d}.png')
        stats.append(resolution(ctx,rgb,box,native,rois,opt))
        frames.append(rgb[top+12:bottom-12,left+12:right-12].copy())
    png(dst/'4k-proof.png',np.vstack(frames))
    allowed=[i if i and at_scale(a,b,opt) else 0 for i,a,b in zip(indices,*stats,strict=True)]
    out=dict(source=src.name,requested=indices,accepted=allowed,rows=stats,
         measurements=digest(series/'series.json'),trial=joint,colour=digest(CP/joint['folder']/'albedo.png'))
    print('Full scale',indices,allowed,np.round([[v['residual'] for v in z] for z in stats],6),flush=True)
    write(dst/'audit.json',out)
    return out


def study(src,folder,view,opt=OPT):
    proposal=examine(src,folder,view,opt)
    ctx=inputs(src,folder.parent.parent,view,opt)
    indices=proposal['proposed']
    result=dict(initial=indices,verified=False,attempts=[],search=digest(folder/'choice.json'),
          scope='Exposure tests use two random seeds and camera resolutions. Both see the same subject and source pose.')
    while any(indices):
        item=confirm(src,folder,view,ctx,indices,opt)
        result['attempts'].append(item)
        if indices==item['accepted']:
            result.update(verified=True,selected=indices,trial=item['trial'])
            break
        if sum(i>0 for i in item['accepted'])>=sum(i>0 for i in indices):
            raise ValueError('The scale check must remove at least one unsupported area')
        indices=item['accepted']
    write(folder/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Calibrate the incremental optical transfer of pigment using signed test exposures. Select per-region strength with interleaved spatial checks. Reject zones independently on a second exposure pair at 4K."""
    from .pigment_delta import adopt
    if not view.get('ann',{}).get('frames') or not (parent/'optics.npz').is_file():
        raise Unavailable('No known directional lens and skin association')
    lab=folder/'diagnostic'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise Unavailable('None of the zones retained a joint response improvement at both scales')
    proof=adopt(folder,parent,'albedo',result['trial'])
    cfg['native']=dict(response_field=dict(channels=dict(albedo=proof)))
    return dict(regions=dict(zip(OPT['zones'],[OPT['steps'][i] for i in result['selected']],strict=True)),
                 search=digest(lab/'solution.json'),observation=read(folder/'calibration/coordinates.json')['statistics'],
                 calibration=read(folder/'calibration/derivative.json')['checks'],
                 note='The excitation charts are discarded. Geometry, micro-normal and roughness are unchanged.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    from .analyze_photos import selected
    proof=read(folder/'prepared.json')['statistics']['channels']['albedo']
    lab=folder/'diagnostic'/parent.name
    result=read(lab/'solution.json')
    if (not result['verified'] or proof['sha']!=digest(folder/'albedo.png') or
         proof['source']!=digest(parent/'albedo.png') or result['search']!=digest(lab/'choice.json')):
        raise ValueError('Unverified pigment response transfer')
    view=selected()[0]
    ctx=inputs(parent,folder,view)
    a,b,c,d=ctx['box']
    rows=[evaluate(ctx,load_rgb(p/'matched.png')[b:d,a:c]) for p in (parent,folder)]
    zones=OPT['zones']
    verified={}
    for j,name in enumerate(zones):
        if result['selected'][j]:
            verified[name]=all(improvement(rows[0][j][key],rows[1][j][key]) for key in ('search','second'))
    detail=consistency(parent,folder,before,after,zones+['skin','head'])
    g=OPT['gate']
    ok=(len(verified)>0 and all(verified.values()) and
             detail['dino'][1]<=detail['dino'][0]*g['dino'] and
             detail['aligned'][1]>=detail['aligned'][0]-g['aligned'] and
             np.max(detail['delta_e'][1]-detail['delta_e'][0])<g['colour'] and
             np.all(detail['regional'][1,:3]<=detail['regional'][0,:3]*g['regional']))
    return bool(ok),dict(registration=verified,paired=rows,seams=proof['seams'],**detail)


def main():
    from .native_pass import perform
    return perform('glabella','response_field','p192_response',proposal,criterion,
                'front face eye bare_face skin left45 right45 left90 right90',Unavailable)


if __name__=='__main__':
    main()
