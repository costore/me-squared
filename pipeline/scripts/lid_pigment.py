"""Conservative periocular texture transfer through the fitted refractive lenses."""
from .common import read,write,digest,ROOT,CP
from . import response_field as rf
from .transport import LUMA
from .regions import smooth
import cv2 as cv
import numpy as np
WORK=CP/'feedback'
OPT={**rf.OPT,**read(ROOT/'configs/lid-pigment.json')}


def divide(weight,visible,center,px,opt=OPT):
    """Use three disjoint chromatic fields and a smooth safety margin around the visible eye."""
    y,x=np.indices(weight.shape)
    safe=cv.distanceTransform(visible.astype('u1'),cv.DIST_L2,5)
    clear=opt['skin_clearance_px']
    coverage=weight*smooth((safe/px-clear)/5.)
    u,v=(x-center[0])/px,(y-center[1])/px
    low=smooth((v-2.)/7.)
    high=smooth((-v-2.)/7.)
    return np.stack([coverage*high*smooth((-u-13.)/31.),
                     coverage*high*smooth((u-13.)/31.),coverage*low],axis=2).astype('f')


def unchanged(base,other,ids):
    if base.shape!=other.shape or base.ndim!=3 or not np.isfinite(base).all() or not np.isfinite(other).all():
        raise ValueError('Different pigment domain')
    changed=cv.dilate(np.any(base!=other,2).astype('u1'),np.ones((5,5),'u1'))
    return changed.ravel()[ids]==0


def source():
    return WORK/read(WORK/'response_field.json')['best']


def domain(src,lab,view,opt=OPT):
    from .evaluate import sample_regions
    from .generate_textures import png
    from .raster import sample
    if not (src/'optics.npz').is_file():
        raise rf.Unavailable('No optical path through the glasses')
    opts=dict(opt,zones=['periocular'])
    doc=rf.locate(src,lab,view,opts)
    with np.load(doc.with_suffix('.npz')) as z:
        data=dict(z)
    x,y,r,t=data['box']
    px=view['row']['face_width_px']/710.
    cx,cy=view['pts'][1,0]-x,view['pts'][168,1]-y
    center=np.array([cx,cy])+np.asarray(opt['axis_px'])*px
    masks=sample_regions(view)
    safe=(masks['skin']&~masks['glasses']&~masks['eyes']&~masks['brows'])[y:t,x:r]
    zone=divide(data['area'],safe,center,px,opt)
    counts=zone.sum((0,1))
    if counts.min()<opt['region_minimum']:
        raise rf.Unavailable('Insufficient clear lid tissue '+str(counts))
    data['area']=zone.max(2)
    data['zone']=zone
    guard=cv.dilate(data['area'],np.ones((7,7),'u1'))*safe*data['guard']
    data['guard']=guard.astype('f')
    data['support']=data['trace']*sample(data['guard'],data['sites'])
    png(doc.parent/'tissue.png',zone)
    print('Periocular coverage',counts.round(2),flush=True)
    return data


def inspect(src,lab,view):
    ctx=domain(src,lab,view)
    return [ctx['box'],ctx['zone'].sum((0,1))]


def acquire(src,lab,view,opt=OPT):
    from . import pigment_delta
    from .palpebral import map_data
    from .feedback import load_rgb
    folder=lab/'calibration'
    data=domain(src,lab,view,opt)
    path=folder/'derivative.json'
    info=folder/'derivative.npz'
    index=folder/'signed.json'
    if not index.exists():
        trials=[dict(folder=str(src.relative_to(CP)),channels={})]
        tex=map_data(src/'albedo.png')
        pulse=rf.excitation(data,opt)
        for i,sign in enumerate([1.,-1.]):
            changed=rf.project(tex,data['support'],data,pulse,sign,opt['chart_limit'])
            dest=folder/f'test_{i:02d}'
            proof=pigment_delta.export(src,dest,'albedo',changed)
            trials.append(dict(folder=str(dest.relative_to(CP)),channels=dict(albedo=proof)))
        write(index,dict(trials=trials,source=digest(src/'albedo.png')))
    chart=read(index)
    if chart['source']!=digest(src/'albedo.png') or any(
         digest(CP/z['folder']/'albedo.png')!=z['channels']['albedo']['sha'] for z in chart['trials'][1:]):
        raise ValueError('Unregistered periocular excitation')
    output=pigment_delta.capture(src,folder/'paired',view,chart['trials'],data['box'].tolist(),
                    opt['seed'],opt['calibration_samples'],conditions=((False,False),))
    spec=dict(control=digest(output/'series.json'),domain=digest(folder/'coordinates.npz'),
              inputs=digest(index),tissue=digest(folder/'tissue.png'))
    if not path.exists():
        x,y,r,t=data['box']
        frames=[load_rgb(output/f'{i:03d}.png')[y:t,x:r]@LUMA for i in range(3)]
        delta,quality=rf.derivative(*frames,data['area'],opt)
        np.savez_compressed(info,transfer=delta)
        write(path,dict(spec=spec,checks=quality,sha=digest(info)))
    result=read(path)
    if spec!=result['spec'] or digest(info)!=result['sha']:
        raise ValueError('Changed lens-dependent transfer field')
    with np.load(info) as z:
        data.update(delta=z['transfer'],excitation=rf.excitation(data,opt)*data['guard'])
    print('Contrast through fitted lenses',result['checks'],flush=True)
    return data


def calibrate(src,lab,view,opt=OPT):
    acquire(src,lab,view,opt)
    return read(lab/'calibration/derivative.json')


def codec_support(raw,guide,layers,box,inference):
    from .codec_prior import block_stat,compatible
    a,b,c,d=box
    l,t,r,u=inference
    if a<l or b<t or c>r or d>u:
        raise rf.Unavailable('The periocular fields extend past the inferred JPEG region')
    rows=[]
    for layer in np.moveaxis(layers,2,0):
        # Keep full-size sensor coordinates for the 8 by 8 DCT boundaries.
        allowed=np.zeros(raw.shape,bool)
        allowed[b:d,a:c]=layer>.37
        try:
            first,last=[block_stat(im,allowed) for im in [raw,guide]]
        except ValueError as exc:
            raise rf.Unavailable('Insufficient eye-specific JPEG block statistics') from exc
        ok=bool(compatible(first,last))
        rows.append(dict(before=first['ratio'],after=last['ratio'],active=ok,count=int(allowed.sum())))
    if not all(p['active'] for p in rows):
        raise rf.Unavailable('Periocular JPEG transfer did not reduce the measured grid')
    return rows


def inputs(parent,lab,view,opt=OPT):
    from .codec_prior import BASE
    from .palpebral import map_data
    from .feedback import load_rgb
    src=source()
    if (not (BASE/'prior.json').exists() or not read(BASE/'prior.json')['active'] or
         not (parent/'optics.npz').exists() or not (src/'optics.npz').exists() or
         any(digest(parent/f)!=digest(src/f) for f in ['optics.npz','delta.npy'])):
        raise rf.Unavailable('No unchanged lens and sculpt measurements')
    cfg=read(BASE/'prior.json')
    if cfg['photo']!=view['row']['sha256'] or digest(BASE/'guidance.npz')!=cfg['sha']:
        raise ValueError('A different photo owns the pigment prior')
    ctx=acquire(src,lab,view,opt)
    if digest(parent/'albedo.png')!=digest(src/'albedo.png'):
        eligible=unchanged(map_data(src/'albedo.png'),map_data(parent/'albedo.png'),ctx['index'])
        if np.average(eligible,weights=ctx['support'])<.72:
            raise rf.Unavailable('Too much of the optical response was changed')
        ctx['trace']*=eligible
    x,y,r,t=ctx['box']
    crop=np.s_[y:t,x:r]
    with np.load(BASE/'guidance.npz') as z:
        observed,estimate=z['luma'],z['guide']
    support=codec_support(observed,estimate,ctx['zone'],ctx['box'],read(BASE/'inference_request.json')['roi'])
    proof=lab/'calibration/eye-codec.json'
    record=dict(checks=support,inputs=cfg['sha'],roi=ctx['box'].tolist())
    if not proof.is_file():
        write(proof,record)
    if read(proof)!=record:
        raise ValueError('Unsupported JPEG prior')
    ref,filtered=observed[crop],estimate[crop]
    truth=np.log(np.maximum(.045,view['rgb'][crop].astype('f')@LUMA/255.))
    goal=truth+opt['restore_fraction']*np.log(np.maximum(.045,filtered)/np.maximum(.045,ref))
    actual=np.log(np.maximum(.045,load_rgb(parent/'matched.png')[crop]@LUMA))
    ctx.update(goal=goal,truth=truth,fitted=actual,px=view['row']['face_width_px']/710.)
    return ctx


def shoot(src,folder,view,opt=OPT):
    from .pigment_delta import capture
    ctx=inputs(src,folder.parent.parent,view,opt)
    variants=rf.trials(src,folder,ctx,opt)
    return capture(src,folder/'search',view,variants,ctx['box'].tolist(),opt['trial_seed'],opt['samples'],
                   conditions=((False,False),))


def study(src,folder,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    path=shoot(src,folder,view,opt)
    ctx=inputs(src,folder.parent.parent,view,opt)
    x,y,r,t=ctx['box']
    frames=[load_rgb(path/f'{k:03d}.png')[y:t,x:r] for k in range(len(opt['steps']))]
    values=[rf.evaluate(ctx,frame,opt) for frame in frames]
    for j,raw in enumerate(values):
        print('Eyelid transfer',j,np.round([[a[split]['residual'] for a in raw]
                 for split in ['search','second']],6),flush=True)
    ids=rf.select(values,opt)
    choice=folder/'choice.json'
    write(choice,dict(rows=values,initial=ids,sha=digest(path/'series.json'),trials=digest(folder/'trial-set.json')))
    png(folder/'study.png',np.vstack([view['rgb'][y:t,x:r].astype('f')/255.,*frames]))
    result=dict(selected=ids,attempts=[],verified=False,source=digest(choice))
    while any(ids):
        row=rf.confirm(src,folder,view,ctx,ids,opt)
        result['attempts'].append(row)
        if ids==row['accepted']:
            result.update(selected=ids,trial=row['trial'],verified=True)
            break
        if np.count_nonzero(ids)<=np.count_nonzero(row['accepted']):
            raise ValueError('The second resolution cannot add a region')
        ids=row['accepted']
    write(folder/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Estimate the refractive transfer of small pigment changes along the fitted eyelids. Keep the visible globe, brows, frame, previous pigment edits and UV seam neighbourhood excluded. Require independent improvements at both scales."""
    from .pigment_delta import adopt
    if not (parent/'optics.npz').is_file():
        raise rf.Unavailable('No registered frame')
    original=source()
    control=original if digest(parent/'albedo.png')==digest(original/'albedo.png') else parent
    trial=folder/'diagnostic'/control.name
    result=study(control,trial,view)
    if not result['verified']:
        raise rf.Unavailable('No independent refracted skin zone passed the high-resolution test')
    proof=adopt(folder,parent,'albedo',result['trial'])
    cfg['native']=dict(lid_pigment=dict(channels=dict(albedo=proof)))
    return dict(origin=control.name,selection=result['selected'],gains=[OPT['steps'][i] for i in result['selected']],
                evidence=digest(trial/'solution.json'),chart=read(folder/'calibration/derivative.json'),
                caveat='Only the visible skin was fitted. Depth of the crease is not determined by the photograph.')


def criterion(parent,folder,before,after):
    from .feedback import load_rgb
    from .complexion import consistency
    from .analyze_photos import selected
    edit=read(folder/'changes.json')['updates']
    path=folder/'diagnostic'/edit['origin']
    result=read(path/'solution.json')
    spec=read(folder/'prepared.json')['statistics']['channels']['albedo']
    if (not result['verified'] or result['source']!=digest(path/'choice.json') or
         digest(path/'solution.json')!=edit['evidence'] or spec['sha']!=digest(folder/'albedo.png') or
         spec['source']!=digest(parent/'albedo.png')):
        raise ValueError('Changed eyelid atlas')
    ctx=inputs(parent,folder,selected()[0])
    x,y,r,t=ctx['box']
    rows=[rf.evaluate(ctx,load_rgb(p/'matched.png')[y:t,x:r],OPT) for p in [parent,folder]]
    ok={OPT['zones'][j]:all(rf.improvement(rows[0][j][k],rows[1][j][k],OPT)
               for k in ['search','second']) for j in np.flatnonzero(result['selected'])}
    d=consistency(parent,folder,before,after,['periocular','eyes','skin','brows','glasses'])
    g=OPT['gate']
    qualified=(bool(ok) and all(ok.values()) and d['dino'][1]<=d['dino'][0]*g['dino'] and
        d['aligned'][1]>=d['aligned'][0]-g['aligned'] and
        (d['delta_e'][1,0]-d['delta_e'][0,0])<OPT['guard_skin'] and
        (d['delta_e'][1,1]-d['delta_e'][0,1])<OPT['guard_eyes'] and
        np.all(d['regional'][1,:2]<=d['regional'][0,:2]*OPT['guard_feature']))
    return bool(qualified),dict(qualified=ok,patches=rows,seams=spec['seams'],**d)


def main():
    from .native_pass import perform
    return perform('residual_polish','lid_pigment','p198_lids',proposal,criterion,
          'front face eye bare_face skin left45 right45',rf.Unavailable)


if __name__=='__main__':
    main()
