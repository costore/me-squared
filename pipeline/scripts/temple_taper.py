"""Redistribute existing temple shaft widths and projected coverage without moving roots."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import temporal_spacing as previous
from . import scalp_partition as layer,falloff as f

WORK=CP/'feedback'
OPT=dict(previous.OPT,**read(ROOT/'configs/temple-taper.json'))


def apply(p,r,d,w,mode,opt=OPT):
    values=np.asarray(mode)
    if (values.shape!=(4,) or not np.all((values>=0.)&(values<1.)) or not np.all((w>=0.)&(w<=1.)) or
            not np.isfinite(p).all() or not np.isfinite(d).all() or not np.all(r>0.) or
            r.shape!=p.shape[:-1] or len(w)!=len(p) or d.shape!=w.shape):
        raise ValueError('Unusable hair section')
    if not np.any(values):
        return p.copy(),r.copy()
    taper,reach,slope,lower=values
    v=np.exp(-.5*((p[:,0,1]-opt['centre_mm'])/opt['height_sigma_mm'])**2)
    g=np.exp(-.5*((d-opt['tip_mm'])/opt['tip_sigma_mm'])**2)
    support=w*v*g
    # Reduce the spread of thick and thin shafts near the front. Increased outward
    # length compensates projected coverage in the frontal camera alone.
    log_ratio=np.log(opt['target_radius_mm']/r[:,0])
    thick=np.clip((r[:,0]-.022)/.010,0.,1.)
    width=np.exp(support*(taper*log_ratio-lower*thick))
    target=np.clip(r[:,0]*width,*opt['width_mm'])
    radii=r*(target/r[:,0])[:,None]
    delta=(p-p[:,:1])*support[:,None,None]*[reach,-slope,-slope]
    shift=np.linalg.norm(delta,axis=2).max(1)
    q=p+delta*np.minimum(1.,opt['max_shift_mm']/np.maximum(1.e-7,shift))[:,None,None]
    disabled=support<.0001
    q[disabled]=p[disabled]
    radii[disabled]=r[disabled]
    return q.astype(p.dtype),radii.astype(r.dtype)


def passed(photo,pairs,opt=OPT):
    return previous.passed(photo,pairs,opt)


GRADE=dict(OPT,**read(ROOT/'configs/temple-grade.json'))


def grade(r,response,w,strength,opt=OPT):
    if (response.shape!=(len(r),) or response.shape!=w.shape or not np.isfinite(response).all()
             or not 0.<=strength<=.52 or not np.all((w>=0.)&(w<=1.))):
        raise ValueError('Unbounded frontal correction')
    if strength==0.:
        return r.copy()
    shift=np.clip(response,-.32,.32)*w*strength
    target=np.clip(r[:,0]*np.exp(shift),*opt['width_mm'])
    return np.where((w>0.)[:,None],r*(target/r[:,0])[:,None],r).astype(r.dtype)


def package(src,lab,opt=OPT,view=None):
    from .anchor import Contact,stats
    from .strand_bundle import package as save
    from .temple_light import registry
    area,p,r,n=registry(src,opt)
    dist=area['xy'][:,0]+opt['distance_mm'][0]
    w=area['w']*np.exp(-.5*((p[:,0,1]-opt['centre_mm'])/7.6)**2)
    form=lab/'motion.json'
    asset=lab/'motion.npz'
    req=dict(input=digest(src/'portrait.blend'),photo=digest(src/'matched.png'),options=opt)
    if not form.exists():
        scalp=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
        moves=[]
        records=[]
        if len(opt['parameters'])==5:
            section=next(item for item in f.tc.targets(view) if item['sign']==opt['sign'])
            response=f.image_prior(src,view,section,p,opt)
        for mode in opt['modes']:
            q,t=apply(p,r,dist,area['w'],mode[:4],opt)
            if len(mode)==5:
                t=grade(t,response,area['w'],mode[-1],opt)
            roots=scalp.distance(q[:,[0,-1]])[0]
            clipped=roots[:,1]<opt['tip_floor']
            q[clipped],t[clipped]=p[clipped],r[clipped]
            result=stats(scalp.distance(q[:,[0,-1]])[0])
            shift=np.linalg.norm(q-p,axis=2).max(1)
            if (result['unattached'] or result['submerged_tips'] or not np.array_equal(q[:,0],p[:,0])
                 or np.min(t)<=0. or shift.max()>opt['max_shift_mm']+1.e-5):
                raise f.Weak('Unsafe hair attachment')
            moves.append((q,t))
            changed=(shift>.001)|(np.abs(t[:,0]-r[:,0])>1.e-5)
            records.append(dict(contacts=result,max_shift_mm=shift.max(),protected=int(clipped.sum()),
                     changes=int(changed.sum()),root_change=np.percentile(t[:,0]/r[:,0],[1,10,90,99])))
        samples,radii=map(np.stack,zip(*moves))
        info=save(asset,n,area['ids'],samples,radii,opt['modes'])
        write(form,dict(info,records=records,request=req,sign=opt['sign']))
    data=read(form)
    if data['request']!=req or data['digest']!=digest(asset):
        raise ValueError('Changed scalp master')
    with np.load(asset) as z:
        if (not np.array_equal(area['ids'],z['ids']) or not np.array_equal(z['points'][0],p)
                or not np.array_equal(z['radii'][0],r) or not (z['points'][:,:,0]==p[None,:,0]).all()):
            raise ValueError('Unregistered scalp roots')
    return data,dist,w


def study(src,lab,view,opt=OPT):
    from .production_batches import on
    motion,d,w=package(src,lab,opt,view)
    trials=[dict(mode=i,hide=False) for i in range(len(opt['modes']))]
    with on('CPU'):
        photo,side=layer.angles(src,lab/'fit',view,motion,d,w,trials,opt)
        metric=[previous.contrast(r) for r in side[0]]
        i=previous.choose(photo,metric,opt)
        screening=dict(source=digest(lab/'motion.json'),frontal=photo,temple=metric,index=i)
        write(lab/'screening.json',screening)
        print('Side hair',i,flush=True)
        record=dict(source=digest(lab/'screening.json'),passes=False,index=i)
        if i is not None:
            observed,angles=layer.angles(src,lab/'verify',view,motion,d,w,[trials[0],trials[i]],opt,True)
            pairs=[[previous.contrast(row) for row in rows] for rows in angles]
            record.update(passes=passed(observed,pairs,opt),frontal=observed,angles=pairs)
    dest=lab/'decision.json'
    if not dest.exists():
        write(dest,record)
    return read(dest)


def choice(record,screen,n):
    i=screen['index']
    if record['index']!=i or (i is not None and not 0<i<n):
        raise ValueError('Unresolved temple trial')
    if i is None:
        raise f.Weak('No frontal and profile hair configuration qualified')
    return i


def verify_crops(folder,src,view,mode,indices,motion,d,w,opt):
    from .optical_series import check
    from .feedback import load_rgb
    from .transport import LUMA
    from .regions import blur
    from .hair_profile import trace
    from .shaft_flow import score
    from .waterline import border
    case='verify' if mode else 'fit'
    registered=next(t for t in f.tc.targets(view) if t['sign']==opt['sign'])
    measure=[]
    for name in (['reference','right45','right90'] if mode else ['reference','right45']):
        path=folder/case/name
        rows=read(path/'series.json')
        plan=read(path/'plan.json')
        recipe=opt['study'] if not mode else opt['holdout' if name=='reference' else 'angular']
        projection=read(path/'projection.json')
        if (not check(path,rows) or plan['camera']!=name or plan['model']!=digest(src/'portrait.blend')
            or plan['motion']!=motion or plan['samples']!=recipe['samples'] or plan['seed']!=recipe['seed']
            or plan['trials']!=[dict(mode=int(i),hide=False) for i in indices]
            or projection['source']!=digest(path/'plan.json') or projection['sha']!=digest(path/'positions.npz')):
            raise ValueError('Stale side hair control')
        layer.check_trials(plan['trials'],rows)
        with np.load(path/'positions.npz') as z:
            xy=z['xy']
        records=[]
        for j in range(len(rows)):
            rgb=load_rgb(path/f'{j:03d}.png')
            border(projection['rect'],rgb.shape[1::-1])
            if name=='reference':
                if plan['rect']!=list(registered['box']) or rgb.shape!=view['rgb'].shape:
                    raise ValueError('Missing frontal register')
                item=score(registered['photo'],rgb[registered['area']]@LUMA,
                           registered['w'],registered['test'],registered['px'])
            else:
                if max(rgb.shape[:2])!=recipe['size']:
                    raise ValueError('Unexpected temporal crop resolution')
                luma=rgb@LUMA
                item=trace(luma,xy,d,w)
                fine=trace(abs(luma-blur(luma,1.75)),xy,d,w)['light']
                item=previous.contrast(dict(item,contrast=fine,island=layer.island(item['mid_mm'],fine)))
            records.append(item)
        measure.append(records)
    return measure[0],measure[1:]


def recheck(src,folder,view,opt):
    from . import shaft_flow
    from .coverage import read_hair
    lab=folder/'bench'
    decision=read(lab/'decision.json')
    result=read(lab/'screening.json')
    if result['source']!=digest(lab/'motion.json') or decision['source']!=digest(lab/'screening.json'):
        raise ValueError('Stale temporal grade')
    i=choice(decision,result,len(opt['modes']))
    data,d,w=package(src,lab,opt,view)
    before,screen=verify_crops(lab,src,view,False,range(len(opt['modes'])),data,d,w,opt)
    if previous.choose(before,screen[0],opt)!=i:
        raise ValueError('Nomination differs at the measured resolution')
    controls,pairs=verify_crops(lab,src,view,True,[0,i],data,d,w,opt)
    if passed(controls,pairs,opt)!=decision['passes']:
        raise ValueError('Different reserved profile test result')
    for source,target in ((before,result['frontal']),(screen[0],result['temple']),
                         (controls,decision['frontal']),*zip(pairs,decision['angles'],strict=True)):
        for a,b in zip(source,target,strict=True):
            if a.keys()!=b.keys() or not all(np.allclose(a[k],b[k],rtol=1.e-6,atol=1.e-8) for k in a):
                raise ValueError('Temporal measurements cannot be reproduced')
    cfg=read(folder/'params.json')
    with np.load(CP/data['file']) as z, np.load(CP/cfg['hair_variant']/'scalp.npz') as actual:
        expected=shaft_flow.variant(*read_hair(src,'scalp'),z,i)
        if (not np.array_equal(actual['positions'],expected[0]) or
                not np.array_equal(actual['radii'],expected[1])):
            raise ValueError('Stored groom no longer matches the retained proof')
    return dict(confirmed=decision['passes'],mode=i,aspect=[v[1]['island']/v[0]['island'] for v in pairs])


def create(parent,folder,cfg,view,key,opt):
    from .shaft_flow import variant
    from .lash_fit import revise
    lab=folder/'bench'
    if not (lab/'decision.json').exists():
        study(parent,lab,view,opt)
    decision=read(lab/'decision.json')
    i=choice(decision,read(lab/'screening.json'),len(opt['modes']))
    source=read(lab/'motion.json')
    if source['digest']!=digest(lab/'motion.npz') or source['request']['input']!=digest(parent/'portrait.blend'):
        raise ValueError('The hair controls belong to a different face')
    def update(name,p,r):
        if name!='scalp':
            return p,r,None
        with np.load(CP/source['file']) as bundle:
            q,t=variant(p,r,bundle,i)
        if not np.array_equal(q[:,0],p[:,0]):
            raise ValueError('The temple roots moved')
        return q,t,source['records'][i]
    report=revise(parent,folder,cfg,update)
    cfg['native']={key:dict(source=source,mode=i,expected=cfg['hair_variant'])}
    return dict(source=parent.name,index=i,settings=opt['modes'][i],measurements=digest(lab/'decision.json'),
              frontal_and_profile=decision['passes'],geometry=report['diagnostics'],
              limit='The side profile is a lighting and silhouette check only. There is one source image.')


def metric(parent,folder,before,after,opt):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .complexion import consistency
    from .transport import LUMA
    from .shaft_flow import score
    decision=read(folder/'bench/decision.json')
    item=read(folder/'changes.json')['updates']
    if (item['measurements']!=digest(folder/'bench/decision.json') or
            item['index']!=decision['index'] or item['frontal_and_profile']!=decision['passes']):
        raise ValueError('Incorrect release decision')
    view=selected()[0]
    section=next(t for t in f.tc.targets(view) if t['sign']==opt['sign'])
    def measure(src):
        return score(section['photo'],load_rgb(src/'matched.png')[section['area']]@LUMA,
                section['w'],section['test'],section['px'])
    frames=[measure(p) for p in (parent,folder)]
    report=consistency(parent,folder,before,after,['hair','forehead','head'])
    limit=opt['guard']
    good=(decision['passes'] and f.preserved(*frames,opt)
           and after['loss']<=before['loss']*limit['max_loss']
           and report['regional'][1,0]<=report['regional'][0,0]*limit['hair']
           and report['dino'][1]<=report['dino'][0]*limit['dino']
           and report['aligned'][1]>=report['aligned'][0]-limit['face']
           and report['delta_e'][1,0]<=report['delta_e'][0,0]+limit['delta'])
    return bool(good),dict(passes=decision['passes'],frontal=frames,
         feature_ratio=float(report['dino'][1]/report['dino'][0]),shared=report['aligned'].tolist())


def proposal(parent,folder,cfg,view):
    """Redistribute widths and angle between existing strands without moving roots. Protect the frontal photograph and require a smoother 45 and 90 degree transition."""
    return create(parent,folder,cfg,view,'temple_taper',OPT)


def criterion(parent,folder,before,after):
    return metric(parent,folder,before,after,OPT)


def build(initial,key,number,suffix,judge,opt):
    from .native_selection import build as stage_builder
    from .analyze_photos import selected
    return stage_builder(initial,key,number,suffix,
        'temple_taper probe_temple_taper temporal_spacing temple_light hair_profile '
        'scalp_partition probe_scalp_partition temporal_crop falloff shaft_flow lash_fit strand_bundle '
        'optical_series hair_profile coverage appearance_metrics complexion anchor studio publish render '
        'studio_sweep raster gloss sideburn labial_light',
        ['temple-taper','temple-grade','scalp-partition','temporal-spacing','falloff','studio','anchor'],
        judge,lambda src,dst:recheck(src,dst,selected()[0],opt))


def stage():
    return build('nested_turn','temple_taper',222,'taper',criterion,OPT)


def main():
    from .native_pass import perform
    return perform('nested_turn','temple_taper','p222_taper',proposal,criterion,
                    'front left45 right45 left90 right90 face eye',f.Weak)


if __name__=='__main__':
    main()
