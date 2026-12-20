"""Limit the projection of sparse under-lip stubble while preserving real, seated curves."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from .regions import smooth
from .tuft_handoff import matches
from . import sub_labial as s,facial_fibres as f

OPT=read(ROOT/'configs/lower-tuft.json')


def envelope(xy,band,opt=OPT):
    x,y=xy[...,0],xy[...,1]
    a,b,c,d=opt['region'][band]
    i,j=opt['region']['lateral']
    return smooth((y-a)/(b-a))*smooth((d-y)/(d-c))*smooth((j-np.abs(x))/(j-i))


def cut(p,r,xy,mode,opt=OPT):
    """Advance each endpoint along its measured 3D arclength. Never move a follicle."""
    from .beard_cut import modify
    mode=np.asarray(mode,dtype=float)
    if (mode.shape!=(4,) or not np.all((mode>=0.)&(mode<=[.54,.68,.32,.94]))
            or mode[1]+mode[2]>.76 or p.shape!=(*r.shape,3) or xy.shape!=(*r.shape,2)
            or not np.isfinite(xy).all() or not np.isfinite(p).all() or not (r>0.).all()):
        raise ValueError('Invalid measured beard section or profile')
    if not mode.any():
        return p.copy(),r.copy(),np.zeros(len(p),bool)
    length,thin,attenuate,fair=mode
    near,far=opt['region']['side_mm']
    w=envelope(xy,'core',opt)*smooth((p[:,0,2]-near)/(far-near))[:,None]
    a,b=opt['region']['thick_mm']
    thick=smooth((2*r[:,0]-a)/(b-a))
    shrink=thin+attenuate*thick
    width=(r*(1.-shrink[:,None]*w)).astype(r.dtype)
    # Arclength changes are also compact at the two transition boundaries.
    arc=np.average(w,1,weights=np.linspace(.23,1.,r.shape[1]))
    if length or fair:
        c=np.zeros(len(p),dtype='f')
        q,_,_=modify(p,r,c,arc,c,[1.-length,1.,fair,0.,0.])
    else:
        q=p.copy()
    return q,width,w.max(axis=1)>0.


def split(xy,opt=OPT):
    return ((xy[...,0]+opt['phase_px'])//opt['hold_columns_px'])%opt['fit_period']==1


def passed(a,b,opt=OPT):
    gate=opt['gate']
    for k in ('fit','held'):
        if b[k]['loss']>=a[k]['loss']*gate[k]:
            return False
        if not all(b[k][item]<=a[k][item]*gate[item]+1.e-7
                 for item in ('frequency','mae','color','edge','direction')):
            return False
    return True


def elect(sensor,large,opt=OPT):
    """Compare only training columns at the two resolutions, then test reserved columns."""
    if len(sensor)<2 or len(large)!=len(sensor):
        raise ValueError('Missing comparable stubble trials')
    def cost(entries):
        a=np.array([e['fit']['loss'] for e in entries],float)
        if not np.isfinite(a).all() or (a<0.).any() or a[0]<=0.:
            raise ValueError('Invalid fitted optical score')
        return a/a[0]
    a,b=cost(sensor),cost(large)
    score=.5*(a+b)
    return int(np.argmin(np.where((a<=1)&(b<=1),score,np.inf)))


def measure(goal,x,xy,px,opt=OPT):
    """Target optical contrast at photo resolution, with normalized, partition-isolated filters."""
    from .transport import LUMA
    import cv2 as cv
    if (goal.shape!=x.shape or goal.ndim!=3 or goal.shape[2]!=3
           or xy.shape!=(*x.shape[:2],2) or not (0<px<20)
           or not np.isfinite(goal).all() or not np.isfinite(x).all()):
        raise ValueError('Unregistered stubble crop')
    a,b=[np.asarray(img@LUMA,dtype='f')*255. for img in (goal,x)]
    lab=lambda img:cv.cvtColor(np.clip(img,0.,1.).astype('f'),cv.COLOR_RGB2LAB)
    diff=np.linalg.norm(lab(x)-lab(goal),axis=-1)
    held=split(xy,opt)
    blur=lambda v:cv.GaussianBlur(v,(0,0),opt['band_px']*px)
    result={}
    zones=envelope(xy,'core',opt)
    rim=envelope(xy,'lip',opt)
    for label,sample in [('fit',~held),('held',held)]:
        weights=(zones*sample).astype('f')
        edge=(rim*sample).astype('f')
        if min(edge.sum(),weights.sum())<15:
            raise ValueError('Inadequate coverage for a reserved optical measurement')
        def avg(z,w=weights):
            return float(np.average(z,weights=w))
        valid=sample.astype('f')
        mask=np.maximum(1.e-7,blur(valid))
        def signal(data):
            hp=data-blur(data*valid)/mask
            # Directional measurements use only neighboring pixels in the same partition.
            v=valid[1:,1:]*valid[1:,:-1]*valid[:-1,1:]
            g=hp[1:,1:]
            u=(g-hp[1:,:-1])*v
            t=(g-hp[:-1,1:])*v
            energy=np.hypot(u,t)
            phase=np.array([avg(energy,weights[1:,1:]),
              avg((u*u-t*t)/(energy+.3),weights[1:,1:]),
              avg((2.*u*t)/(energy+.3),weights[1:,1:])])
            shape=[]
            for lo,hi in zip(opt['partition'],opt['partition'][1:]):
                region=weights*((xy[...,1]>=lo)&(xy[...,1]<hi))
                shape.append([avg(abs(hp),region),avg(np.maximum(0.,-hp-7.),region)])
            return hp,phase,np.array(shape)
        ha,pa,ea=signal(a)
        hb,pb,eb=signal(b)
        energy=float(np.mean(np.abs(ea-eb)@[1.,1.26]))
        direction=float(np.linalg.norm(pb-pa))
        mae=avg(np.abs(a-b))
        edge_loss=avg(abs(a-b),edge)+.36*avg(abs(ha-hb),edge)
        color=avg(diff)
        loss=mae+.86*energy+.31*direction+.42*color+.12*edge_loss
        result[label]=dict(loss=loss,frequency=energy,mae=mae,color=color,edge=edge_loss,direction=direction,
              photo=ea.tolist(),measured=eb.tolist(),mass=float(weights.sum()))
    return result


def controls(src,lab,view,opt=OPT):
    from .goatee import guard
    ctx=f.geometry(src,view,'beard')
    p,r,c=ctx['p'],ctx['r'],ctx['c']
    mid,px=s.origin(view)
    xy=(ctx['cam'].project(p)-.5-mid)/px
    trials=[]
    for i,mode in enumerate(opt['profiles']):
        q,width,active=cut(p,r,xy,mode,opt)
        info=dict(moved=0,reverted=0)
        if i and mode[0]:
            q[active],info=guard(p[active],q[active],ctx['surface'])
        if i and (active.sum()<8 or np.percentile(np.linalg.norm(q[active]-p[active],axis=2),100)>1.051):
            raise ValueError('No well-supported physical edit')
        proof=dict(controls=mode,active=int(active.sum()),contact=info)
        groom=f.store(lab/'curves',i,'beard',q,width,c,ctx['roots'],proof)
        trials.append(dict(params=[i,mode],groom=groom,folder=src.relative_to(CP).as_posix(),
                          channels=dict(albedo=dict(sha=digest(src/'albedo.png')))))
    return trials


def measures(view,folder,plan,opt=OPT):
    from .feedback import load_rgb
    (lo,y,hi,t),xy,_,_=s.footprint(view)
    px=s.origin(view)[1]
    target=view['rgb'][y:t,lo:hi].astype('f')/255.
    return [measure(target,load_rgb(folder/f'{i:03d}.png',plan['original'])[y:t,lo:hi],xy,px,opt)
            for i in range(len(plan['trials']))]


def study(src,lab,view,opt=OPT):
    from .production_batches import on
    trials=controls(src,lab,view,opt)
    combined={}
    def test(key,options):
        with on('CPU'):
            dest=s.capture(src,lab/key,view,options,key,dict(s.OPT,**opt))
        plan=read(dest/'plan.json')
        rows=measures(view,dest,plan,opt)
        report=dict(plan=digest(dest/'plan.json'),series=digest(dest/'series.json'),
                    measures=rows,folder=dest.relative_to(lab).as_posix())
        write(lab/(key+'.json'),report)
        combined[key]=digest(lab/(key+'.json'))
        print(key,np.round([[row[q]['loss'] for q in ('fit','held')] for row in rows],5),flush=True)
        return rows
    a,b=test('screen',trials),test('print_screen',trials)
    i=elect(a,b,opt)
    qualified=False
    if i:
        print('Testing profile',i,flush=True)
        c,d=[test(stage,[trials[0],trials[i]]) for stage in ('verification','large')]
        qualified=all(passed(rows[0],rows[j],opt) for rows,j in ((a,i),(b,i),(c,1),(d,1)))
    record=dict(source=digest(src/'portrait.blend'),choice=i,control=trials[i],qualified=qualified,
                measurements=combined,settings=opt)
    write(lab/'decision.json',record)
    return record


def verdict(results,opt=OPT):
    if not {'screen','print_screen'}<=results.keys():
        raise ValueError('Missing photo or full-resolution screen')
    a,b=(results[k] for k in ('screen','print_screen'))
    i=elect(a,b,opt)
    if i==0:
        return 0,False
    if any(len(results.get(k,[]))!=2 for k in ('verification','large')):
        raise ValueError('One paired validation exposure per resolution is required')
    return i,all(passed(pair[0],pair[j],opt) for pair,j in
        ((a,i),(b,i),(results['verification'],1),(results['large'],1)))


def remeasure(src,lab,view,opt=OPT):
    from .optical_series import check
    from .root_band import verify
    from .pigment_delta import resized
    from .waterline import border
    record=read(lab/'decision.json')
    if record['source']!=digest(src/'portrait.blend') or record['settings']!=opt:
        raise ValueError('Optical test and source differ')
    if not all((lab/'curves'/f'{i:03d}.npz').is_file() for i in range(len(opt['profiles']))):
        raise ValueError('Missing measured stubble')
    trials=controls(src,lab,view,opt)
    i=record['choice']
    if not 0<i<len(trials) or trials[i]!=record['control']:
        raise ValueError('Missing stubble treatment or stale guide')
    plate=list(view['rgb'].shape[1::-1])
    rect=s.footprint(view)[0]
    results={}
    plans=[]
    for key in ('screen','print_screen','verification','large'):
        doc=lab/(key+'.json')
        entry=read(doc)
        place=lab/entry['folder']
        plan=read(place/'plan.json')
        table=read(place/'series.json')
        search=key.endswith('screen')
        rows=trials if search else [trials[0],trials[i]]
        edge=opt[key].get('edge',plate[1])
        resolution=[round(edge*plate[0]/plate[1]),edge]
        box=resized(rect,plate,resolution)
        if (place not in (lab/key,lab/key/'cpu') or record['measurements'][key]!=digest(doc)
             or not check(place,table) or entry['plan']!=digest(place/'plan.json')
             or entry['series']!=digest(place/'series.json') or plan['model']!=record['source']
             or plan['method']!=digest(ROOT/'scripts/probe_sub_labial.py')
             or plan['trials']!=rows or plan['rect']!=rect or plan['resolution']!=resolution
             or plan['box']!=box or plan['border']!=border(box,resolution) or plan['original']!=plate
             or any(plan[k]!=opt[key][k] for k in ('samples','seed'))):
            raise ValueError('Inconsistent Cycles exposure pair')
        for trial,item in zip(rows,table,strict=True):
            evidence=item['geometry']
            if (evidence['settings']!=trial['params'] or evidence['hair']['sha']!=trial['groom']['sha']
                  or evidence['pigment']!=trial['channels']['albedo']['sha']):
                raise ValueError('Different beard or skin applied')
        measured=measures(view,place,plan,opt)
        if measured!=entry['measures']:
            raise ValueError('The stored score cannot be reproduced from the rendered pixels')
        results[key]=measured
        plans.append(plan)
    verify(*plans)
    if verdict(results,opt)!=(i,record['qualified']):
        raise ValueError('The two scales disagree with the stored decision')
    return record,results


def matched(parent,folder,view,opt=OPT):
    from .feedback import load_rgb
    (lo,y,r,b),xy,_,_=s.footprint(view)
    goal=view['rgb'][y:b,lo:r].astype('f')/255.
    return [measure(goal,load_rgb(path/'matched.png')[y:b,lo:r],xy,s.origin(view)[1],opt)
              for path in (parent,folder)]


def handoff(parent,folder,cfg,key,record,extra=None):
    from .beard_cut import persist
    trial=record['control']
    persist(folder,cfg,trial['groom'])
    item=dict(decision=digest(folder/'bench/decision.json'),groom=trial['groom'],
              channels=trial['channels'],**(extra or {}))
    if not matches(record,item,digest(parent/'portrait.blend'),item['decision']):
        raise ValueError('Cannot identify the original exposure')
    cfg['native']={key:item}
    return dict(edit=item,screened=record['qualified'],chosen=record['choice'])


class NoEvidence(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Check a localized change in beard density and length with the albedo held fixed. Use separate columns and camera seeds at two resolutions."""
    lab=folder/'bench'
    doc=lab/'decision.json'
    if not doc.exists():
        study(parent,lab,view)
    if not read(doc)['choice']:
        raise NoEvidence('Baseline bristles retained at both scales')
    record,_=remeasure(parent,lab,view)
    return handoff(parent,folder,cfg,'lower_tuft',record)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .root_pigment import global_guard
    frames=matched(parent,folder,selected()[0])
    local=passed(*frames)
    doc=read(folder/'bench/decision.json')
    portrait=global_guard(before,after)
    return bool(local and portrait and doc['qualified']),dict(frames=frames,full=local,portrait=portrait,
              paired=doc['qualified'])


def check_transfer(parent,folder,record,key):
    from .coverage import read_hair
    spec=read(folder/'params.json')['native'][key]
    if (not matches(record,spec,digest(parent/'portrait.blend'),digest(folder/'bench/decision.json'))
        or read(folder/'changes.json')['updates']['edit']!=spec
        or digest(folder/'albedo.png')!=spec['channels']['albedo']['sha']
        or read(folder/'prepared.json')['albedo']!=digest(folder/'albedo.png')):
        raise ValueError('Inconsistent edited portrait')
    style=read(folder/'params.json')['optical_scene']['filament']['beard']
    if digest(CP/style['file'])!=style['sha'] or digest(CP/spec['groom']['file'])!=spec['groom']['sha']:
        raise ValueError('Changed beard pigment or geometry')
    with np.load(CP/spec['groom']['file']) as z:
        if any(not np.array_equal(z[k],v) for k,v in zip(('p','r','c'),
               (*read_hair(folder,'beard'),np.load(CP/style['file'])),strict=True)):
            raise ValueError('Unexpected saved beard geometry')


def audit(parent,folder):
    from .analyze_photos import selected
    record,rows=remeasure(parent,folder/'bench',selected()[0])
    check_transfer(parent,folder,record,'lower_tuft')
    return dict(index=record['choice'],paired=record['qualified'],
                held=[r['held']['loss'] for r in rows['large']])


def stage():
    from .native_selection import build
    return build('temple_blend','lower_tuft',225,'patch',
      'sub_labial probe_sub_labial tuft_handoff facial_fibres probe_facial_fibres beard_cut goatee '
      'coverage optical_series probe_relay root_band root_pigment anchor raster production_batches labial_light',
      ['lower-tuft','sub-labial','beard-cut','goatee','anchor','root-pigment'],criterion,audit)


def main():
    from .native_pass import perform
    return perform('temple_blend','lower_tuft','p225_patch',proposal,criterion,
                   'front face left45 right45 eye',NoEvidence)


if __name__=='__main__':
    main()
