"""Adjust the front-frame angle about the bridge after measuring pure translation."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import standoff as frame
OPT=read(ROOT/'configs/pantoscopic.json')
WORK=CP/'feedback'


def tilt(points,eye,step,depth,weight,opt=OPT):
    a,b,c=map(float,step)
    if (not np.isfinite(step).all() or abs(b)>opt['max_tilt'] or abs(c)>opt['max_yaw']
          or abs(a)>opt['max_shift_mm'] or depth<150. or not np.isfinite(points).all()
          or np.min(weight)<0. or np.max(weight)>1.):
        raise ValueError('Unsupported frame inclination')
    slope=np.tan(np.radians([c,b]))
    delta=a+points[...,0]*slope[0]+(points[...,1]-opt['pivot_y_mm'])*slope[1]
    # Intersect the original pinhole ray with the tilted plane at each original depth.
    # The denominator accounts for the change in x and y along the ray.
    ray=eye-points
    t=delta/(ray[...,2]-slope[0]*ray[...,0]-slope[1]*ray[...,1])
    if not np.isfinite(t).all() or np.max(abs(t))>frame.OPT['max_spread']:
        raise ValueError('Unstable frame deformation')
    return points+ray*(t*weight)[...,None]


def select(rows,opt=OPT):
    ref=rows[0]['fit']
    def criterion(i):
        r=rows[i]['fit']
        return (.40*r['error']/ref['error']+.26*r['shadow']/ref['shadow']+
                .215*r['streak']/ref['streak']+.125*r['edge']/ref['edge']+
                opt['penalty']*np.linalg.norm(rows[i]['step']))
    valid=[j for j,x in enumerate(rows[1:],1) if frame.passed(ref,x['fit'])]
    return min([0]+valid,key=criterion)


def capture(src,lab,view,opt=OPT):
    return frame.expose(src,lab/'pitch',view,opt['steps'],opt['samples'],opt['seed'])


def study(src,lab,view,opt=OPT):
    ctx=frame.context(src,lab,view)
    test=frame.stage(src,lab/'pitch',ctx,view,opt['steps'],opt['samples'],opt['seed'])
    rows=test['rows']
    index=select(rows,opt)
    choice=rows[index]['step']
    rec=dict(initial=test,source=src.name,verified=False,chosen=index,settings=opt,step=choice)
    if index and frame.passed(rows[0]['held'],rows[index]['held']):
        controls=[rows[0]['step'],choice]
        proof=frame.stage(src,lab/'challenge',ctx,view,controls,opt['check_samples'],opt['seed']+1)
        a,b=proof['rows']
        ok=all(frame.passed(a[k],b[k]) for k in ('fit','held'))
        rec.update(replay=proof,verified=ok)
    write(lab/'pitch.json',rec)
    return rec


def geometry(source,eye,step,depth):
    if not isinstance(step,(tuple,list)):
        return frame.guides(source,eye,step,depth)
    state={}
    for k,p in source.items():
        if k=='radii':
            continue
        w=1.
        if k=='supports':
            w=frame.bend(p.shape[1],frame.OPT['pad_bend'])
        if k=='temples':
            count=frame.OPT['transition']
            w=np.r_[frame.bend(count,frame.OPT['temple_bend']),np.zeros(p.shape[1]-count)]
        state[k]=tilt(p,eye,step,depth,w)
    # Use the projected aperture scale for the nominal wire gauge. The
    # serialized Blender surfaces remain authoritative for the back bevel.
    state['radii']=source['radii']*(eye[2]-state['rims'][...,2])/(eye[2]-source['rims'][...,2])
    return state


def joints(contacts):
    return set(contacts)=={'L','R'} and all(a==0 and d==0 and b>0 and c>0 for a,b,c,d in contacts.values())


def finalist(uniform,inclined):
    for r in (uniform,inclined):
        if r.get('verified'):
            return r
    raise frame.Indeterminate('Neither translation nor tilt passed both shoulder and streak controls')


def source(parent):
    # Facial hair changes outside the measured area do not change the
    # optical geometry. Re-evaluate the actual parent again after installation.
    src=WORK/read(WORK/'profile_transport.json')['best']
    if parent!=src:
        a,b=[read(d/'params.json') for d in (src,parent)]
        if not frame.applies(a,b) or any(digest(src/name)!=digest(parent/name) for name in
            ['optics.npz','delta.npy','albedo.png','specular.png','roughness.png','subsurface.png']):
            return parent
    return src


def proposal(parent,folder,cfg,view):
    """Estimate support depth and inclination from opposing rim shadows without changing original pinhole rays. Preserve both nose rests, hinge welds and contact behind each ear."""
    src=source(parent)
    lab=folder/'fit'/src.name
    first=frame.study(src,lab,view)
    follow={} if first['verified'] else study(src,lab,view)
    best=finalist(first,follow)
    step=best['step']
    actual=frame.plan(parent,view)['geometry']
    with np.load(parent/'optics.npz') as raw:
        moved=geometry(dict(raw),np.array(actual['eye']),step,actual['depth'])
    temp=folder/'edit.partial.npz'
    np.savez(temp,**moved)
    temp.replace(folder/'optics.npz')
    cfg['native']=dict(standoff=dict(step=step,geometry=actual,guides=digest(folder/'optics.npz')))
    return dict(calibration=src.name,source=digest(src/'portrait.blend'),step=step,
         translation=digest(lab/'choice.json'),tilt=digest(lab/'pitch.json') if follow else None,
         uncertainty='Frame distance is inferred. The photo does not measure vertex distance or lens power.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .wire_profile import physical
    from .mount import inspect
    from .complexion import consistency
    from .feedback import load_rgb
    from .transport import LUMA
    view=selected()[0]
    src=source(parent)
    ctx=frame.context(src,folder/'fit'/src.name,view)
    a,b=[frame.score(ctx,load_rgb(p/'matched.png')[ctx['crop']]@LUMA) for p in (parent,folder)]
    evidence=inspect(folder,folder/'mount')
    status=read(folder/'prepared.json')['statistics']
    gaps={k:v['min_gap_mm'] for k,v in evidence['surfaces'].items() if k.startswith(('Eyewire','Lens'))}
    safe=(len(evidence['surfaces'])==23 and physical(evidence) and joints(status['contacts'])
           and min(gaps.values())>OPT['minimum_mm'] and status['max_px']<frame.OPT['angle_tolerance'])
    detail=consistency(parent,folder,before,after,['glasses','eyes','skin','nose','head'])
    g=frame.OPT['gate']
    ok=(safe and all(frame.passed(a[k],b[k]) for k in ['fit','held']) and
            detail['dino'][1]<detail['dino'][0]*g['dino'] and detail['aligned'][1]>detail['aligned'][0]-g['aligned']
            and detail['regional'][1,0]<detail['regional'][0,0]*g['regional'] and
            all(detail['delta_e'][1,i]<detail['delta_e'][0,i]+g[k] for i,k in enumerate(['glass','eyes','skin'])))
    return bool(ok),dict(original=a,candidate=b,parts=status,safe=safe,clearance_mm=gaps,**detail)


def prepare(parent,folder,view,create=proposal):
    from . import revision
    from .polish import candidate
    from .runtime import blender
    f=folder/'changes.json'
    if not f.is_file():
        _,cfg=candidate(parent,folder.name)
        if not cfg.get('native'):
            raise frame.Indeterminate('No measured optical history')
        cfg.setdefault('inherited',[]).append(cfg.pop('native'))
        detail=create(parent,folder,cfg,view)
        write(folder/'params.json',cfg)
        write(f,dict(parent=parent.name,previous_loss=read(parent/'metrics.json')['loss'],
                     rationale=create.__doc__,updates=detail))
    req=revision.request(parent,folder)
    if not revision.reusable(folder,req):
        if (folder/'scene.json').exists():
            raise ValueError('Vertex distance changed after measurement')
        blender(folder.name+'-prepare','probe_standoff','prepare',folder,file=parent/'portrait.blend',log=folder/'prepare.log')
    if not revision.reusable(folder,req) or read(folder/'prepared.json')['operations']!=['standoff']:
        raise ValueError('Incomplete native optical fit')


def main():
    from .revision import search
    from .analyze_photos import selected
    src=WORK/read(WORK/'brow_balance.json')['best']
    dst=WORK/'p182_standoff'
    selector=WORK/'standoff.json'
    if selector.exists() and read(selector)['initial']==src.name:
        return
    skip=''
    try:
        view=selected()[0]
        if (not view['ann'].get('nose_cast_edges') or not (src/'optics.npz').is_file()
                 or not read(src/'params.json').get('optical_scene')):
            raise frame.Indeterminate('No annotated rim support')
        prepare(src,dst,view)
    except frame.Indeterminate as error:
        skip=str(error)
        if dst.exists():
            path=WORK/'rejected'/dst.name
            path.mkdir(exist_ok=True,parents=True)
            i=0
            while (path/str(i)).exists():
                i+=1
            dst.rename(path/str(i))
    search('brow_balance','standoff',dst.name,proposal,criterion,
           'front face eye bare_face left45 right45 left90 right90',reason=skip)


if __name__=='__main__':
    main()
