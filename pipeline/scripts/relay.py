"""Transport inferred rectangular light sources with the change in observed reflections."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import standoff as frame
OPT=read(ROOT/'configs/relay.json')
WORK=CP/'feedback'


def trace(src,lab,view,opt=OPT):
    from .runtime import blender
    from .production_batches import on
    plan=dict(model=digest(src/'portrait.blend'),geometry=frame.plan(src,view)['geometry'],steps=opt['steps'])
    path=lab/'rays'
    doc=path/'plan.json'
    if not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Different incidence configuration')
    f=path/'paths.json'
    if not f.exists():
        with on('CPU'):
            blender('Trace the two lens surfaces and cornea','probe_relay','measure',path,
                   file=src/'portrait.blend',log=path/'capture.log')
    info=read(f)
    if (info['input']!=digest(doc) or info['lights']!=digest(path/'lamps.json') or
           len(info['paths'])!=len(opt['steps'])):
        raise ValueError('Mismatched reflected system')
    return info


def paired(a,b):
    """Keep correspondences defined by which surface each original pinhole ray saw."""
    def keys(data):
        if (data.ndim!=2 or data.shape[1]!=11 or not np.isfinite(data).all() or
            (data[:,:4]<0).any() or np.any(data[:,:4]!=data[:,:4].astype(np.int64))):
            raise ValueError('Malformed ray capture')
        eye,k,u,v=data[:,:4].astype(np.int64).T
        if np.any(eye>1) or np.any(k>2) or max(u.max(initial=0),v.max(initial=0))>=2**22:
            raise ValueError('Ray identity outside the capture')
        ident=(((eye*3+k)<<22)+u<<22)+v
        if len(np.unique(ident))!=len(data):
            raise ValueError('Duplicate interface or pixel')
        return ident
    _,i,j=np.intersect1d(keys(a),keys(b),assume_unique=True,return_indices=True)
    return a[i].astype('d'),b[j].astype('d')


def fraction(matrix,amount):
    from scipy.spatial.transform import Rotation
    a=np.asarray(matrix)
    if (a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[-1],[0.,0.,0.,1.]) or
       not 0.<=amount<=1.25 or not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1.e-7)
       or np.linalg.det(a[:3,:3])<.99999):
        raise ValueError('Invalid emitter transform')
    out=np.eye(4)
    out[:3,:3]=Rotation.from_rotvec(Rotation.from_matrix(a[:3,:3]).as_rotvec()*amount).as_matrix()
    out[:3,3]=a[:3,3]*amount
    return out


def rigid(x,y,weights):
    u,_,vh=np.linalg.svd((y*weights[:,None]).T@x)
    return u@np.diag([1.,1.,np.sign(np.linalg.det(u@vh))])@vh


def transport(a,b,card,opt=OPT):
    """Fit a single rigid motion for each emitting object. Never deform or paint the reflected image."""
    from scipy.spatial.transform import Rotation
    empty=dict(count=0,matrix=np.eye(4),angle=0.,before=0.,after=0.)
    i=(a[:,0]==card['eye'])&(a[:,1]==card['kind'])
    if i.sum()<opt['support_n']:
        return empty
    old,new=a[i,4:7],b[i,4:7]
    x,y=a[i,7:10],b[i,7:10]
    position=np.asarray(card['location'])
    c=position-old
    along=(c*x).sum(1)
    distance=np.linalg.norm(c-x*along[:,None],axis=1)
    spread=max(opt['floor_m'],.61*card['radius'])
    weight=np.exp(-.5*(distance/spread)**2)
    mask=(along>0.)&(weight>=opt['floor_weight'])
    if mask.sum()<opt['support_n']:
        return empty
    x,y,old,new,weight=[item[mask] for item in (x,y,old,new,weight)]
    w=weight.copy()
    for _ in range(7):
        rot=rigid(x,y,w)
        distance=np.linalg.norm(x@rot.T-y,axis=1)
        radius=max(.00006,1.55*np.median(distance))
        w=weight/(1.+(distance/radius)**2)**2
    angle=float(np.rad2deg(Rotation.from_matrix(rot).magnitude()))
    delta=np.average(new-old@rot.T,weights=w,axis=0)
    shift=np.linalg.norm(rot@position+delta-position)
    out=np.eye(4)
    out[:3,:3]=rot
    out[:3,3]=delta
    if (angle>opt['tilt_max'] or np.linalg.norm(delta)>opt['shift_max_m'] or
         shift>opt['panel_shift_max_m'] or not np.isfinite(out).all()):
        return dict(empty,excluded='Rig limit',requested_deg=angle,shift=shift)
    return dict(count=len(x),matrix=out,angle=angle,shift=shift,
                before=float(np.average(np.linalg.norm(x-y,axis=1),weights=w)),
                after=float(np.average(distance,weights=w)))


def estimate(src,lab,view,opt=OPT):
    trace_data=trace(src,lab,view,opt)
    rays=lab/'rays'
    lights=read(rays/'lamps.json')
    def measurements(i):
        path=rays/f'{i:02d}'
        doc=path/'trace.json'
        raw=path/'specular.npy'
        if digest(doc)!=trace_data['paths'][i]['trace'] or digest(raw)!=read(doc)['hash']:
            raise ValueError('The reflected ray set has changed')
        return np.load(raw)
    old=measurements(0)
    motions=[]
    for i,step in enumerate(opt['steps']):
        a,b=paired(old,measurements(i))
        transfers={name:transport(a,b,card,opt) for name,card in lights.items()}
        print('Rigid panels',i,len(a),sum(r['count']>0 for r in transfers.values()),
              np.round(np.mean([[m[k] for k in ['angle','before','after']] for m in transfers.values()],axis=0),6),
              flush=True)
        motions.append(dict(index=i,step=step,motion=transfers,paired=len(a)))
    write(lab/'alignment.json',dict(origin=src.name,model=digest(src/'portrait.blend'),steps=motions,
                                    lamps=digest(rays/'lamps.json'),settings=opt))
    return motions


def treatment(steps,num,scale,cornea):
    row=steps[num]
    panels={}
    for key,t in row['motion'].items():
        factor=cornea if t.get('cornea') else scale
        m=np.eye(4) if not factor else fraction(t['matrix'],factor)
        panels[key]=m.tolist()
    return dict(step=row['step'],params=[num,scale,cornea],panels=panels)


def basis(src,lab,view,opt=OPT):
    f=lab/'alignment.json'
    if not f.is_file():
        estimate(src,lab,view,opt)
    record=read(f)
    doc=lab/'rays/lamps.json'
    if (record['settings']!=opt or record['lamps']!=digest(doc) or record['model']!=digest(src/'portrait.blend')):
        raise ValueError('Stale reflector projection')
    lights=read(doc)
    for r in record['steps']:
        for k,card in lights.items():
            r['motion'][k]['cornea']=card['kind']==2
    return record['steps']


def expose(src,lab,view,choices,seed,samples,cpu=False,controller='probe_relay',metadata=None):
    from .waterline import border
    from .runtime import blender
    from .production_batches import on
    from .optical_series import check
    from .ocular_strips import region
    spec=frame.plan(src,view)
    bx=region(view)['box']
    a,b,c,d=spec['box']
    box=[min(a,bx[0]-31),min(b,bx[1]-13),max(c,bx[2]+31),max(d,bx[3]+14)]
    spec.update(box=box,border=border(box,spec['resolution']),trials=choices,seed=seed,samples=samples)
    if metadata:
        spec.update(metadata)
    doc=lab/'plan.json'
    if not doc.exists():
        write(doc,spec)
    if spec!=read(doc):
        raise ValueError('Projection details changed')
    if not (lab/'series.json').is_file():
        blender('Fit reflected lamps',controller,'study',lab,file=src/'portrait.blend',log=lab/'cycles.log')
    if check(lab,read(lab/'series.json')):
        return lab
    if cpu:
        raise ValueError('Cannot compare reflections on different backends')
    from .exposure_cache import retain_cpu
    retain_cpu(lab)
    with on('CPU'):
        return expose(src,lab/'cpu',view,choices,seed,samples,True,controller,metadata)


def controls(steps):
    return ([treatment(steps,0,0.,0.),treatment(steps,4,0.,0.)]+
            [treatment(steps,i,1.,0.) for i in range(1,len(steps))])


def capture(src,lab,view,opt=OPT):
    steps=basis(src,lab,view,opt)
    return expose(src,lab/'coarse',view,controls(steps),opt['seed'],opt['samples'])


LIGHT=read(ROOT/'configs/relay-light.json')


def mapping(base,matrices,amount):
    from scipy.spatial.transform import Rotation
    if not 0.<=amount<=1.2 or not len(matrices):
        raise ValueError('No supported orientation for the capture room')
    old=Rotation.from_euler('xyz',base)
    vec=Rotation.from_matrix(np.asarray(matrices)).as_rotvec()
    offset=Rotation.from_rotvec(np.median(vec,axis=0)*amount)
    return (old*offset.inv()).as_euler('xyz').tolist()


def rearrange(steps,num,values,angles):
    scale,cap,world=values
    item=treatment(steps,num,scale,cap)
    motions=[np.asarray(t['matrix'])[:3,:3] for t in steps[num]['motion'].values()
               if not t['cornea'] and t['count']]
    item['params'].append(world)
    item['room']=mapping(angles,motions,world)
    item['old_room']=angles
    return item


def additional(src,steps,light=LIGHT):
    angles=read(src/'params.json')['optical_scene']['hdri']['rotation']
    labels=[[0.,0.,0.],[1.,0.,0.]]
    result=[rearrange(steps,0,labels[0],angles)]
    for i in light['steps']:
        result.extend(rearrange(steps,i,k,angles) for k in labels[1:]+light['weights'])
    return result


def refine(src,lab,view,opt=OPT,light=LIGHT):
    steps=basis(src,lab,view,opt)
    trials=additional(src,steps,light)
    return expose(src,lab/'refine',view,trials,light['seed'],light['samples'])


def relative(a,b,light=LIGHT):
    cost=light['cost']
    return (sum(cost[k]*b[k]/max(a[k],1.e-7) for k in light['thresholds'])
            +cost['nose']*b['band']['error']/max(a['band']['error'],1.e-7))


def approved(a,b,light=LIGHT):
    return (frame.passed(a['band'],b['band'])
          and all(b[k]<a[k]*limit for k,limit in light['thresholds'].items())
          and relative(a,b,light)<1.-light['min_gain'])


def select(rows,light=LIGHT):
    initial=rows[0]['fit']
    valid=[i for i,row in enumerate(rows[1:],1) if approved(initial,row['fit'],light)]
    return min([0]+valid,key=lambda i: relative(initial,rows[i]['fit'],light))


def stable(a,b,light=LIGHT):
    return all(approved(a[k],b[k],light) for k in ['fit','held'])


def context(src,lab,view):
    from .ocular_strips import region
    from .evaluate import sample_regions,lab as tolab
    spec=region(view)
    a,b,c,d=spec['box']
    eye=np.s_[b:d,a:c]
    fields=sample_regions(view)['eyes'][eye]
    if fields.sum()<85:
        raise frame.Indeterminate('Insufficient bilateral eye evidence')
    return dict(shadow=frame.context(src,lab,view),spec=spec,crop=eye,mask=fields,target=tolab(spec['rgb']*255.))


def score(ctx,image):
    from .transport import LUMA
    from .ocular_strips import judge
    from .aperture_colour import evaluate
    from .evaluate import lab as tolab
    sh=ctx['shadow']
    rim=frame.score(sh,image[sh['crop']]@LUMA)
    spec=ctx['spec']
    rgb=image[ctx['crop']]
    contrast=judge(spec)(rgb)
    d=np.linalg.norm(tolab(rgb*255.)-ctx['target'],axis=-1)
    result={}
    for split,mask in zip(('fit','held'),spec['split'],strict=True):
        fields=spec['fields']
        dt=[evaluate(spec['rgb'],rgb,m*mask) for m in fields]
        a,b=contrast[split]
        result[split]=dict(left=a['loss'],right=b['loss'],eyes=float(np.mean(d[mask&ctx['mask']])),
                  colour=float(np.mean([v['error'] for v in dt])),
                  details=float(np.mean([a['peaks'],b['peaks']])),band=rim[split])
    return result


def readout(ctx,pack,partial=False):
    from .feedback import load_rgb
    from .optical_series import check
    plans=read(pack/'plan.json')['trials']
    if not partial and not check(pack,read(pack/'series.json')):
        raise ValueError('A paired series is required to measure both eyes')
    table=[]
    for i,trial in enumerate(plans):
        file=pack/f'{i:03d}.png'
        if not file.exists() and partial:
            break
        result=score(ctx,load_rgb(file))
        r=dict(params=trial['params'],image=digest(file),**result)
        ref=table[0] if i else r
        info=[r['fit'][k] for k in LIGHT['thresholds']]
        print('Paired frame',i,trial['params'],np.round(info,5),round(r['fit']['band']['error'],3),
              np.round([relative(ref[k],r[k]) for k in ('fit','held')],5),stable(ref,r),flush=True)
        table.append(r)
    return table


def interim(src,lab,view):
    ctx=context(src,lab,view)
    return readout(ctx,lab/'coarse'),readout(ctx,lab/'refine',partial=True)


def confirm_round(src,lab,view,ctx,pack,name,opt=OPT):
    results=readout(ctx,pack)
    i=select(results)
    specs=read(pack/'plan.json')['trials']
    candidate=specs[i]
    outcome=dict(name=name,first=results,chosen=i,verified=False,trial=candidate,render=digest(pack/'series.json'))
    if i and stable(results[0],results[i]):
        independent=expose(src,lab/(name+'_validation'),view,[specs[0],candidate],
                     opt['seed']+9,opt['confirmation_samples'])
        second=readout(ctx,independent)
        outcome.update(verification=second,second=digest(independent/'series.json'),
                       verified=stable(*second),cost=relative(second[0]['fit'],second[1]['fit']))
    write(lab/(name+'.json'),outcome)
    return outcome


def verify_base(src,lab,view,opt=OPT):
    return confirm_round(src,lab,view,context(src,lab,view),capture(src,lab,view,opt),'coarse',opt)


def study(src,lab,view,opt=OPT,light=LIGHT):
    ctx=context(src,lab,view)
    initial=confirm_round(src,lab,view,ctx,capture(src,lab,view,opt),'coarse',opt)
    adaptive=confirm_round(src,lab,view,ctx,refine(src,lab,view,opt,light),'refine',opt)
    passed=[r for r in [initial,adaptive] if r['verified']]
    final=min(passed,key=lambda r:r['cost']) if passed else None
    info=dict(verified=bool(final),chosen=final['name'] if final else None,parameters=final['trial']['params'] if final else [],
              base=digest(lab/'coarse.json'),refinement=digest(lab/'refine.json'),settings=light,
              note='The repeats use a new Cycles seed. All eye and shadow targets are blocks of one photograph.')
    write(lab/'decision.json',info)
    return final


def proposal(parent,folder,cfg,view):
    """Jointly fit frame inclination and the reference lighting that its reflective surfaces see. Match identical source-camera rays, preserve panel geometry and energy, and verify both eyes and the projected wire shadow."""
    from . import pantoscopic
    system=cfg.get('optical_scene',{})
    if (not ('hdri' in system and system.get('detailed',{}).get('window',{}).get('panels')) or
        not view.get('ann',{}).get('nose_cast_edges') or not (parent/'optics.npz').is_file()):
        raise frame.Indeterminate('No registered glare or frame geometry')
    if any('standoff' in v for v in cfg.get('inherited',[])):
        raise frame.Indeterminate('The independent frame pose already passed its physical and ocular tests')
    lab=folder/'fit'/parent.name
    selection=study(parent,lab,view)
    if not selection:
        raise frame.Indeterminate('No rigid panel movement improved the shadow with both eyes protected')
    trial=selection['trial']
    g=frame.plan(parent,view)['geometry']
    with np.load(parent/'optics.npz') as raw:
        changes=pantoscopic.geometry(dict(raw),np.asarray(g['eye']),trial['step'],g['depth'])
    tmp=folder/'frame.partial.npz'
    np.savez(tmp,**changes)
    tmp.replace(folder/'optics.npz')
    cfg['native']=dict(relay=dict(geometry=g,guides=digest(folder/'optics.npz'),trial=trial))
    if 'room' in trial:
        system['hdri']['rotation']=trial['room']
    return dict(src=parent.name,selection=selection['name'],parameters=trial['params'],inclination=trial['step'],
                panels=len(trial['panels']),proof=digest(lab/'decision.json'),source=digest(parent/'portrait.blend'),
                note='Light directions, vertex distance and frame angles are inferred. Studio lighting is calibrated separately.')


def criterion(parent,folder,before,after):
    from . import pantoscopic
    from .analyze_photos import selected
    from .feedback import load_rgb
    ok,detail=pantoscopic.criterion(parent,folder,before,after)
    ctx=context(parent,folder/'fit'/parent.name,selected()[0])
    paired=[score(ctx,load_rgb(p/'matched.png')) for p in (parent,folder)]
    passes=stable(*paired)
    return bool(ok and passes),dict(physical_and_visual=detail,paired=paired,light_control=passes)


def main():
    from .native_pass import perform
    return perform('lash_arc','relay','p185_relay',proposal,criterion,
                   'front face eye bare_eye bare_face left45 right45 left90 right90',frame.Indeterminate)


if __name__=='__main__':
    main()
