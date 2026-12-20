"""Estimate the position of the physical illuminant from rim shadows on the cheeks."""
import numpy as np
from .common import CP,ROOT,read,write,digest

OPT=read(ROOT/'configs/rim-light.json')
BASE=CP/'31_rim_incidence'


def incident(az,el,opt=OPT):
    a,e=np.deg2rad([az,el])
    vec=np.array([np.sin(a)*np.cos(e),-np.cos(a)*np.cos(e),np.sin(e)])
    return dict(azimuth=az,elevation=el,position=(opt['origin']+opt['distance_m']*vec).tolist(),
                target=opt['origin'])


def dome(opt=OPT):
    grid=[np.arange(a,b+1.e-6,k).tolist() for a,b,k in opt['angles']]
    return [incident(a,e,opt) for a in grid[0] for e in grid[1]]


def preference(occ,irradiance,valid,target,baseline,weights,blur_samples):
    """Contrast relative to the local mean along a normal section.

    Visibility is determined on the actual triangle geometry. Normalize away the
    broad variation of cheek tone and ignore the direct reflection of the rim.
    """
    from scipy.ndimage import gaussian_filter1d
    w=valid*(baseline>.119)*(target>.114)*weights
    effect=np.log((baseline+.035)/(target+.035))
    def center(a):
        return a-np.sum(a*w,axis=-1,keepdims=True)/np.maximum(.001,w.sum(-1,keepdims=True))
    residual=center(effect)
    field=gaussian_filter1d(occ.astype('f')*np.minimum(1.,irradiance/.27),blur_samples,axis=2)
    signal=center(field)
    dot=np.sum(w*signal*residual,axis=(1,2))
    xx=np.sum(w*signal**2,axis=(1,2))
    yy=np.sum(w*residual**2)
    return dot/np.sqrt((xx+.0017*w.sum())*(yy+.0001))


def select(samples,score,limit,separation):
    vec=np.asarray([a['position'] for a in samples])-np.asarray([a['target'] for a in samples])
    vec/=np.linalg.norm(vec,axis=1,keepdims=True)
    ids=[]
    for i in np.argsort(-np.asarray(score)):
        if score[i]<=0.:
            break
        if all(vec[i]@vec[j]<np.cos(np.deg2rad(separation)) for j in ids):
            ids.append(int(i))
        if len(ids)>=limit:
            break
    return ids


def beam(point,focus,diameter,degrees):
    # Do not recompute the lamp position relative to the shifted receiving patch.
    distance=np.linalg.norm(point['position']-np.asarray(focus))
    spread=np.deg2rad(degrees)
    return dict(position=point['position'],target=list(focus),diameter=diameter,spread=spread,
                energy=20.*distance**2*np.sin(spread*.5)**2/3.)


def trace(parent,folder,view,opt=OPT):
    from .practicals import sections
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    arcs=view['ann']['cast_shadow_bands']
    picked=[arcs[i] for i in opt['band_indices']]
    xy,_,_,_=sections(picked,1.)
    source=parent/'portrait.blend'
    spec=dict(source=parent.name,file=digest(source),layout=dome(opt),receiving=picked)
    key=folder/'spec.json'
    if key.is_file() and read(key)!=spec:
        raise ValueError('A different head or dome was traced here')
    if not key.is_file():
        np.save(folder/'receiver.npy',xy)
        write(key,spec)
    if not (folder/'trace.json').is_file():
        blender('Rim transmission','probe_shadow',folder,file=source,log=folder/'trace.log')
    record=read(folder/'trace.json')
    if (record['layout']!=digest(key) or record['checksum']!=digest(folder/'angular.npz') or
        not np.allclose(np.load(folder/'receiver.npy'),xy)):
        raise ValueError('Damaged receiver')
    return record


def withheld(marks,index):
    """Use the global profile index in spotlight.prepare, even for disjoint arcs."""
    from .practicals import sections
    counts=[len(sections([m],1.)[0]) for m in marks]
    absolute=sum(counts[:index])+np.arange(counts[index])
    return (absolute//4)%6==1


def separate(original):
    return [[i] for i in range(len(original))]


def shortlist(parent,folder,view,opt=OPT):
    from .practicals import sections,scan
    from .regions import blur
    from .feedback import load_rgb
    from .transport import LUMA
    spec=read(folder/'spec.json')
    marks=spec['receiving']
    lamps=spec['layout']
    src=view['rgb'].astype('f')/255.
    prev=load_rgb(parent/'matched.png',src.shape[1::-1])
    result=[]
    with np.load(folder/'angular.npz') as data:
        start=0
        xy=np.load(folder/'receiver.npy')
        h,w=xy.shape[:2]
        ok=data['visible'].reshape(h,w)
        receivers=data['points'].reshape(h,w,3)
        occ=data['occlusion'].reshape(len(lamps),h,w)
        irradiance=data['irradiance'].reshape(occ.shape).astype('f')
        for band_index,mark in zip(opt['band_indices'],marks,strict=True):
            arc,weight,u,_=sections([mark],1.)
            index=slice(start,start+len(arc))
            start+=len(arc)
            a,b=[scan(blur(im@LUMA,1.26),arc) for im in [src,prev]]
            valid=ok[index]
            center=receivers[index][valid&(abs(u)<.21)]
            focus=np.median(center,axis=0)
            keep=~withheld(view['ann']['cast_shadow_bands'],band_index)
            scores=[]
            for mask in [keep,~keep]:
                bins=[]
                for sigma in opt['blur_samples']:
                    blocks=[]
                    for j in range(0,len(lamps),192):
                        batch=np.s_[j:j+192,index,:]
                        blocks.append(preference(occ[batch],irradiance[batch],valid,a,b,
                                               weight*mask[:,None],sigma))
                    bins.append(np.concatenate(blocks))
                scores.append(np.max(bins,axis=0))
            ids=select(lamps,scores[0],opt['retained'],opt['frame_separation_degrees'])
            rows=[dict(index=i,train=scores[0][i],hold=scores[1][i],incident=lamps[i]) for i in ids]
            result.append(dict(retained=rows,receiver=focus,active=int(valid.sum())))
    write(folder/'shortlist.json',result)
    return result


def emitters(groups,opt=OPT):
    batch=[]
    for k,group in enumerate(groups):
        for i,row in enumerate(group['retained']):
            if k>0 and i>2:
                break
            for j,(diameter,spread) in enumerate(zip(opt['illumination_diameter_m'],opt['spread_deg'],strict=True)):
                if j==2 and i>2:
                    break
                lamp=beam(row['incident'],group['receiver'],diameter,spread)
                batch.append(lamp)
    # Real aperture cutoffs restrict the extra exposure of the upper forehead.
    for k,group in enumerate(groups):
        for i,row in enumerate(group['retained']):
            if k and i not in (0,2):
                continue
            for diameter,spread,dz in opt.get('narrow',[]):
                aim=np.asarray(group['receiver'])+[0.,0.,dz]
                batch.append(beam(row['incident'],aim.tolist(),diameter,spread))
    return batch


def capture(parent,folder,view,opt=OPT):
    from .runtime import blender
    trace(parent,folder,view,opt)
    lines=shortlist(parent,folder,view,opt)
    arrays=emitters(lines,opt)
    if not arrays:
        raise ValueError('No supportive incidence direction')
    work=folder/'emission'
    work.mkdir(exist_ok=True)
    original=read(parent/'params.json')['light']['calibrated']
    groups=separate(original)
    entry=dict(source=parent.name,scene=digest(parent/'portrait.blend'),settings=opt,original=original,
               emitters=arrays,blocks=groups)
    path=work/'lights.json'
    if path.is_file() and read(path)!=entry:
        raise ValueError('A different scene was exposed here')
    write(path,entry)
    rec=work/'results.json'
    if not rec.exists():
        blender('Two cheek directions','probe_spot',work,file=parent/'portrait.blend',log=work/'exposure.log')
    if read(rec)['spec']!=digest(path):
        raise ValueError('Stale incidence series')
    return work


def apply(cfg,record):
    cfg['light']['calibrated']=record['lamps']
    cfg['camera']['gamma']=record['selected']['gamma']
    apertures=[dict(index=i,value=s['spread']) for i,s in enumerate(record['lamps']) if 'spread' in s]
    cfg['optical_scene'].setdefault('detailed',{}).update(angular=apertures,
                                                        use_light_tree=OPT['use_light_tree'])
    cfg['quality']=OPT['samples']


def proposal(parent,folder,cfg,view):
    """Trace the physical frames from measured skin positions. Keep emitter positions fixed while focusing the beam. Solve for the individual powers of the existing soft sources and a sparse set of spotlights. Retain only candidates verified with a full rerender."""
    from .spotlight import solve_lamps
    measurement=capture(parent,BASE,view)
    output=folder/'directions.json'
    if not output.is_file() or not (folder/'support.npz').exists():
        solve_lamps(parent,folder,view,OPT,measurement)
    record=read(output)
    source=record['settings']
    if (source['source']!=digest(parent/'matched.png') or source['options']!=OPT or
            source['lab']!=digest(measurement/'results.json')):
        raise ValueError('Rim lighting no longer corresponds to its measured exposures')
    apply(cfg,record)
    return dict(record,directions=read(BASE/'shortlist.json'),trace=read(BASE/'trace.json'))


def criterion(parent,folder,before,after):
    from .spotlight import criterion as check
    ok,details=check(parent,folder,before,after)
    goal,old,new=np.asarray(details['contrast_levels'])
    focus=OPT['band_indices']
    guard=OPT['guard']
    delta=[np.mean(abs(x[focus]-goal[focus])) for x in [old,new]]
    tone=details['current']['absolute']<details['earlier']['absolute']*guard
    skin=after['regions']['skin']['delta_e76']<before['regions']['skin']['delta_e76']*1.088
    return bool(ok and tone and skin and delta[1]<delta[0]*.953),dict(
            details,cheek_band_error=delta,skin_tolerance=skin,tone_tolerance=tone)


def main():
    import sys
    from .analyze_photos import selected
    from .surface_pass import search
    marks=selected()[0]['ann'].get('cast_shadow_bands',[])
    reason=''
    if len(marks)<=max(OPT['band_indices']):
        reason='No pair of observable frame shadows'
        write(BASE/'skipped.json',dict(reason=reason))
    search(sys.modules[__name__],'labial','rim_key','p123_key',
           'front bare_front eye face skin right45',reason)


if __name__=='__main__':
    main()
