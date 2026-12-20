"""Predict optical occlusion in annotated shadow bands by tracing the actual eyewear."""
import hashlib,json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .common import read,write,digest,ROOT,CP


def fingerprint(*parts):
    return hashlib.sha256(json.dumps(parts,sort_keys=True,allow_nan=False).encode()).hexdigest()


def layout(azimuth,elevation,distance):
    center=[.0,-.072,.021]
    lamps=[]
    for a in azimuth:
        for b in elevation:
            x,y=np.deg2rad([a,b])
            point=np.array(center)+distance*np.array([np.sin(x)*np.cos(y),-np.cos(x)*np.cos(y),np.sin(y)])
            lamps.append(dict(azimuth=float(a),elevation=float(b),position=point.tolist(),target=center))
    return lamps


def diverse(angles,score,count,limit):
    a,b=np.deg2rad(np.array(angles)).T
    v=np.c_[np.sin(a)*np.cos(b),np.cos(a)*np.cos(b),np.sin(b)]
    order=np.argsort(-np.asarray(score))
    result=[]
    for i in order:
        if len(result)>=count:
            break
        if result and (v[result]@v[i]).max()>np.cos(np.deg2rad(limit)):
            continue
        result.append(int(i))
    return result


def line_quality(target,occluded,irradiance,w,u):
    """Normalized cross-profile correlation with a compact finite light source."""
    def center(a):
        return a-(a*w).sum(-1,keepdims=True)/np.maximum(.0001,w.sum(-1,keepdims=True))
    contrast=center(-np.log(np.maximum(target,.003)+.064))
    softened=gaussian_filter1d(occluded.astype('f'),2.4,axis=-1,mode='nearest')
    base=gaussian_filter1d(irradiance.astype('f'),4.1,axis=-1,mode='nearest')
    transfer=center(softened)*np.sqrt(base)
    high=np.sum(transfer*(contrast*w),axis=(1,2))
    norm=np.sqrt((.025+np.sum(transfer**2*w,axis=(1,2)))*(.03+np.sum(contrast**2*w)))
    covered=(np.sum(np.abs(transfer)*w,axis=(1,2))/max(1.,w.sum()))
    return high/norm*np.minimum(1.,covered/.093)


def traces(view):
    from .practicals import sections
    parts=[]
    for band in view['ann']['cast_shadow_bands']:
        coords,weight,u,radius=sections([band],1.)
        parts.append(dict(coords=coords,weight=weight,u=u))
    return parts


def survey(parent,view,folder,cfg):
    from .runtime import blender
    from .feedback import WORK
    folder.mkdir(exist_ok=True,parents=True)
    origin=WORK/read(WORK/'follicles.json')['best']
    def geometry(f):
        data=read(f/'params.json')
        return fingerprint(digest(f/'optics.npz'),digest(f/'delta.npy'),
                    data['material']['bake_dir'],data['camera'],data['optical_scene'].get('bevel'))
    root=origin if geometry(origin)==geometry(parent) else parent
    parts=traces(view)
    points=np.concatenate([part['coords'] for part in parts],0)
    directions=layout(range(*cfg['range_x']),range(*cfg['range_y']),cfg['distance_m'])
    path=folder/'spec.json'
    spec=dict(file=digest(root/'portrait.blend'),geometry=geometry(root),source=root.name,layout=directions,
              receiving=fingerprint(view['ann']['cast_shadow_bands']))
    if path.is_file() and read(path)!=spec:
        raise ValueError('Eyewear geometry differs from the recorded survey')
    write(path,spec)
    np.save(folder/'receiver.npy',points)
    valid=folder/'trace.json'
    output=folder/'angular.npz'
    if not valid.exists() or not output.exists():
        blender('eyewear-rays','probe_shadow',folder,file=root/'portrait.blend',log=folder/'trace.log')
    trace=read(valid)
    if trace['layout']!=digest(path) or trace['checksum']!=digest(output):
        raise ValueError('Invalid angular response')
    return parts,output,directions


def allocate(pooled,groups,limit):
    """Include a representative of each supported band before alternative directions."""
    first=[group['choices'][0] for group in groups if group['choices']]
    options=[k for group in groups for k in group['choices'][1:]]
    return list(dict.fromkeys([*first,*pooled,*options]))[:limit]


def proposals(parent,view,folder,cfg):
    from .feedback import load_rgb
    from .regions import blur
    from .raster import sample
    from .transport import LUMA
    parts,output,lamps=survey(parent,view,folder,cfg)
    coords=np.concatenate([row['coords'] for row in parts])
    img=blur((view['rgb'].astype('f')/255.)@LUMA,1.76)
    with np.load(output) as archive:
        shape=coords.shape[:2]
        known=archive['visible'].reshape(shape)
        occ=archive['occlusion'].reshape(-1,*shape)
        irr=archive['irradiance'].astype('f').reshape(-1,*shape)
    angles=np.array([[l['azimuth'],l['elevation']] for l in lamps])
    starts=0
    profiles=[];tests=[]; strength=[]
    for data in parts:
        pts=data['coords']
        end=starts+len(pts)
        use=np.s_[starts:end]
        target=sample(img,pts)
        period=cfg['held_out_period']
        train=(np.arange(len(pts))//3)%period!=1
        mask=known[use]*data['weight']
        for group,collection in [(train,profiles),(~train,tests)]:
            score=line_quality(target[group],occ[:,use][:,group],irr[:,use][:,group],mask[group],data['u'])
            collection.append(score)
        strength.append(data['weight'].max())
        starts=end
    profiles=np.stack(profiles)
    tests=np.stack(tests)
    total=np.average(profiles,0,weights=strength)
    use=diverse(angles,total,cfg['pooled'],cfg['separation_deg'])
    groups=[]
    for i,scores in enumerate(profiles):
        candidates=diverse(angles,scores,cfg['per_band'],cfg['separation_deg'])
        valid=[k for k in candidates if scores[k]>=cfg['min_match']]
        groups.append(dict(band=i,max_score=scores.max(),choices=valid))
    picked=allocate(use,groups,cfg['angles_limit'])
    report=[]
    for i in picked:
        report.append(dict(**lamps[i],index=i,pooled=total[i],per_section=profiles[:,i],held_out=tests[:,i]))
    np.savez(folder/'scores.npz',angles=angles,scores=profiles,held_out=tests,total=total)
    write(folder/'shortlist.json',dict(visible_fraction=known.mean(),candidates=report,groups=groups))
    return report


if __name__=='__main__':
    from .feedback import WORK
    from .analyze_photos import selected
    proposals(WORK/read(WORK/'follicles.json')['best'],selected()[0],CP/'19_shadow_angles',
              read(ROOT/'configs/shadow-rays.json'))
