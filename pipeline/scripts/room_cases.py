"""Full physical orientation and lamp experiments using the same film, face and camera."""
import numpy as np
from .diffusion_rig import CFG,SOURCE,profile,rig,luma,masks
from .diffuser import WORK,REPORTS,OPT
from .common import ROOT,digest,write,read


def proposals(info):
    base=info['baseline']['rotation']
    out={'base':dict(angles=base,disable=False),'dark':dict(angles=base,disable=True)}
    valid=lambda a: (len(a)==3 and np.isfinite(a).all() and a[1]==0. and
                           abs(a[0])<=np.pi*.5 and abs(a[2])<=np.pi)
    if len(info['retained'])!=4 or not valid(base):
        raise ValueError('Four calibrated placements required')
    for i,row in enumerate(info['retained']):
        a=row['rotation']
        if not valid(a) or any(k['angles']==a for k in out.values()):
            raise ValueError('Duplicate or invalid angle')
        out[f'r{i+1}']=dict(angles=a,disable=False)
    return out


def compatible(a,b):
    return all(a.get(k) is not None and a[k]==b.get(k)
         for k in ['settings','camera','geometry','fixed','box','engine'])


def options():
    from .journal import signature
    info=read(REPORTS/'directions.json')
    source=ROOT/info['path']/'orientations.json'
    if digest(source)!=info['sha256']:
        raise ValueError('Changed orientation evidence')
    angles=proposals(read(source))
    initial=rig()
    old=initial/'fit/original'
    reference=read(old/'receipt.json')
    manifest=dict(pilots=angles,rig=digest(initial/'protocol.json'),lightmap=info['sha256'],
                 source=digest(SOURCE),reference=digest(old/'receipt.json'),
                 code=digest(ROOT/'scripts/probe_room_cases.py'),helper=digest(ROOT/'scripts/probe_diffusion.py'),
                 controls=CFG,model=OPT['name'])
    folder=WORK/'tests'/signature(None,manifest,[])[:16]
    recipe=folder/'rig.json'
    if not recipe.exists():
        write(recipe,manifest)
    if (read(recipe)!=manifest or digest(old/'portrait.png')!=reference['image']
             or digest(old/'portrait.blend')!=reference['model']):
        raise ValueError('Different observation setup')
    return folder,angles


def shoot(base,stage,name,prototype,lamps=None):
    from .runtime import blender
    folder=base/stage/name
    doc=folder/'settings.json'
    recipe=base/'rig.json'
    details=read(recipe)
    if prototype not in details['pilots'] or details['controls']!=CFG:
        raise ValueError('Unregistered lamp case')
    plan=dict(stage=stage,name=name,prototype=prototype,lamps=profile(lamps or {}),
         reference=digest(recipe),disable=[],settings=CFG[stage])
    if not doc.exists():
        write(doc,plan)
    if read(doc)!=plan or (prototype=='dark' and lamps):
        raise ValueError('Changed physical experiment')
    marker=folder/'capture.json'
    if not marker.exists():
        blender('Specular control '+name+' '+stage,'probe_room_cases',doc,
                file=SOURCE,log=folder/'cycles.log')
    row=read(marker)
    picture=folder/'portrait.png'
    if (row['source']!=digest(doc) or row['settings']!=plan['settings'] or row['image']!=digest(picture)
           or row['model']!=digest(folder/'portrait.blend') or
           not np.allclose(row['orientation'],details['pilots'][prototype]['angles'],atol=1e-6)):
        raise ValueError('Image does not match the model settings')
    if name!='base' and not compatible(read(base/stage/'base/capture.json'),row):
        raise ValueError('Unmatched camera pair')
    a,b,c,d=row['box']
    film=luma(picture,(d-b,c-a))
    if stage!='review':
        masks(film.shape,row['box'],row['geometry'])
    print(stage,name,'mean luminance',round(float(film.mean()),4),flush=True)
    return row,film


if __name__=='__main__':
    base,variants=options()
    for key in variants:
        shoot(base,'fit',key,key)
