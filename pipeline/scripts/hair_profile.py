"""Compare light falloff along a 3D temple profile. This is a prior, not a second photo."""
import numpy as np
from .common import CP,ROOT,OUT,REPORT,digest,read,write
WORK=CP/'feedback'


def trace(gray,xy,offset,w):
    from .raster import sample
    valid=(xy>1.).all(1)&(xy<np.asarray(gray.shape[::-1])-1).all(1)
    bins=np.arange(-48.,6.,3.)
    def accum(v):
        return np.histogram(offset[valid],bins,weights=v[valid])[0]
    light=sample(np.ascontiguousarray(gray,dtype='f'),xy)
    counts=accum(w)
    active=counts>4.
    if active.sum()<8:
        raise ValueError('Not enough visible profile points')
    value=accum(w*light)[active]/counts[active]
    # A dark island near the forehead produces a reversal in the expected rise.
    return dict(count=int(active.sum()),light=value,mid_mm=.5*(bins[:-1]+bins[1:])[active],
         shadow=float(np.max(np.maximum.accumulate(value)-value)))


def proof(guide,studio,folder,modes,view='right45',size=2112,samples=78,seed=349920):
    from .runtime import blender
    from .feedback import load_rgb
    from .transport import LUMA
    from .generate_textures import png
    if not modes or modes[0]!=0:
        raise ValueError('A reference exposure is required')
    selected=read(guide)
    spec=dict(sha=digest(studio),motion=selected,modes=modes,view=view,size=size,samples=samples,
             seed=seed,program=digest(ROOT/'scripts/probe_hair_profile.py'))
    request=folder/'request.json'
    if not request.exists():
        write(request,spec)
    if read(request)!=spec:
        raise ValueError('The proof must reuse the same taper scene and settings')
    output=folder/'profiles.json'
    if not output.exists():
        blender('Nested profile proof','probe_hair_profile',folder,file=studio,log=folder/'cycles.log')
    data=read(output)
    if data['input']!=digest(request) or len(data['images'])!=len(modes):
        raise ValueError('Incomplete taper proof')
    if len({row['device'] for row in data['images']})!=1:
        raise ValueError('Mixed profile rendering devices')
    from .coverage import read_hair
    from .falloff import domain
    p,_=read_hair(WORK/selected['source'],'scalp')
    area=domain(p,selected['sign'],selected['options'])
    with np.load(CP/selected['file']) as z:
        if not np.array_equal(z['ids'],area['ids']):
            raise ValueError('Different roots')
    if digest(folder/'positions.npz')!=data['positions']:
        raise ValueError('Changed armature')
    with np.load(folder/'positions.npz') as z:
        xy=z['xy']
    offset=area['xy'][:,0]+selected['options']['distance_mm'][0]
    weights=area['w']*np.exp(-.5*((p[area['ids'],0,1]-62.)/7.6)**2)
    l,t,r,b=data['rect']
    images=[]
    stats=[]
    for index,row in enumerate(data['images']):
        img=folder/f'{index:03d}.png'
        if row['sha']!=digest(img) or row['mode']!=modes[index]:
            raise ValueError('Different profile crop')
        frame=load_rgb(img)
        images.append(frame[t:b,l:r])
        stats.append(trace(frame@LUMA,xy,offset,weights))
    png(folder/'comparison.png',np.hstack(images))
    write(folder/'traces.json',dict(source=digest(output),samples=stats))
    print('Side-lamp shadow reversals',[round(v['shadow'],5) for v in stats])
    return stats
