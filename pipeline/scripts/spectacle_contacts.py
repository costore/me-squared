"""Exhaustive rigid-pair inspection of the calibrated frame. Run within Blender."""
from pathlib import Path
import sys,itertools
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest


def expected():
    # The pair of bevels forms each retaining groove. Pads are held by
    # the socket rather than intersecting the support arm or pin directly.
    linked=(('Bridge','Eyewire'),('Eyewire','Lens'),('Eyewire','Inner bevel'),('Lens','Inner bevel'),
            ('Eyewire','Hinge'),('Hinge','Temple'),('Hinge','Pivot pin'),('Pivot pin','Temple'),
            ('Temple','Earpiece'),('Eyewire','Pad arm'),('Pad arm','Pad socket'),
            ('Pad arm','Pad screw'),('Pad screw','Pad socket'),('Pad socket','Nose rest'))
    return {frozenset(p if p=='Bridge' else p+'.'+s for p in pair)
            for pair in linked for s in 'RL'}


def review(rows):
    assigned=expected()
    names=set().union(*assigned)
    remaining={frozenset(k) for k in itertools.combinations(names,2)}
    inspected=[]
    for a,b,count in rows:
        pair=frozenset((a,b))
        if pair not in remaining or not isinstance(count,int) or count<0:
            raise ValueError('Unknown, repeated or invalid part pair')
        remaining.remove(pair)
        linked=pair in assigned
        inspected.append(dict(parts=sorted(pair),assigned=linked,triangles=count))
    if remaining:
        raise ValueError('Not all rigid parts are accounted for')
    missing=[r for r in inspected if r['assigned'] and not r['triangles']]
    unintended=[r for r in inspected if not r['assigned'] and r['triangles']]
    return dict(complete=not (missing or unintended),inspected=inspected,contacts=len(assigned),
                missing=missing,unintended=unintended)


def shell(vertices,tri):
    xyz=np.asarray(vertices,dtype='d')
    tri=np.asarray(tri,dtype='i')
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all() or tri.ndim!=2
            or tri.shape[1]!=3 or tri.min()<0 or tri.max()>=len(xyz)):
        raise ValueError('Unregistered rigid mesh')
    a,b,c=(xyz-xyz.mean(axis=0))[tri].transpose(1,0,2)
    cross=np.cross(b-a,c-a)
    area=np.linalg.norm(cross,axis=1)*.5
    volume=float((a*cross).sum()/6.)
    ends=np.stack([tri,np.roll(tri,-1,axis=1)],axis=2).reshape(-1,2)
    low=np.min(ends,axis=1).astype('int64')
    high=np.max(ends,axis=1)
    _,which,count=np.unique(low*len(xyz)+high,return_counts=True,return_inverse=True)
    balance=np.bincount(which.reshape(-1),weights=np.sign(ends[:,0]-ends[:,1]))
    bad=int(np.count_nonzero((count!=2)|(balance!=0)))
    return dict(vertices=len(xyz),triangles=len(tri),volume_mm3=volume,watertight=not bad,
                outward=volume>0.,irregular_edges=bad,min_area_mm2=float(area.min()),
                zero_area=int(np.count_nonzero(area<1.e-12)))


def inspect(source):
    from scripts.probe_mount import index
    names=sorted(source)
    trees={k:index(*v) for k,v in source.items()}
    pairs=[[a,b,len(trees[a].overlap(trees[b]))] for a,b in itertools.combinations(names,2)]
    report=review(pairs)
    report['parts']={k:shell(*v) for k,v in source.items()}
    report['closed']=all(v['watertight'] and v['outward'] and not v['zero_area']
                         for v in report['parts'].values())
    return report


def geometry(location):
    check=location/'check.json'
    frame=read(check)
    data=read(location/'bvh.json')
    path=location/'evaluated.npz'
    if data['inputs']!=digest(check) or data['mesh']!=digest(path):
        raise ValueError('Invalid mounted inspection')
    with np.load(path,allow_pickle=False) as inp:
        parts={k:(inp[k],inp[k+'/tri']) for k in data['surfaces']}
    return parts,dict(parent=frame['scene'],measured=data['mesh'])


def current():
    import bpy
    from scripts.probe_mount import world_mesh
    group=bpy.data.collections['05 • Spectacles']
    graph=bpy.context.evaluated_depsgraph_get()
    parts={obj.name:world_mesh(obj,graph) for obj in group.all_objects if
           obj.type=='MESH' and not obj.hide_render}
    return parts,dict(parent=digest(bpy.data.filepath))


def run(location,out):
    parts,record=current() if location=='current' else geometry(Path(location))
    data=inspect(parts)
    receipt=dict(source=record,**data)
    write(out,receipt)
    failed={k:(r['irregular_edges'],r['zero_area'],round(r['volume_mm3'],5)) for k,r in data['parts'].items()
            if not (r['watertight'] and r['outward']) or r['zero_area']}
    print('Examined',len(data['inspected']),'Missing',data['missing'],'Unexpected',data['unintended'],
          'Mesh faults',failed,flush=True)


if __name__=='__main__':
    run(*sys.argv[sys.argv.index('--')+1:])
