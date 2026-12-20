"""Move the metal arm rings in camera coordinates and inspect the result in millimetres."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import probe_pad_fittings as fixture,return_wire as wire,scene,revision
from scripts.trace_reflection import index
from scripts.common import digest,read,write


def vertices(o):
    buf=np.empty(len(o.data.vertices)*3,'f')
    o.data.vertices.foreach_get('co',buf)
    return buf.reshape(-1,3).astype('d')


def controller(spec):
    jig=fixture.controller(spec)
    camera=bpy.context.scene.camera
    axes=np.asarray(camera.matrix_world)[:3,:2].T*np.array([[1.],[-1.]])
    if not np.allclose(axes@axes.T,np.eye(2),atol=1.e-6):
        raise ValueError('Unexpected camera scale')
    parts=['Pad screw','Pad socket','Pad arm']
    tables={}
    for k in 'RL':
        objects={key:bpy.data.objects[key+'.'+k] for key in parts}
        optical={key:index(bpy.data.objects[key+'.'+k],True)
             for key in ['Lens','Eyewire','Inner bevel','Nose rest']}
        tables[k]=(objects,optical,{key:vertices(obj) for key,obj in objects.items()})
    def configure(row):
        idx,adjustments=row['params']
        if not (0<=idx<len(wire.fit.OPT['trials'])) or len(adjustments)!=2:
            raise ValueError('Unknown nose-pad setting')
        jig(dict(params=wire.fit.OPT['trials'][idx]))
        stats={}
        for k,controls in zip('RL',adjustments,strict=True):
            group,optical,base=tables[k]
            delta=wire.field(controls,len(base['Pad arm'])//20)
            peak=0.
            for part,o in group.items():
                out=(vertices(o)+delta[part]@axes*.001).astype('f')
                o.data.vertices.foreach_set('co',out.ravel())
                o.data.update()
                if not np.array_equal(vertices(o),out):
                    raise ValueError('Lost pad arm precision')
                peak=max(peak,float(1000.*np.linalg.norm(out-base[part],axis=1).max()))
            bpy.context.view_layer.update()
            shapes={name:index(o,True) for name,o in group.items()}
            shapes.update(optical)
            def intersections(a,b):
                return len(shapes[a].overlap(shapes[b]))
            def tally(a,keys=parts):
                return [intersections(a,b) for b in keys]
            hits=dict(joins=[intersections('Pad arm','Eyewire'),intersections('Pad arm','Pad socket'),
                  intersections('Pad screw','Pad socket'),intersections('Pad socket','Nose rest')],
                  lens=tally('Lens'),bevel=tally('Inner bevel'),rim=tally('Eyewire',parts[:2]))
            stats[k]=dict(peak=peak,counts=hits,valid=bool(wire.fit.physical(hits) and
                      peak<wire.OPT['radius_mm']))
        return dict(settings=row['params'],sides=stats,valid=all(r['valid'] for r in stats.values()))
    return configure


def prepare(dst):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,dst)
    cfg=read(dst/'params.json')
    data=cfg['native']['return_wire']
    s=bpy.context.scene
    if (s['version']!=src.name or s.camera.name!='Camera • reference' or
          cfg['inherited'][-1]!=read(src/'params.json')['native']):
        raise ValueError('Unexpected arm fixture')
    rec=controller(data)(data['trial'])
    if not rec['valid'] or rec['sides']!=data['sides']:
        raise ValueError('Lost attachment or changed arm calibration')
    bpy.context.preferences.filepaths.save_version=0
    s['version']=dst.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
                 operations=['return_wire'],statistics=rec))


if __name__=='__main__':
    action,path=sys.argv[sys.argv.index('--')+1:]
    folder=Path(path).resolve()
    if action=='study':
        from scripts.probe_relay import study
        study(folder,controller)
    else:
        {'prepare':prepare}[action](folder)
