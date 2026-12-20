"""Size and inspect the existing pad hardware on both sides of the physical frame."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import bpy
from scripts import scene,pad_fittings as fit,revision
from scripts.trace_reflection import index
from scripts.common import digest,read,write


def controller(spec):
    components=['Pad screw','Pad socket','Pad arm']
    optical={}
    base={}
    by_side={}
    steel=None
    for side in 'RL':
        ob={k:bpy.data.objects[k+'.'+side] for k in components}
        by_side[side]=ob
        raw={}
        for name,obj in ob.items():
            if obj.hide_render or not np.allclose(np.asarray(obj.matrix_world),np.eye(4),atol=1.e-7):
                raise ValueError('Unexpected pad frame geometry')
            pts=np.empty(len(obj.data.vertices)*3,'f')
            obj.data.vertices.foreach_get('co',pts)
            raw[name]=pts.reshape(-1,3).astype('d')@scene.BASIS*1000.
            if name!='Pad socket':
                observed=obj.data.materials[0]
                if steel is not None and observed!=steel:
                    raise ValueError('Inconsistent pad materials')
                steel=observed
        base[side]=raw
        optical[side]={k:index(bpy.data.objects[k+'.'+side],True)
                      for k in ['Eyewire','Lens','Nose rest','Inner bevel']}
    metal=steel.copy()
    metal.name='Temple hardware • nose-pad fasteners'
    node=metal.node_tree.nodes['Principled BSDF']
    tint=np.array(node.inputs['Base Color'].default_value)
    rough=node.inputs['Roughness'].default_value
    for table in by_side.values():
        for name in ['Pad screw','Pad arm']:
            table[name].data.materials[0]=metal
    def install(row):
        case=row['params']
        if case not in fit.OPT['trials']:
            raise ValueError('Unrecognised fastener calibration')
        shade=tint.copy()
        shade[:3]*=case[-2]
        node.inputs['Base Color'].default_value=shade
        node.inputs['Roughness'].default_value=rough*case[-1]
        stats={}
        for side in 'RL':
            values=fit.reshape(base[side],case)
            table=by_side[side]
            change=[]
            for k,coords in values.items():
                data=table[k].data
                raw=scene.world(coords).astype('f').ravel()
                data.vertices.foreach_set('co',raw)
                data.update()
                check=np.empty_like(raw)
                data.vertices.foreach_get('co',check)
                if not np.array_equal(check,raw):
                    raise ValueError('Inconsistent fastener coordinates')
                change.append(float(np.linalg.norm(coords-base[side][k],axis=1).max()))
            stats[side]=dict(peak=max(change))
        bpy.context.view_layer.update()
        for side in 'RL':
            parts={k:index(v,True) for k,v in by_side[side].items()}
            parts.update(optical[side])
            def tally(a,b):
                return len(parts[a].overlap(parts[b]))
            def blocked(k,names=components):
                return [tally(k,other) for other in names]
            counts=dict(joins=[tally('Pad arm','Eyewire'),tally('Pad arm','Pad socket'),
                      tally('Pad screw','Pad socket'),tally('Pad socket','Nose rest')],
                      lens=blocked('Lens'),bevel=blocked('Inner bevel'),rim=blocked('Eyewire',components[:2]))
            stats[side].update(counts=counts,valid=bool(fit.physical(counts) and
                  stats[side]['peak']<fit.OPT['guard']['max_motion_mm']))
        return dict(settings=case,sides=stats,valid=all(x['valid'] for x in stats.values()))
    return install


def verify(folder):
    spec=read(folder/'request.json')
    if spec['model']!=digest(bpy.data.filepath):
        raise ValueError('Different optical scene')
    target=controller(spec)
    result=[target(dict(params=case)) for case in fit.OPT['trials']]
    write(folder/'contacts.json',dict(request=digest(folder/'request.json'),rows=result))


def prepare(dst):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,dst)
    cfg=read(dst/'params.json')
    data=cfg['native']['pad_fittings']
    s=bpy.context.scene
    if (s['version']!=src.name or s.camera.name!='Camera • reference' or
          cfg['inherited'][-1]!=read(src/'params.json')['native']):
        raise ValueError('Unexpected camera or frame')
    rec=controller(data)(data['trial'])
    if not rec['valid'] or rec['sides']!=data['sides']:
        raise ValueError('The calibrated barrel contacts were not reproduced')
    bpy.context.preferences.filepaths.save_version=0
    s['version']=dst.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
                 operations=['pad_fittings'],statistics=rec))


if __name__=='__main__':
    action,path=sys.argv[sys.argv.index('--')+1:]
    folder=Path(path).resolve()
    if action=='study':
        from scripts.probe_relay import study
        study(folder,controller)
    else:
        {'prepare':prepare,'verify':verify}[action](folder)
