"""Mount the measured profile in the physical Cycles scene and measure real displacements."""
import bpy,sys,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene,frame_section,bevel_curve as bc,probe_relay
from scripts.common import read,write,digest


def controller(spec):
    src=Path(bpy.data.filepath).resolve().parent
    initial=frame_section.read_state(src)
    n=len(initial[0][0])
    base=np.array([q[3] for q in initial])
    original=hashlib.sha256(base.tobytes()).hexdigest()
    def adjust(trial):
        arr=np.asarray(trial['params'],float)
        if arr.shape==(3,):
            arr=np.broadcast_to(arr,(len(initial),n,3))
        changes=[]
        shapes=[]
        for side,(rim,r,wire,old),params in zip('RL',initial,arr,strict=True):
            obj=bpy.data.objects['Inner bevel.'+side]
            if len(obj.data.vertices)!=n*13 or obj.data.users!=1 or obj.data.has_custom_normals:
                raise ValueError('Unexpected section '+side)
            v=bc.alter(rim,old,params)
            info=frame_section.measure(wire,old,wire,v)
            if not info['safe']:
                raise ValueError('Excessive change in bevel section '+side+str(info))
            values=np.ascontiguousarray(scene.world(v),'f').ravel()
            obj.data.vertices.foreach_set('co',values)
            obj.data.update()
            actual=np.empty_like(values)
            obj.data.vertices.foreach_get('co',actual)
            if not np.array_equal(actual,values):
                raise ValueError('Unsaved trim')
            changes.append(info)
            shapes.append(hashlib.sha256(actual.tobytes()).hexdigest())
        bpy.context.view_layer.update()
        return dict(settings=trial['params'],before=original,mesh=shapes,checks=changes)
    return adjust


if __name__=='__main__':
    mode,place=sys.argv[sys.argv.index('--')+1:]
    lab=Path(place).resolve()
    if mode=='study':
        plan=read(lab/'plan.json')
        if 'native' in plan:
            from scripts.pigment_delta import resized
            r=bpy.context.scene.render
            original=[r.resolution_x,r.resolution_y]
            if (original!=plan['native'] or
                  resized(plan['native_box'],original,plan['resolution'])!=plan['box']):
                raise ValueError('Proof lost the original frame')
            r.resolution_x,r.resolution_y=plan['resolution']
        probe_relay.study(lab,controller)
    elif mode=='measure':
        initial=frame_section.read_state(Path(bpy.data.filepath).resolve().parent)
        np.savez(lab/'stock.npz',rims=np.array([q[0] for q in initial]),radii=np.array([q[1] for q in initial]),
            wire=np.array([q[2] for q in initial]),trim=np.array([q[3] for q in initial]))
        adjust=controller({})
        for field in read(bc.ROOT/'configs/bevel-curve.json')['sweep']:
            result=adjust(dict(params=field))
            print('TEST',field,min(k['lip']['min_cos'] for k in result['checks']))
    else:
        raise ValueError('Unrecognized bevel measurement')
