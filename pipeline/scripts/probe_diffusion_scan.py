"""Verify applied lights and the photographic world, then meter both eyes at delivery scale."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read,write,digest
from scripts import scene,plates
from scripts.probe_diffusion import hull
from scripts.probe_editorial_plate import inspect
from scripts.probe_room_cases import fixed


def examine(folder,render):
    plan=read(folder/'plan.json')
    check=plan['validation']
    meta=read(folder/'rig.json')
    if (digest(folder/'plan.json')!=meta['source'] or digest(__file__)!=check['worker']
          or meta['sha256']!=digest(bpy.data.filepath)):
        raise ValueError('Wrong final portrait')
    s=bpy.context.scene
    r=s.render
    c=s.cycles
    if (inspect(s,plan)['actual']!=meta['actual'] or fixed()!=check['fixed'] or
         s.get('Diffusion setting')!=check['key'] or s.get('Diagnostic reflection mask')):
        raise ValueError('Portrait or photographic camera was edited')
    for lamp in plan['trial']['lights']:
        k=lamp['name']
        o=bpy.data.objects['Portrait • '+k]
        if (not all([o.visible_diffuse,o.visible_glossy,o.visible_transmission]) or
            o.data.use_nodes!=(k in check['lamps'])):
            raise ValueError('Changed light visibility')
        if k in check['lamps']:
            for attribute,field in [('apron_width','margin'),('power_mix','amount'),('size_correction','scale')]:
                if not np.isclose(o.data[attribute],check['lamps'][k][field]):
                    raise ValueError('Different lamp curve')
    nodes=s.world.node_tree.nodes
    angle=list(nodes['Room orientation'].inputs['Rotation'].default_value)
    intensity=nodes['Reflected studio'].inputs['Strength'].default_value
    if (not np.allclose(angle,check['rotation'],atol=1e-6)
         or bool(intensity==0.)!=check['off']):
        raise ValueError('Unexpected reflected room')
    geom={name:hull(s,bpy.data.objects[name]) for name in ('Lens.R','Lens.L','Iris.R','Iris.L')}
    w,h=r.resolution_x,r.resolution_y
    config=dict(width=w,height=h,seed=c.seed,samples=c.samples)
    box=np.rint(np.array(check['bounds'])*[w,h,w,h]).astype(int).tolist()
    proof=dict(source=meta['sha256'],angle=angle,intensity=intensity,box=box,geometry=geom,settings=config)
    if render:
        r.use_crop_to_border=r.use_border=True
        r.border_min_x,r.border_min_y,r.border_max_x,r.border_max_y=plates.border(w,h,box)
        proof['engine']=scene.device()
        temp=folder/'guide.partial.png'
        dest=folder/'guide.png'
        scene.render(temp)
        temp.replace(dest)
        proof['guide']=digest(dest)
    write(folder/'sensor.json',proof)


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    examine(Path(args[0]),args[1]=='guide')
