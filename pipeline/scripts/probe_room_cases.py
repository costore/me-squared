"""Shoot one registered orientation and verify that the photo camera world is untouched."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from scripts import scene,plates,studio_turn,probe_diffusion
from scripts.common import read,write,digest


def fixed():
    ref=bpy.data.scenes['02 • Photo match']
    sky=ref.world.node_tree.nodes
    return dict(rotation=list(sky['Room orientation'].inputs['Rotation'].default_value),
       intensity=sky['Reflected studio'].inputs['Strength'].default_value,
       gamma=ref.view_settings.gamma,exposure=ref.view_settings.exposure,
       camera=[list(x) for x in ref.camera.matrix_world])


def stage(s,case,manifest):
    if fixed().get('camera') is None or s.get('Studio trial')!=manifest['model']:
        raise ValueError('Unknown portrait')
    profile=manifest['pilots'][case['prototype']]
    old=fixed()
    ref=bpy.data.scenes['02 • Photo match']
    studio_turn.apply(s.world,ref.world,profile['angles'])
    if profile['disable']:
        s.world.node_tree.nodes['Reflected studio'].inputs['Strength'].default_value=0.
    lights=probe_diffusion.adjust(s,case,manifest['controls'])
    bpy.context.view_layer.update()
    if fixed()!=old:
        raise ValueError('Photographic reference changed')
    return lights


def capture(doc):
    recipe=doc.parent.parents[1]/'rig.json'
    manifest=read(recipe)
    choice=read(doc)
    config=choice['settings']
    if (digest(__file__)!=manifest['code'] or digest(bpy.data.filepath)!=manifest['source']
            or digest(recipe)!=choice['reference'] or digest(probe_diffusion.__file__)!=manifest['helper']):
        raise ValueError('Unverified light worker')
    s=bpy.context.scene
    lights=stage(s,choice,manifest)
    r=s.render
    w,h=config['width'],config['height']
    r.resolution_x,r.resolution_y,r.resolution_percentage=w,h,100
    box=[0,0,w,h]
    r.use_border=r.use_crop_to_border=(choice['stage']!='review')
    if r.use_border:
        box=np.rint(np.array(manifest['controls']['bounds'])*[w,h,w,h]).astype('i').tolist()
        r.border_min_x,r.border_min_y,r.border_max_x,r.border_max_y=plates.border(w,h,box)
    c=s.cycles
    c.samples=config['samples']
    c.seed=config['seed']
    c.use_adaptive_sampling=False
    c.use_animated_seed=False
    c.use_denoising=True
    c.denoiser='OPENIMAGEDENOISE'
    device=scene.device()
    bpy.context.view_layer.update()
    geom={name:probe_diffusion.hull(s,bpy.data.objects[name]) for name in ('Lens.R','Lens.L','Iris.R','Iris.L')}
    orientation=list(s.world.node_tree.nodes['Room orientation'].inputs['Rotation'].default_value)
    folder=doc.parent
    r.filepath='//portrait.png'
    bpy.context.preferences.filepaths.save_version=0
    data=dict(source=digest(doc),geometry=geom,engine=device,box=box,settings=config,fixed=fixed(),
          orientation=orientation,camera=[list(v) for v in s.camera.matrix_world],
          lamps={k:dict(size=[v.data.size,v.data.size_y],power=v.data.energy,nodes=v.data.use_nodes)
               for k,v in lights.items()})
    scene.save(folder/'portrait.blend',pack=False)
    tmp=folder/'portrait.partial.png'
    scene.render(tmp)
    tmp.replace(folder/'portrait.png')
    write(folder/'capture.json',dict(**data,model=digest(folder/'portrait.blend'),image=digest(folder/'portrait.png')))


if __name__=='__main__':
    capture(Path(sys.argv[sys.argv.index('--')+1]))
