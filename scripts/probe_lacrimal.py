"""Actual Cycles exposures after refitting the medial plica and vascular pigmentation."""
from pathlib import Path
import sys,bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest,CP
from scripts.build_eyes import caruncle
from scripts import scene,canthal,duct


def rebuild(vertices,params,folder):
    folder.mkdir(exist_ok=True)
    for i,side in enumerate('RL'):
        original=bpy.data.objects['Medial canthus.'+side]
        old=original.data
        material=old.materials[0]
        bpy.data.objects.remove(original,do_unlink=True)
        if not old.users:
            bpy.data.meshes.remove(old)
        if not material.users:
            bpy.data.materials.remove(material)
        new=caruncle(vertices,i)
        tree=new.data.materials[0].node_tree
        tree.nodes['Principled BSDF'].inputs['Subsurface Scale'].default_value=.00067
    bpy.context.view_layer.update()
    canthal.install(params['canthal'],folder)
    duct.install(params['lake'],folder)
    bpy.context.view_layer.update()


def run(folder):
    doc=folder/'plan.json'
    spec=read(doc)
    parent=Path(bpy.data.filepath)
    if digest(parent)!=spec['scene']:
        raise ValueError('A different eye was used for the coverage test')
    with np.load(CP/'04_surface/view0_level1.npz') as data:
        pose=data['v']+np.load(parent.parent/'delta.npy')
    dev=scene.device()
    s=bpy.context.scene
    s.cycles.samples=spec['samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.seed=spec['seed']
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.use_persistent_data=True
    s.render.resolution_percentage=spec['percent']
    s.render.image_settings.color_depth='16'
    r=s.render
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=spec['window']
    all_rows=[]
    for i,opt in enumerate(spec['trials']):
        target=folder/f'{i:02d}.png'
        src=target.with_suffix('.json')
        tissue=folder/target.stem
        if not target.is_file():
            if opt is not None:
                rebuild(pose,opt,tissue)
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            row=dict(sha=digest(tmp),device=dev,request=digest(doc),trial=i,
                        contact=digest(tissue/'lake.json') if opt else None)
            write(src,row)
            tmp.replace(target)
        ent=read(src)
        if (ent['sha']!=digest(target) or ent['trial']!=i or ent['request']!=digest(doc)
                or (opt and digest(tissue/'lake.json')!=ent['contact'])):
            raise ValueError('Unverified plica exposure')
        all_rows.append(ent)
        print('Medial tissue',i,len(spec['trials']),dev,flush=True)
    write(folder/'series.json',all_rows)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
