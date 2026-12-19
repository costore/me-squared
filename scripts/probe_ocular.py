"""Refracted part IDs. Run only in memory on a disposable copy of a saved candidate."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene


def label(name,colour):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    tree=m.node_tree
    tree.nodes.clear()
    source=tree.nodes.new('ShaderNodeEmission')
    source.inputs[0].default_value=(*colour,1.)
    tree.links.new(source.outputs[0],tree.nodes.new('ShaderNodeOutputMaterial').inputs[0])
    return m


def measure(target):
    s=bpy.context.scene
    scene.device()
    scene.quality(8,0.,False)
    s.cycles.use_adaptive_sampling=False
    s.cycles.max_bounces=9
    s.cycles.transmission_bounces=8
    s.world=bpy.data.worlds.new('Dark field')
    s.world.color=(0.,0.,0.)
    s.view_settings.view_transform='Raw'
    s.view_settings.exposure=0.
    s.view_settings.gamma=1.
    s.render.image_settings.color_depth='8'
    masks={key:label(key,col) for key,col in [
        ('Sclera',(1.,0.,0.)),('Iris',(0.,1.,0.)),('Pupil',(0.,0.,1.)),
        ('Medial canthus',(1.,1.,0.)),('Occluded',(0.,0.,0.))]}
    for obj in s.objects:
        key=obj.name.split('.')[0]
        if obj.type in {'LIGHT','CURVES'} or obj.get('lighting_only'):
            obj.hide_render=True
        elif obj.type=='MESH' and key not in {'Cornea','Lens','Tear line'}:
            obj.data.materials.clear()
            obj.data.materials.append(masks.get(key,masks['Occluded']))
    scene.render(target)


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
