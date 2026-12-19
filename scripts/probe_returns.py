"""Cy­cles pass for angular response through spectacle interfaces, cornea and eyelashes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import CP,read


def probe(destination):
    scene.device()
    s=bpy.context.scene
    scene.quality(14,0.,False)
    s.cycles.max_bounces=11
    s.cycles.transmission_bounces=10
    s.cycles.use_adaptive_sampling=False
    s.cycles.sample_clamp_indirect=0.
    s.render.use_persistent_data=True
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='32'
    s.render.image_settings.exr_codec='ZIP'
    w,h=s.render.resolution_x,s.render.resolution_y
    eyes=[e['observed'] for e in read(CP/'06_features/fit.json')['eyes']]
    sx,sy=[read(CP/'03_relief/fit.json')['cameras'][0][x] for x in ('width','height')]
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.border_min_x=max(.0,min((x-1.2*r)/sx for x,y,r in eyes))
    s.render.border_max_x=min(1.,max((x+1.2*r)/sx for x,y,r in eyes))
    s.render.border_min_y=max(.0,1.-max((y+1.2*r)/sy for x,y,r in eyes))
    s.render.border_max_y=min(1.,1.-min((y-1.2*r)/sy for x,y,r in eyes))
    mirror=bpy.data.materials.new('Ideal specular probe')
    mirror.use_nodes=True
    tree=mirror.node_tree
    tree.nodes.clear()
    glossy=tree.nodes.new('ShaderNodeBsdfAnisotropic')
    glossy.inputs['Roughness'].default_value=.00002
    glossy.inputs['Color'].default_value=(1.,1.,1.,1.)
    tree.links.new(glossy.outputs[0],tree.nodes.new('ShaderNodeOutputMaterial').inputs[0])
    black=bpy.data.materials.new('Absorber')
    black.use_nodes=True
    tree=black.node_tree
    tree.nodes.clear()
    absorber=tree.nodes.new('ShaderNodeEmission')
    absorber.inputs[1].default_value=0.
    tree.links.new(absorber.outputs[0],tree.nodes.new('ShaderNodeOutputMaterial').inputs[0])
    for obj in s.objects:
        if obj.type=='LIGHT' or obj.get('lighting_only'):
            obj.hide_render=True
        elif obj.name.startswith('Lens.'):
            n=obj.data.materials[0].node_tree.nodes
            n['AR reflectance'].inputs[1].default_value=.0
            n['Clear polymer'].inputs['Color'].default_value=(1.,1.,1.,1.)
        elif obj.type in ('MESH','CURVES'):
            obj.data.materials.clear()
            obj.data.materials.append(mirror if obj.name.startswith('Cornea.') else black)
    world=bpy.data.worlds.new('Angular calibration')
    world.use_nodes=True
    s.world=world
    world.cycles.sampling_method='NONE'
    tree=world.node_tree
    tree.nodes.clear()
    source=tree.nodes.new('ShaderNodeBackground')
    tree.links.new(source.outputs[0],tree.nodes.new('ShaderNodeOutputWorld').inputs[0])
    source.inputs['Color'].default_value=(1.,1.,1.,1.)
    scene.render(destination/'mask.exr')
    xyz=tree.nodes.new('ShaderNodeTexCoord')
    remap=tree.nodes.new('ShaderNodeVectorMath')
    remap.operation='MULTIPLY_ADD'
    remap.inputs[1].default_value=(.5,)*3
    remap.inputs[2].default_value=(.5,)*3
    tree.links.new(xyz.outputs['Generated'],remap.inputs[0])
    tree.links.new(remap.outputs[0],source.inputs[0])
    scene.render(destination/'directions.exr')


if __name__=='__main__':
    probe(Path(sys.argv[sys.argv.index('--')+1]).resolve())
