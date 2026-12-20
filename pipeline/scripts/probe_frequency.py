"""Native high magnification Cycles ray crops at the calibrated lens. Diagnostics only."""
import bpy
import numpy as np
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import CP,read,write,digest
from scripts.build_skin_material import MAIN
from scripts.frequency import projection,controls
from scripts.plates import border
from scripts import scene


def controls_for_material(material):
    nodes=material.node_tree.nodes
    links=material.node_tree.links
    skin=nodes['Skin']
    sliders={}
    def multiplier(name,socket):
        if socket.is_linked:
            source=socket.links[0].from_socket
            gain=nodes.new('ShaderNodeMath')
            gain.operation='MULTIPLY'
            links.new(source,gain.inputs[0])
            links.new(gain.outputs[0],socket)
            socket=gain.inputs[1]
            socket.default_value=1.
        sliders.setdefault(name,[]).append((socket,socket.default_value))
    def crossfade(name,socket,base):
        source=socket.links[0].from_socket
        mix=nodes.new('ShaderNodeMixRGB')
        mix.blend_type='MIX'
        mix.inputs[0].default_value=1.
        mix.inputs[1].default_value=base
        links.new(source,mix.inputs[2])
        links.new(mix.outputs[0],socket)
        sliders.setdefault(name,[]).append((mix.inputs[0],1.))
    crossfade('pigment',skin.inputs['Base Color'],(.404,.217,.146,1.))
    crossfade('bake',nodes['Detail + pores'].inputs[1],(.5,.5,1.,1.))
    multiplier('bake',nodes['Signed surface height'].inputs['Scale'])
    multiplier('tangent',nodes['Tangent relief'].inputs['Strength'])
    multiplier('micro',nodes['Detail + pores'].inputs[0])
    multiplier('pore',nodes['Pore strength'].inputs[1])
    multiplier('rough',nodes['roughness gain'].inputs[1])
    multiplier('warp',nodes['Irregular spacing'].inputs['Scale'])
    multiplier('disturb',nodes['Direction noise'].inputs['Scale'])
    multiplier('grain',nodes['Irregular base'].inputs[0])
    multiplier('frequency',nodes['Pore pits'].inputs['Scale'])
    def set_values(item):
        for name,data in sliders.items():
            for socket,start in data:
                socket.default_value=start*item.get(name,1.)
        material.update_tag()
    return set_values


def expose(folder):
    request=folder/'job.json'
    input=read(request)
    if input['sha']!=digest(bpy.data.filepath):
        raise ValueError('Lighting or skin changed since request')
    s=bpy.context.scene
    device=scene.device()
    opt=input['opt']
    display=controls_for_material(bpy.data.objects[MAIN].data.materials[0])
    s.cycles.samples=opt['probe_samples']
    s.cycles.seed=opt['seed']
    s.cycles.use_adaptive_sampling=False
    r=s.render
    r.use_border=True
    r.use_crop_to_border=True
    r.use_persistent_data=True
    r.resolution_percentage=100
    r.image_settings.color_depth='16'
    r.image_settings.color_mode='RGB'
    status={}
    for key,box in input['patch'].items():
        w,h,crop=projection(input['size'],box,opt['zoom'])
        r.resolution_x=w
        r.resolution_y=h
        left,bottom,right,top=border(w,h,crop)
        r.border_min_x,r.border_min_y=0.,0.
        r.border_max_x,r.border_max_y=right,top
        r.border_min_x,r.border_min_y=left,bottom
        for n,condition in enumerate(controls(opt)):
            target=folder/('%s_%02d.png'%(key,n))
            cert=target.with_suffix('.json')
            proof=dict(request=digest(request),patch=key,view=condition)
            if not (target.is_file() and cert.is_file() and read(cert)['proof']==proof and
                   read(cert)['digest']==digest(target)):
                display(condition)
                temp=target.with_suffix('.partial.png')
                start=time.monotonic()
                scene.render(temp)
                temp.replace(target)
                write(cert,dict(proof=proof,seconds=time.monotonic()-start,digest=digest(target),device=device))
            status[target.name]=read(cert)
            print(key,condition['name'],status[target.name]['seconds'],flush=True)
    write(folder/'finished.json',dict(job=digest(request),regions=status))


if __name__=='__main__':
    expose(Path(sys.argv[sys.argv.index('--')+1]))
