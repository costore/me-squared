"""Paired material conditions on the registered camera in a temporary Blender process."""
import sys,bpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest,CP
from scripts import scene
from scripts.build_skin_material import MAIN


def measure(folder):
    file=folder/'probe.json'
    header=read(file)
    normal=CP/header['normal']
    if digest(normal)!=header['asset'] or digest(bpy.data.filepath)!=header['source']:
        raise RuntimeError('Probe geometry or texture is stale')
    s=bpy.context.scene
    device=scene.device()
    s.cycles.samples=header['samples']
    s.cycles.use_adaptive_sampling=False
    s.render.resolution_percentage=header['resolution']
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.image_settings.color_depth='16'
    a,b,c,d=header['bounds']
    w,h=header['wh']
    s.render.border_min_x=max(0.,(a-11)/w)
    s.render.border_max_x=min(1.,(c+11)/w)
    s.render.border_min_y=max(0.,1.-(d+11)/h)
    s.render.border_max_y=min(1.,1.-(b-11)/h)
    m=bpy.data.objects[MAIN].data.materials[0]
    nodes=m.node_tree.nodes
    tex=nodes['micro_normal']
    previous=tex.image
    alternative=bpy.data.images.load(str(normal))
    alternative.colorspace_settings.name='Non-Color'
    rough=nodes['roughness gain'].inputs[1]
    micro=nodes['Detail + pores'].inputs[0]
    pore=nodes['Pore strength'].inputs[1]
    original=[x.default_value for x in [rough,micro,pore]]
    outputs={}
    for step in header['steps']:
        s.cycles.seed=step['seed']
        target=folder/step['path']
        if not target.exists():
            if step['reference']:
                tex.image=previous
                rough.default_value,micro.default_value,pore.default_value=original
            else:
                t=step['settings']
                tex.image=alternative
                rough.default_value=t['rough']*original[0]
                micro.default_value=t['micro']
                pore.default_value=t['pore']*original[2]
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            tmp.replace(target)
        outputs[target.name]=digest(target)
        print('Patch exposure',len(outputs),len(header['steps']),flush=True)
    write(folder/'status.json',dict(source=digest(file),device=device,outputs=outputs))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
