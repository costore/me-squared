"""Trial only physical off-camera apertures, dielectric response and tissue multipliers."""
import sys
from pathlib import Path
import bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene
from scripts.common import read,write,digest
from scripts.detailed import windows
from scripts.fibre_optics import coating


def test(folder):
    request=folder/'test.json'
    job=read(request)
    if job['scene']!=digest(bpy.data.filepath):
        raise ValueError('Inconsistent paired exposure')
    device=scene.device()
    s=bpy.context.scene
    s.cycles.samples=job['settings']['probe_samples']
    s.cycles.seed=job['settings']['seed']
    s.cycles.use_adaptive_sampling=False
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.use_persistent_data=True
    s.render.image_settings.color_depth='16'
    a,b,c,d=job['box']
    w,h=job['wh']
    s.render.border_min_x=max(0.,(a-12.)/w)
    s.render.border_max_x=min(1.,(c+12.)/w)
    s.render.border_min_y=max(0.,1.-(d+12.)/h)
    s.render.border_max_y=min(1.,1.-(b-12.)/h)
    slots={}
    for name in job['steps'][1]['tissue']:
        color=bpy.data.materials[name].node_tree.nodes['Individual tissue tint'].inputs[1]
        slots[name]=(color,np.array(color.default_value))
    records=[]
    for i,state in enumerate(job['steps']):
        destination=folder/('%02d.png'%i)
        if not destination.exists():
            if i:
                for obj in list(bpy.context.scene.objects):
                    if obj.get('measured_lens_reflection'):
                        bpy.data.objects.remove(obj,do_unlink=True)
                windows(state['used'])
                coating(state['surface'])
                for name,(socket,base) in slots.items():
                    socket.default_value=base*np.asarray(state['tissue'][name])
                bpy.context.view_layer.update()
            tmp=destination.with_suffix('.partial.png')
            scene.render(tmp)
            tmp.replace(destination)
        records.append(digest(destination))
        print('Dielectric test',i,flush=True)
    write(folder/'status.json',dict(plan=digest(request),images=records,device=device))


if __name__=='__main__':
    test(Path(sys.argv[sys.argv.index('--')+1]))
