"""Measure per-channel angular and tissue transport using shared Cycles samples."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read,write,digest
from scripts.detailed import windows
from scripts import scene
from scripts.plates import border


def capture(folder):
    spec=folder/'bank.json'
    key=digest(spec)
    job=read(spec)
    if digest(bpy.data.filepath)!=job['scene']:
        raise ValueError('Mismatch in base geometry')
    powers=[]
    for i,panel in enumerate(job['old']):
        o=bpy.data.objects['Window bank • %02d'%i]
        e=next(n for n in o.data.materials[0].node_tree.nodes if n.type=='EMISSION')
        if abs(e.inputs['Strength'].default_value-panel['radiance'])>.0001:
            raise ValueError('Old source already refitted')
        e.inputs['Color'].default_value=(1.,1.,1.,1.)
        powers.append(e.inputs['Strength'])
    powers+=windows(dict(panels=job['added'],roughness=job['roughness']))
    tissue=[]
    for name in job['tissue']:
        nodes=bpy.data.materials[name].node_tree.nodes
        slot=next(n for n in nodes if n.type=='VECT_MATH' and n.operation=='SCALE').inputs['Scale']
        tissue.append((slot,slot.default_value))
    device=scene.device()
    s=bpy.context.scene
    r=s.render
    s.cycles.samples=job['opt']['probe_samples']
    s.cycles.seed=job['opt']['seed']
    s.cycles.use_adaptive_sampling=False
    r.resolution_percentage=100
    r.resolution_x,r.resolution_y=job['resolution']
    r.use_border=r.use_crop_to_border=r.use_persistent_data=True
    r.image_settings.file_format='OPEN_EXR'
    r.image_settings.color_depth='16'
    r.image_settings.color_mode='RGB'
    r.image_settings.exr_codec='ZIP'
    left,bottom,right,top=border(*job['resolution'],job['box'])
    r.border_min_x,r.border_min_y=.0,.0
    r.border_max_x,r.border_max_y=right,top
    r.border_min_x,r.border_min_y=left,bottom
    count=len(powers)+len(tissue)+1
    output=[]
    for i in range(count):
        image=folder/('%02d.exr'%i)
        item=image.with_suffix('.json')
        if image.exists() and item.exists() and read(item)==dict(scene=key,index=i,sha=digest(image)):
            output.append(read(item))
            continue
        for k,lamp in enumerate(powers):
            lamp.default_value=job['opt']['level'] if k+1==i else .0
        for k,(socket,value) in enumerate(tissue):
            test=(k+1+len(powers))==i
            socket.default_value=value*(job['opt']['probe_multiplier'] if test else 1.)
        tmp=image.with_suffix('.partial.exr')
        scene.render(tmp)
        tmp.replace(image)
        write(item,dict(scene=key,index=i,sha=digest(image)))
        print('Incident radiance',i,'of',count,flush=True)
        output.append(read(item))
    write(folder/'capture.json',dict(plan=key,device=device,frames=output))


if __name__=='__main__':
    capture(Path(sys.argv[sys.argv.index('--')+1]))
