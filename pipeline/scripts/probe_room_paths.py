"""Form directional samples from the oblique camera and the actual five optical surfaces."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import bpy
from scripts.common import read,write,digest,CP
from scripts.probe_turn import reflections
from scripts.studio_paths import eye_samples
from scripts.probe_glass import index,Optic,MAIN


def run(folder):
    task=read(folder/'tracing.json')
    if task['source']!=digest(bpy.data.filepath) or task['geometry']!=digest(CP/'06_features/fit.json'):
        raise ValueError('Unexpected shot or eye')
    bpy.context.view_layer.update()
    sc=bpy.context.scene
    camera=sc.camera
    origin=camera.matrix_world.translation
    skin=index(bpy.data.objects[MAIN],True)
    opt=task['config']['projection']
    sky=sc.world.node_tree.nodes
    angles=list(sky['Room orientation'].inputs['Rotation'].default_value)
    light=sky['Poly Haven • CC0'].image
    if not light.packed_file:
        raise ValueError('Unknown room')
    import hashlib
    hdri=task['sky']
    if (hashlib.sha256(light.packed_file.data).hexdigest()!=hdri['sha']
         or not np.isclose(sky['Environment intensity'].inputs['Scale'].default_value,hdri['strength'],rtol=.0001)):
        raise ValueError('Expected the calibrated photographic environment')
    data=[]
    sides=[]
    for j,entry in enumerate(read(CP/'06_features/fit.json')['eyes']):
        side=entry['side']
        sides.append(side)
        surface=Optic(bpy.data.objects['Lens.'+side])
        front=Optic(bpy.data.objects['Cornea.'+side])
        wire=index(bpy.data.objects['Eyewire.'+side])
        for u,v,ray in eye_samples(camera,entry,opt,True):
            for kind,pos,d,incidence in reflections(origin,ray,surface,front,skin,wire):
                data.append([j,kind,u,v,*pos,*d])
        print(side,len(data),'optical paths',flush=True)
    array=np.array(data,dtype='f')
    temp=folder/'rays.partial.npy'
    np.save(temp,array,allow_pickle=False)
    temp.replace(folder/'rays.npy')
    write(folder/'geometry.json',dict(angles=angles,axes=sides,origin=list(origin),count=len(array),
              inputs=digest(folder/'tracing.json'),paths=digest(folder/'rays.npy')))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
