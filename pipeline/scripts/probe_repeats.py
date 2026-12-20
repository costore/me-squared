"""Fixed path counts and seeds for a controlled Cycles comparison."""
from pathlib import Path
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts import scene


def measure(folder):
    task=folder/'request.json'
    request=read(task)
    if request['scene']!=digest(bpy.data.filepath):
        raise ValueError('Different scene used for the fixed-seed control')
    s=bpy.context.scene
    device=scene.device()
    s.cycles.samples=request['samples']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.image_settings.color_depth='16'
    for number in request['seeds']:
        output=folder/(str(number)+'.png')
        key=output.with_suffix('.json')
        if key.exists() and output.exists():
            data=read(key)
            if data['sha']==digest(output) and data['inputs']==digest(task) and data['device']==device:
                continue
        s.cycles.seed=int(number)
        tmp=output.with_suffix('.partial.png')
        scene.render(tmp)
        tmp.replace(output)
        write(key,dict(inputs=digest(task),sha=digest(output),device=device,
                 seed=s.cycles.seed,samples=s.cycles.samples,
                 resolution=[s.render.resolution_x,s.render.resolution_y],lens_mm=s.camera.data.lens,
                 camera=[list(line) for line in s.camera.matrix_world]))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
