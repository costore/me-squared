"""Capture registered static pose panels from a validated Blender file."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read,digest,write
from scripts.probe_neutral import MAIN,POSE,OPT
from scripts.render import shot,still


def expose(folder,labels):
    folder.mkdir(parents=True,exist_ok=True)
    raw=digest(bpy.data.filepath)
    proof=read(folder.parent/'basis.json')
    head=bpy.data.objects[MAIN]
    key=head.data.shape_keys.key_blocks[POSE]
    for task in labels:
        role,view=task.split('-',1)
        source=proof['source' if role=='old' else 'export']
        if role not in ('old','photo','rest') or raw!=source:
            raise ValueError('Wrong portrait for static pose control')
        value=float(role!='rest')
        is_eye=view=='eye'
        size=OPT['eye_size' if is_eye else 'size']
        samples=OPT['eye_samples' if is_eye else 'samples']
        request=dict(input=source,pose=value,role=role,view=view,seed=OPT['seed'],size=size,samples=samples)
        file=folder/(task+'.png')
        receipt=file.with_suffix('.json')
        if file.is_file() and receipt.is_file() and 'proof' in read(receipt):
            if read(receipt)['proof']!=dict(request,sha=digest(file)):
                raise ValueError('Invalid static pose evidence')
            continue
        key.value=value
        bpy.context.view_layer.update()
        with shot(view,size,samples) as scene:
            scene.cycles.use_animated_seed=False
            scene.cycles.seed=OPT['seed']
            scene.render.image_settings.color_depth='16'
            scene.render.image_settings.color_mode='RGB'
            scene.render.use_persistent_data=True
            still(scene,file)
        write(receipt,dict(read(receipt),proof=dict(request,sha=digest(file))))


if __name__=='__main__':
    work,*labels=sys.argv[sys.argv.index('--')+1:]
    expose(Path(work),labels)
