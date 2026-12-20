"""Use the registered 45-degree Cycles view. Edit visibility only in study copies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import read,write,digest
from scripts.render import shot,still,GLASSES
from scripts.probe_neutral import MAIN,POSE


def run(doc,mode):
    data=read(doc)
    if (mode not in data['modes'] or digest(__file__)!=data['script']
             or digest(bpy.data.filepath)!=data['root']):
        raise ValueError('Different registered camera')
    request=data['request']
    head=bpy.data.objects[MAIN]
    key=head.data.shape_keys.key_blocks[POSE]
    key.value=request['pose']
    bpy.context.view_layer.update()
    dest=doc.parent/mode
    dest.mkdir(parents=True,exist_ok=True)
    view=request['view']
    changed=[]
    with shot(view,request['size'],request['samples']) as s:
        s.cycles.seed=request['seed']
        s.cycles.use_animated_seed=False
        s.render.image_settings.color_depth='16'
        s.render.image_settings.color_mode='RGB'
        s.render.use_persistent_data=True
        s.render.filepath='//portrait.png'
        frames=bpy.data.collections[GLASSES]
        if mode=='bare':
            s.view_layers[0].layer_collection.children[GLASSES].exclude=True
            changed=[GLASSES]
        elif mode in ('temple','frame'):
            for part in frames.objects:
                if mode=='temple' and not part.name.startswith(('Temple.','Earpiece.')):
                    continue
                if part.visible_shadow:
                    part.visible_shadow=False
                    changed.append(part.name)
            s['Study only']='Shadow ray visibility suppressed to measure the source of a cheek gradient.'
        if (mode=='temple' and len(changed)!=4) or (mode=='frame' and len(changed)<16):
            raise ValueError('Unrecognised lens collection '+str(changed))
        bpy.context.view_layer.update()
        if list(map(list,s.camera.matrix_world))!=data['matrix'] or not changed:
            raise ValueError('Wrong angle or no optical change')
        bpy.context.preferences.filepaths.save_version=0
        scene.save(dest/'portrait.blend',pack=False)
        out=dest/'portrait.png'
        still(s,out)
        write(dest/'control.json',dict(plan=digest(doc),image=digest(out),source=digest(dest/'portrait.blend'),
                  metadata=digest(out.with_suffix('.json')),changed=changed,pose=key.value))


if __name__=='__main__':
    path,mode=sys.argv[sys.argv.index('--')+1:]
    run(Path(path),mode)
