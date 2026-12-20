"""Reopen the assembled head and change only area lamp powers in the photographic setup."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,render,probe_ambient_portrait as bench
from scripts.publish import TITLES
from scripts.common import read,write,digest


def lamps(photo):
    obj=photo.view_layers[0].objects
    return {q.name:q for q in obj if q.type=='LIGHT' and not q.hide_render and q.name.startswith('Recovered • ')}


def take(doc):
    plan=read(doc)
    if (digest(bpy.data.filepath)!=plan['source'] or digest(__file__)!=plan['worker']
        or digest(bench.__file__)!=plan['meter'] or digest(render.__file__)!=plan['take']):
        raise ValueError('Input changed')
    folder=doc.parent
    current={k:bench.state(bpy.data.scenes[k]) for k in TITLES}
    original=bpy.data.scenes[TITLES[0]]
    s=bpy.data.scenes[TITLES[1]]
    rig=lamps(s)
    level=plan['light']
    if (set(level)!=set(rig) or set(rig)&set(current[TITLES[0]]['lights'])
          or any(current[TITLES[1]][k]!=v for k,v in plan['response'].items())):
        raise ValueError('The lamps are not exclusive to the matched camera')
    before={k:x.data.energy for k,x in rig.items()}
    for name,amount in level.items():
        o=rig[name]
        if (o.data.users!=1 or not .4<=amount<=1.62 or
                abs(o.data.energy-plan['fixtures'][name])>1.e-6):
            raise ValueError('Unregistered lamp power')
        o.data.energy*=amount
    s['Physical lighting study']=plan['name']
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.window.scene=s
    bpy.context.view_layer.update()
    model=folder/'portrait.blend'
    scene.save(model,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(model),load_ui=False,use_scripts=False)
    bpy.context.view_layer.update()
    after={k:x.data.energy for k,x in lamps(bpy.data.scenes[TITLES[1]]).items()}
    if (any(bench.state(bpy.data.scenes[k])!=current[k] for k in TITLES)
        or any(abs(after[k]-v*level[k])>1.e-5*max(1.,abs(v)) for k,v in before.items())
        or any(i.source=='FILE' and not i.packed_file for i in bpy.data.images)):
        raise ValueError('New lighting was not preserved')
    opt=plan['settings']
    with render.shot('reference',opt['size'],opt['spp']) as s:
        c=s.cycles
        c.seed=opt['seed']
        c.use_animated_seed=False
        c.use_adaptive_sampling=True
        c.adaptive_threshold=opt['noise']
        c.adaptive_min_samples=12
        c.use_denoising=True
        c.denoiser='OPENIMAGEDENOISE'
        render.still(s,folder/'matched.png')
        write(folder/'exposure.json',dict(state=bench.state(s),reopened=True,device=c.device,seed=c.seed,
               source=digest(doc),model=digest(model),image=digest(folder/'matched.png'),before=before,
               after=after,meta=digest(folder/'matched.json')))


if __name__=='__main__':
    take(Path(sys.argv[sys.argv.index('--')+1]))
