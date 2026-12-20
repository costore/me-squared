"""Test the measured luminaires in a complete Cycles portrait, leaving the face unchanged."""
from pathlib import Path
import sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts import scene


def sweep(folder):
    request=folder/'bracket.json'
    record=read(request)
    if record['scene']!=digest(bpy.data.filepath):
        raise ValueError('Mismatched oblique source')
    dev=scene.device()
    s=bpy.context.scene
    opt=record['cfg']
    s.cycles.samples=opt['samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.seed=opt['seed']
    s.render.use_persistent_data=True
    s.render.image_settings.color_depth='16'
    s.render.resolution_percentage=opt['control_resolution_percent']
    ambient=s.world.node_tree.nodes['Ambient']
    originals=[o for o in bpy.data.objects if o.type=='LIGHT' and o.name.startswith('Recovered • ')]
    trial=[]
    steps=[]
    for i,lights in enumerate(record['steps']):
        target=folder/f'{i:02d}.png'
        doc=target.with_suffix('.json')
        if not target.exists():
            for light in trial:
                bpy.data.objects.remove(light,do_unlink=True)
            trial=[]
            if i:
                for item in originals:
                    item.hide_render=True
                ambient.inputs[1].default_value=0.
                for j,q in enumerate(lights):
                    if q['position'] is None:
                        ambient.inputs[0].default_value=(*q['color'],1.)
                        ambient.inputs[1].default_value=q['energy']
                    else:
                        lamp=scene.area(f'Measure • {j:02d}',q['position'],q['target'],q['diameter'],q['energy'],q['color'])
                        lamp.visible_transmission=record['show']
                        if q.get('spread'):
                            lamp.data.spread=q['spread']
                        trial.append(lamp)
                bpy.context.view_layer.update()
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            write(doc,dict(image=digest(tmp),job=digest(request),index=i,device=dev))
            tmp.replace(target)
        row=read(doc)
        if row['image']!=digest(target) or row['job']!=digest(request) or row['index']!=i:
            raise ValueError('Wrong physical exposure')
        steps.append(row)
        print('Oblique test',i,len(record['steps']),flush=True)
    write(folder/'captured.json',steps)


if __name__=='__main__':
    sweep(Path(sys.argv[sys.argv.index('--')+1]))
