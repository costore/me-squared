"""Measure real barn-door incidence and grouped fill with fixed physical reflection cards."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import read,write,digest


def render(folder):
    spec=folder/'lights.json'
    entry=read(spec)
    if digest(bpy.data.filepath)!=entry['scene']:
        raise ValueError('Wrong lighting scene')
    opt=entry['settings']
    s=bpy.context.scene
    dev=scene.device()
    s.cycles.seed=opt['seed']
    s.cycles.use_adaptive_sampling=False
    s.cycles.samples=opt['probe_samples']
    s.cycles.use_denoising=True
    s.render.use_persistent_data=True
    s.render.resolution_percentage=opt['percent']
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='ZIP'
    lamps=entry['original']
    source={i:bpy.data.objects['Recovered • %02d'%i] for i,l in enumerate(lamps) if l['position'] is not None}
    world=s.world.node_tree.nodes['Ambient'].inputs[1]
    probe=scene.area('Beam',(0.,-.61,.50),(0,-.095,0.),.015,0.)
    probe.visible_transmission=False
    steps=[([],None)]+[(g,None) for g in entry['blocks']]+[([],e) for e in entry['emitters']]
    records=[]
    for k,(active,experiment) in enumerate(steps):
        target=folder/('%02d.exr'%k)
        report=target.with_suffix('.json')
        if not (report.exists() and target.exists() and read(report)['sha']==digest(target)
                   and read(report)['spec']==digest(spec)):
            world.default_value=0.
            for i,light in enumerate(lamps):
                if light['position'] is not None:
                    source[i].hide_render=i not in active
                elif i in active:
                    world.default_value=light['energy']
            probe.data.energy=0.
            if experiment:
                probe.location=experiment['position']
                scene.point_at(probe,experiment['target'])
                probe.data.energy=experiment['energy']
                probe.data.size=experiment['diameter']
                probe.data.spread=experiment['spread']
            tmp=target.with_suffix('.partial.exr')
            scene.render(tmp)
            tmp.replace(target)
            write(report,dict(spec=digest(spec),sha=digest(target),device=dev))
        records.append(read(report))
        print('Light response',k+1,len(steps),flush=True)
    write(folder/'results.json',dict(spec=digest(spec),measurements=records))


if __name__=='__main__':
    render(Path(sys.argv[sys.argv.index('--')+1]))
