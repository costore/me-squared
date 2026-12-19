"""Identically seeded finite differences on the registered Blender surface."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.build_skin_material import MAIN
from scripts.common import read,write,digest


def run(folder):
    spec=read(folder/'experiments.json')
    if spec['source']!=digest(bpy.data.filepath):
        raise ValueError('Scene changed during measurement')
    opt=spec['settings']
    device=scene.device()
    s=bpy.context.scene
    s.render.resolution_percentage=opt['percentage']
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='ZIP'
    s.cycles.samples=opt['probe_samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=opt['denoise']
    s.render.use_persistent_data=True
    tree=bpy.data.objects[MAIN].data.materials[0].node_tree
    nodes=tree.nodes
    b=nodes['Skin']
    socket={k:nodes[k+' gain'].inputs[1] for k in ('roughness','specular','subsurface')}
    socket['tangent']=nodes['Tangent relief'].inputs['Strength']
    socket['pores']=nodes['Pore strength'].inputs[1]
    socket['coat']=b.inputs['Coat Weight']
    b.inputs['Coat Roughness'].default_value=opt['coat_roughness']
    b.inputs['Coat IOR'].default_value=opt['coat_ior']
    tree.links.new(b.inputs['Normal'].links[0].from_socket,b.inputs['Coat Normal'])
    baseline={key:value.default_value for key,value in socket.items()}
    started=time.monotonic()
    for row in spec['probes']:
        name=row['name']
        path=folder/(name+'.exr')
        report=folder/(name+'.json')
        if path.exists() and report.exists() and read(report)['sha']==digest(path):
            continue
        if (time.monotonic()-started)/60.>opt['budget_minutes']:
            raise RuntimeError('Material response budget exhausted')
        for key,target in socket.items():
            amount=row['coefficient'] if row['channel']==key else 0.
            target.default_value=baseline[key]+amount
        t=time.monotonic()
        tmp=folder/(name+'.part.exr')
        scene.render(tmp)
        tmp.replace(path)
        write(report,dict(device=device,parameter=row,seconds=time.monotonic()-t,
                values={key:target.default_value for key,target in socket.items()},sha=digest(path)))
    write(folder/'complete.json',dict(source=spec['source'],count=len(spec['probes']),baseline=baseline))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
