"""Apply orthogonal perturbations around the current texture-driven Cycles surface."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts.common import read,write,digest
from scripts import scene
from scripts.build_skin_material import MAIN


def controls(mat):
    tree=mat.node_tree
    nodes=tree.nodes
    b=nodes['Skin']
    d=nodes.new('ShaderNodeVectorMath')
    d.operation='MULTIPLY'
    d.name='Intensity trial'
    socket=b.inputs['Base Color']
    tree.links.new(socket.links[0].from_socket,d.inputs[0])
    tree.links.new(d.outputs[0],socket)
    handles=[d.inputs[1]]
    for target in [b.inputs['Roughness'],b.inputs['Specular IOR Level'],
                   b.inputs['Subsurface Weight'],nodes['Tangent relief'].inputs['Strength'],
                   b.inputs['Coat Weight']]:
        source=target.links[0].from_socket
        n=nodes.new('ShaderNodeMath')
        n.operation='MULTIPLY'
        n.use_clamp=True
        n.label='Sensitivity trial'
        tree.links.new(source,n.inputs[0])
        tree.links.new(n.outputs[0],target)
        handles.append(n.inputs[1])
    return handles


def apply(handles,row):
    if row.shape!=(8,) or not np.isfinite(row).all() or np.any(row<=0):
        raise ValueError('Invalid sensitivity experiment')
    handles[0].default_value=tuple(row[:3])
    for control,value in zip(handles[1:],row[3:]):
        control.default_value=value


def measure(folder):
    spec=read(folder/'schedule.json')
    if spec['scene']!=digest(bpy.data.filepath):
        raise ValueError('Incorrect scene for spatial derivatives')
    opt=spec['options']
    device=scene.device()
    s=bpy.context.scene
    s.cycles.samples=opt['probe_samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=True
    s.render.resolution_percentage=opt['percent']
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='ZIP'
    s.render.use_persistent_data=True
    h=controls(bpy.data.objects[MAIN].data.materials[0])
    records=[]
    for i,row in enumerate(spec['ratios']):
        path=folder/('%02d.exr'%i)
        report=path.with_suffix('.json')
        if report.exists() and path.exists() and digest(path)==read(report)['sha']:
            records.append(read(report))
            continue
        apply(h,np.asarray(row))
        t=time.monotonic()
        tmp=path.with_suffix('.partial.exr')
        scene.render(tmp)
        tmp.replace(path)
        records.append(dict(device=device,factors=row,elapsed_s=time.monotonic()-t,sha=digest(path)))
        write(report,records[-1])
        print('Material measurement',i+1,'of',len(spec['ratios']),flush=True)
    write(folder/'complete.json',dict(settings=digest(folder/'schedule.json'),count=len(records)))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
