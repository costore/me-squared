"""Radiance differential with respect to camera-basis angles of the Cycles skin normal."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.build_skin_material import MAIN
from scripts.common import read,write,digest


def controls(mat):
    tree=mat.node_tree
    shader=tree.nodes['Skin']
    wire=shader.inputs['Normal'].links[0].from_socket
    add=tree.nodes.new('ShaderNodeVectorMath')
    add.operation='ADD'
    norm=tree.nodes.new('ShaderNodeVectorMath')
    norm.operation='NORMALIZE'
    tree.links.new(wire,add.inputs[0])
    tree.links.new(add.outputs[0],norm.inputs[0])
    for key in ['Normal','Coat Normal']:
        tree.links.new(norm.outputs[0],shader.inputs[key])
    return add.inputs[1]


def render(folder):
    plan=folder/'angles.json'
    info=read(plan)
    if info['scene']!=digest(bpy.data.filepath):
        raise ValueError('A different portrait was loaded for surface response')
    opt=info['options']
    device=scene.device()
    s=bpy.context.scene
    s.cycles.samples=opt['probe_samples']
    s.cycles.seed=opt['seed']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=True
    s.render.resolution_percentage=opt['percent']
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.exr_codec='ZIP'
    s.render.use_persistent_data=True
    handle=controls(bpy.data.objects[MAIN].data.materials[0])
    axes=np.array(s.camera.matrix_world.to_3x3(),float)*[1.,-1.,-1.]
    if not np.allclose(axes.T@axes,np.eye(3),atol=1.e-5):
        raise ValueError('Non-rigid camera matrix')
    records=[]
    for i,v in enumerate(info['perturbations']):
        file=folder/('%02d.exr'%i)
        receipt=file.with_suffix('.json')
        if not (receipt.is_file() and file.is_file() and read(receipt)['sha']==digest(file)
                          and read(receipt)['plan']==digest(plan)):
            handle.default_value=tuple(axes@np.array(v))
            tmp=file.with_suffix('.partial.exr')
            scene.render(tmp)
            tmp.replace(file)
            write(receipt,dict(sha=digest(file),device=device,plan=digest(plan)))
        records.append(read(receipt))
        print('Skin normal differential',i+1,'/',len(info['perturbations']),flush=True)
    write(folder/'complete.json',dict(axes=axes,entries=records,plan=digest(plan)))


if __name__=='__main__':
    render(Path(sys.argv[sys.argv.index('--')+1]))
