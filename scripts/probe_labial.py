"""Calibrated optical perturbations, sampled only at the opposed inner lips."""
import sys
from pathlib import Path
import bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts.scene import device,render
from scripts.plates import border


def set_probe(path):
    graph=bpy.data.materials['Dermis • physical skin'].node_tree
    link=graph.links.new
    tree=graph.nodes
    mask=tree.new('ShaderNodeTexImage')
    mask.image=bpy.data.images.load(str(path))
    mask.image.colorspace_settings.name='Non-Color'
    link(tree['Portrait UV'].outputs['UV'],mask.inputs['Vector'])
    cut=tree.new('ShaderNodeSeparateColor')
    link(mask.outputs['Color'],cut.inputs['Color'])
    sources=[tree['Skin'].inputs['Base Color'],tree['subsurface gain'].inputs[0],tree['roughness gain'].inputs[0]]
    nodes=[]
    for dest in sources:
        factor=tree.new('ShaderNodeMixRGB')
        factor.blend_type='MULTIPLY'
        link(dest.links[0].from_socket,factor.inputs[1])
        link(factor.outputs[0],dest)
        nodes.append(factor)
    def run(row):
        i,r,g,b,ss,rough,_=row
        for factor,value in zip(nodes,[(r,g,b),(ss,)*3,(rough,)*3],strict=True):
            factor.inputs[2].default_value=(*[1.+v for v in value],1.)
            link(cut.outputs[int(i)],factor.inputs[0])
        graph.update_tag()
    return run


def measure(folder):
    request=folder/'input.json'
    plan=read(request)
    if digest(bpy.data.filepath)!=plan['sha']:
        raise ValueError('Expected a different fitted camera')
    dev=device()
    s=bpy.context.scene
    r=s.render
    opt=plan['options']
    k=opt['zoom']
    r.resolution_x,r.resolution_y=np.multiply(plan['dimensions'],k).tolist()
    r.resolution_percentage=100
    r.use_border=True
    r.use_crop_to_border=True
    a,b,c,d=border(r.resolution_x,r.resolution_y,np.multiply(plan['crop'],k))
    r.border_min_x,r.border_min_y=0.,0.
    r.border_max_x,r.border_max_y=c,d
    r.border_min_x,r.border_min_y=a,b
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    s.cycles.seed=opt['seed']
    s.cycles.samples=opt['probe_samples']
    s.cycles.use_adaptive_sampling=False
    apply=set_probe(folder/'labial.png')
    hashes=[]
    for i,row in enumerate([[0.,0.,0.,0.,0.,0.,0.]]+opt['controls']):
        target=folder/('%02d.png'%i)
        meta=target.with_suffix('.json')
        if not (meta.is_file() and target.is_file() and read(meta)['sha']==digest(target)
                and read(meta)['request']==digest(request)):
            apply(row)
            path=target.with_suffix('.partial.png')
            render(path)
            path.replace(target)
            write(meta,dict(sha=digest(target),request=digest(request),control=row,device=dev))
        hashes.append(digest(target))
        print('Band',i,flush=True)
    write(folder/'finished.json',dict(samples=hashes,request=digest(request)))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
