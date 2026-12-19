"""Measure the source of a bright eyelid rim by independent local Cycles exposures."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.common import read,write,digest,CP
from scripts.eyelid import meniscus


def calibrate(parent):
    cfg=read(parent/'params.json')
    parts=cfg['optical_scene']
    base=parts['meniscus']
    tissue=cfg['material']
    with np.load(CP/'04_surface/view0_level1.npz') as geom:
        pose=geom['v']+np.load(parent/'delta.npy')
    mat=bpy.data.materials['Dermis • physical skin'].node_tree
    mod=mat.nodes.new('ShaderNodeVectorMath')
    mod.name='Test tissue gain'
    mod.operation='SCALE'
    socket=mat.nodes['Skin'].inputs['Base Color']
    mat.links.new(socket.links[0].from_socket,mod.inputs[0])
    mat.links.new(mod.outputs['Vector'],socket)
    def apply(q):
        for material,level in [('Tear film • lid margin',q.get('pass',base['pass_through'])),
                                     ('Tear meniscus',q.get('clearance',cfg['eyes']['tear_clear']))]:
            nodes=bpy.data.materials[material].node_tree.nodes
            n=next(k for k in nodes if k.type=='MATH' and k.operation=='MAXIMUM')
            n.inputs[1].default_value=level
            if material.startswith('Tear film'):
                glass=next(k for k in nodes if k.type=='BSDF_GLASS')
                glass.inputs['Roughness'].default_value=q.get('surface',base['roughness'])
        for side in ['R','L']:
            film=bpy.data.objects['Tear line.film.'+side]
            film.hide_render=not q.get('film',True)
            bpy.data.objects['Tear line.'+side].hide_render=not q.get('volume',True)
            points=meniscus(pose,side,q.get('height',base['height_mm']))[0]
            film.data.vertices.foreach_set('co',np.ascontiguousarray(scene.world(points),'f').ravel())
            film.data.update()
            for name,key in [('Iris.','iris'),('Sclera.','pale')]:
                light=name+side
                nodes=bpy.data.materials[light].node_tree.nodes
                if key=='pale':
                    nodes['Principled BSDF'].inputs['Coat Weight'].default_value=q.get('coat',parts['wetness'])
                if 'Individual tissue tint' in nodes:
                    color=np.asarray(parts['color_gain'][light])*q.get(key,1.)
                    nodes['Individual tissue tint'].inputs[1].default_value=color
        for key in ['roughness','specular','subsurface']:
            mat.nodes[key+' gain'].inputs[1].default_value=tissue[key]*q.get(key,1.)
        mat.nodes['Tangent relief'].inputs['Strength'].default_value=tissue['normal']*q.get('relief',1.)
        mod.inputs['Scale'].default_value=q.get('base',1.)
        bpy.context.view_layer.update()
    return apply


def run(folder):
    doc=folder/'study.json'
    job=read(doc)
    src=Path(bpy.data.filepath)
    if job['scene']!=digest(src):
        raise ValueError('Study scene mismatch')
    action=calibrate(src.parent)
    s=bpy.context.scene
    dev=scene.device()
    opt=job['settings']
    s.cycles.seed=opt['seed']
    s.cycles.samples=opt['probe_samples']
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.image_settings.color_depth='16'
    a,b,c,d=job['box']
    w,h=job['size']
    s.render.border_min_x=a/w
    s.render.border_max_x=c/w
    s.render.border_min_y=1.-d/h
    s.render.border_max_y=1.-b/h
    results=[]
    for i,q in enumerate(opt['steps']):
        target=folder/f'{i:02d}.png'
        log=target.with_suffix('.json')
        if not target.exists():
            action(q)
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            write(log,dict(plan=digest(doc),sha=digest(tmp),step=i,device=dev))
            tmp.replace(target)
        proof=read(log)
        if proof['plan']!=digest(doc) or proof['sha']!=digest(target) or proof['step']!=i:
            raise ValueError('Incorrect lid measurement')
        results.append(proof)
        print('Lids',i,dev,flush=True)
    write(folder/'exposures.json',results)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
