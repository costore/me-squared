"""Controlled interface ablations and physical strip-source exposures in Cycles."""
from pathlib import Path
import sys,bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts import scene


def isolate():
    glass=bpy.data.materials['AR • optical polymer'].node_tree
    layer=next(n for n in glass.nodes if n.bl_idname=='ShaderNodeBsdfAnisotropic')
    light=layer.inputs['Color']
    if light.links:
        raise ValueError('Unknown lens film')
    rgb=np.array(light.default_value)
    face=glass.nodes.new('ShaderNodeNewGeometry')
    mix=glass.nodes.new('ShaderNodeMixRGB')
    glass.links.new(face.outputs['Backfacing'],mix.inputs[0])
    glass.links.new(mix.outputs[0],light)
    cap=bpy.data.materials['Cornea • 1.376'].node_tree
    specular=next(t for t in cap.nodes if t.type=='BSDF_GLASS')
    slot=specular.outputs[0].links[0].to_socket
    # Refraction only approximates the transmitted part of the Glass closure.
    trans=cap.nodes.new('ShaderNodeBsdfRefraction')
    for key in ('IOR','Roughness'):
        trans.inputs[key].default_value=specular.inputs[key].default_value
    fresnel=cap.nodes.new('ShaderNodeFresnel')
    fresnel.inputs['IOR'].default_value=trans.inputs['IOR'].default_value
    gain=cap.nodes.new('ShaderNodeMath')
    gain.operation='SUBTRACT'
    gain.inputs[0].default_value=1.
    cap.links.new(fresnel.outputs[0],gain.inputs[1])
    cap.links.new(gain.outputs[0],trans.inputs['Color'])
    bank=[o for o in bpy.data.objects if o.get('measured_lens_reflection')]
    colors={}
    for part in ('Iris','Sclera'):
        for side in 'RL':
            nodes=bpy.data.materials[part+'.'+side].node_tree.nodes
            socket=nodes['Individual tissue tint'].inputs[1]
            colors[part,side]=(socket,np.array(socket.default_value))
    def update(d):
        for j,key in enumerate(('front','back'),1):
            mix.inputs[j].default_value=(*list(rgb[:3]*d.get(key,1.)),1.)
        cap.links.new((specular if d.get('cornea',1) else trans).outputs[0],slot)
        for obj in bank:
            obj.hide_render=not d.get('bank',1)
        for (part,side),(s,orig) in colors.items():
            s.default_value=orig*d.get(part.lower(),[1.,1.])['RL'.index(side)]
        bpy.context.view_layer.update()
    return update


def run(dst):
    doc=dst/'plan.json'
    spec=read(doc)
    if digest(bpy.data.filepath)!=spec['scene']:
        raise ValueError('Unknown camera source')
    dev=scene.device()
    sc=bpy.context.scene
    render=sc.render
    sc.cycles.use_adaptive_sampling=False
    sc.cycles.seed=spec['seed']
    sc.cycles.samples=spec['samples']
    render.use_persistent_data=True
    render.use_border=True
    render.use_crop_to_border=False
    render.image_settings.color_depth='16'
    render.border_min_x,render.border_max_x,render.border_min_y,render.border_max_y=spec['border']
    if spec.get('control'):
        if spec['steps']!=[{}]:
            raise ValueError('A control cannot apply any treatment')
        action=lambda d:None
    elif spec.get('emitters'):
        from scripts.ocular_strips import controls
        action=controls(spec['emitters'],spec.get('bank'))
    else:
        action=isolate()
    rows=[]
    for i,step in enumerate(spec['steps']):
        png=dst/f'{i:03d}.png'
        proof=png.with_suffix('.json')
        if not png.is_file():
            action(step)
            tmp=png.with_suffix('.partial.png')
            scene.render(tmp)
            write(proof,dict(sha=digest(tmp),plan=digest(doc),index=i,device=dev))
            tmp.replace(png)
        row=read(proof)
        if row['sha']!=digest(png) or row['plan']!=digest(doc) or row['index']!=i:
            raise ValueError('Stale strip exposure')
        rows.append(row)
        print('Path measurement',i,dev,flush=True)
    write(dst/'records.json',rows)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
