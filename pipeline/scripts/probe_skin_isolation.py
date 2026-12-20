"""Run matched counterfactuals in a throw-away copy. The saved model stays untouched."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.common import read,write,digest


def controller(opt):
    glasses=bpy.data.collections[opt['optics']]
    hair=next(o for o in bpy.context.scene.objects if o.type=='CURVES' and o.get('region')=='brows')
    if glasses.hide_render or hair.hide_render:
        raise ValueError('Expected the fitted camera state')
    nodes=bpy.data.materials['Dermis • physical skin'].node_tree
    n=nodes.nodes
    b=n['Skin']
    mix=n['Detail + pores']
    output=next(z for z in n if z.type=='OUTPUT_MATERIAL' and z.is_active_output)
    switches=[]
    def switch(key,socket,value):
        source=socket.links[0].from_socket
        def handle(step):
            for wire in list(socket.links):
                nodes.links.remove(wire)
            if step.get(key,True):
                nodes.links.new(source,socket)
            else:
                socket.default_value=value
        switches.append(handle)
    switch('body',b.inputs['Base Color'],(.32,.16,.096,1.))
    switch('specular',b.inputs['Specular IOR Level'],0.)
    switch('coat',b.inputs['Coat Weight'],0.)
    switch('tangent',mix.inputs[1],(.5,.5,1.,1.))
    switch('micro',mix.inputs[2],(.5,.5,1.,1.))
    switch('pores',n['Pore relief'].inputs['Strength'],0.)
    height=n['Signed surface height'].inputs['Scale']
    scale=height.default_value
    source=output.inputs['Surface'].links[0].from_socket
    pure=n.new('ShaderNodeEmission')
    nodes.links.new(b.inputs['Base Color'].links[0].from_socket,pure.inputs['Color'])
    def apply(step):
        for f in switches:
            f(step)
        height.default_value=scale if step.get('height',True) else 0.
        hair.hide_render=not step.get('brows',True)
        glasses.hide_render=step.get('bare',False)
        nodes.links.new(pure.outputs[0] if step.get('emission') else source,output.inputs['Surface'])
        nodes.update_tag()
        bpy.context.view_layer.update()
        return dict(active=step,visible_brows=not hair.hide_render,visible_optics=not glasses.hide_render,
                  displacement_m=height.default_value)
    return apply


def run(dst):
    doc=dst/'plan.json'
    spec=read(doc)
    opt=spec['settings']
    s=bpy.context.scene
    r=s.render
    if (digest(bpy.data.filepath)!=spec['model'] or spec['resolution']!=[r.resolution_x,r.resolution_y]
        or r.resolution_percentage!=100 or s.camera.name!='Camera • reference'):
        raise ValueError('Different camera or portrait')
    device=scene.device()
    edit=controller(opt)
    s.cycles.samples=opt['samples']
    s.cycles.seed=opt['seed']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    r.image_settings.color_depth='16'
    r.use_persistent_data=True
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=spec['border']
    rows=[]
    for i,step in enumerate(spec['trials']):
        path=dst/f'{i:03d}.png'
        stats=path.with_suffix('.json')
        if not path.is_file():
            rec=edit(step)
            temp=path.with_suffix('.partial.png')
            scene.render(temp)
            write(stats,dict(plan=digest(doc),number=i,device=device,sha=digest(temp),measured=rec,
                      lens=s.camera.data.lens,position=[list(v) for v in s.camera.matrix_world]))
            temp.replace(path)
        row=read(stats)
        if row['plan']!=digest(doc) or row['sha']!=digest(path) or row['measured']['active']!=step:
            raise ValueError('Changed skin measurement')
        rows.append(row)
        print('Skin',i,step['name'],device,flush=True)
    write(dst/'series.json',rows)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]).resolve())
