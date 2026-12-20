"""Disposable rendered exposure controls and first-surface IDs behind the spectacle lens."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import read,write,digest
from scripts.build_skin_material import MAIN


def masks(s):
    from scripts.probe_mapping import emitter,lens
    s.world=bpy.data.worlds.new('Unlit ID field')
    s.world.color=(0.,0.,0.)
    s.view_settings.view_transform='Raw'
    s.view_settings.gamma=1.
    s.view_settings.exposure=0.
    s.cycles.use_denoising=False
    s.cycles.blur_glossy=0.
    groups={}
    hairs=[]
    for obj in s.objects:
        if obj.type=='LIGHT':
            obj.hide_render=True
            continue
        name=obj.name.split('.')[0]
        if obj.type=='CURVES':
            if not obj.hide_render:
                hairs.append(obj)
            rgb=[0.,0.,0.]
        elif obj.name==MAIN:
            rgb=[1.,0.,0.]
        elif name in ('Sclera','Iris','Pupil','Cornea','Medial canthus'):
            rgb=[0.,1.,0.]
        elif name=='Tear line':
            rgb=[0.,0.,1.]
        else:
            rgb=[0.,0.,0.]
        for slot in obj.material_slots:
            m=slot.material
            if m is None or m in groups or not m.use_nodes:
                continue
            groups[m]=rgb
            if name=='Lens':
                lens(m)
            elif any(n.type=='OUTPUT_MATERIAL' for n in m.node_tree.nodes):
                emitter(m).default_value=(*rgb,1.)
    def apply(i):
        for obj in hairs:
            obj.hide_render=i==0
        return dict(hair=i>0)
    return apply


def illumination(s,opt):
    hair=next(o for o in s.objects if o.type=='CURVES' and o.get('region')=='lashes')
    nodes=bpy.data.materials['Dermis • physical skin'].node_tree
    skin=nodes.nodes['Skin']
    def branch(socket):
        prev=socket.links[0].from_socket
        ctrl=nodes.nodes.new('ShaderNodeVectorMath')
        ctrl.operation='SCALE'
        nodes.links.new(prev,ctrl.inputs[0])
        nodes.links.new(ctrl.outputs['Vector'],socket)
        return ctrl.inputs['Scale']
    tint=branch(skin.inputs['Base Color'])
    scalar={k:nodes.nodes[key+' gain'].inputs[1] for k,key in
               [('scatter','subsurface'),('surface','roughness'),('reflection','specular')]}
    source={k:n.default_value for k,n in scalar.items()}
    def apply(i):
        row=opt['steps'][i]
        for side in 'RL':
            bpy.data.objects['Tear line.film.'+side].hide_render=not row.get('waves',True)
            bpy.data.objects['Tear line.'+side].hide_render=not row.get('wets',True)
        hair.hide_render=not row.get('lashes',True)
        tint.default_value=row.get('body',1.)
        for k,socket in scalar.items():
            socket.default_value=source[k]*row.get(k,1.)
        return row
    return apply


def run(path):
    cfg=read(path/'plan.json')
    s=bpy.context.scene
    if digest(bpy.data.filepath)!=cfg['sha'] or cfg['size']!=[s.render.resolution_x,s.render.resolution_y]:
        raise ValueError('Changed physical scene')
    opt=cfg['options']
    dev=scene.device()
    r=s.render
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=cfg['limits']
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    s.cycles.seed=opt['seed']
    s.cycles.samples=opt['samples']
    if cfg['study']=='masks':
        apply=masks(s)
    elif cfg['study']=='light':
        apply=illumination(s,opt)
    elif cfg['study']=='registered':
        from scripts.labial_light import install
        def apply(i):
            if i:
                install(path/f'shader_{i:02d}',opt['steps'][i])
            return dict(slot=i)
    else:
        raise ValueError('Unknown lid exposure')
    rows=[]
    for i in range(len(opt.get('steps',[0,1]))):
        file=path/f'{i:02d}.png'
        log=file.with_suffix('.json')
        if not file.exists():
            variation=apply(i)
            bpy.context.view_layer.update()
            tmp=file.with_suffix('.partial.png')
            scene.render(tmp)
            write(log,dict(source=digest(path/'plan.json'),sha=digest(tmp),device=dev,index=i,control=variation))
            tmp.replace(file)
        rows.append(read(log))
    write(path/'results.json',rows)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
