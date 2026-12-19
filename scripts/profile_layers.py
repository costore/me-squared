"""Isolate relief, pigmentation and cast shadows on hidden profile surfaces."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import write,read,digest


def band(rgb,rows,columns,spacing):
    lo,hi=rows
    x,r=columns
    if not (0<=lo-spacing<lo<hi<=hi+spacing<=len(rgb) and 0<=x<r<=rgb.shape[1]):
        raise ValueError('Trough or reference band falls outside the image')
    above,mid,below=[rgb[lo+s:hi+s,x:r].astype('d').mean() for s in [-spacing,0,spacing]]
    return dict(above=above,center=mid,below=below,trough=(above+below)/2.-mid)


def bounds(side,w,h):
    if side not in ('left90','right90'):
        raise ValueError('Expected a profile camera')
    x,r=round(.135*w),round(.715*w)
    if side=='right90':
        x,r=w-r,w-x
    return [x,round(.369*h),r,round(.743*h)]


def measure(folder):
    import bpy
    from scripts import scene
    from scripts.build_skin_material import MAIN
    from scripts.publish import TITLES
    from scripts.probe_mapping import emitter
    src=Path(bpy.data.filepath)
    plan=read(folder/'plan.json')
    if digest(src)!=plan['model']:
        raise ValueError('Changed profile source')
    if TITLES[0] not in bpy.data.scenes:
        from scripts.publish import groups,layout
        from scripts.photography import apply
        groups(bpy.data.objects[MAIN])
        layout()
        apply(plan['light'])
    s=bpy.data.scenes[TITLES[0]]
    bpy.context.window.scene=s
    dev=scene.device()
    head=bpy.data.objects[MAIN]
    for ob in s.objects:
        if ob!=head and ob.type not in ('LIGHT','CAMERA','EMPTY'):
            ob.hide_render=True
    r=s.render
    w,h=plan['size']
    r.resolution_x=w
    r.resolution_y=h
    r.resolution_percentage=100
    r.use_border=True
    r.use_crop_to_border=False
    r.use_persistent_data=True
    r.use_compositing=False
    r.use_sequencer=False
    r.image_settings.file_format='OPEN_EXR'
    r.image_settings.color_mode='RGB'
    r.image_settings.color_depth='32'
    r.image_settings.exr_codec='ZIP'
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=False
    s.cycles.seed=plan['seed']
    material=head.data.materials[0]
    tree=material.node_tree
    n=tree.nodes
    link=tree.links.new
    target=next(o for o in n if o.type=='OUTPUT_MATERIAL' and o.is_active_output)
    src=n['Skin'].inputs['Base Color'].links[0].from_socket
    rgb=emitter(material)
    emission=target.inputs['Surface'].links[0].from_socket
    geo=n.new('ShaderNodeNewGeometry')
    normal=n['Skin'].inputs['Normal'].links[0].from_socket
    diffuse=n.new('ShaderNodeBsdfDiffuse')
    diffuse.inputs[0].default_value=(.41,.41,.41,1.)
    outputs={'base':src,'uv':n['Portrait UV'].outputs['UV'],'normal':geo.outputs['Normal'],
             'combined':normal,'position':geo.outputs['Position']}
    results=[]
    for side in plan['cameras']:
        camera=bpy.data.objects['Portrait • '+side]
        s.camera=camera
        camera.data.dof.use_dof=False
        x,y,right,bottom=bounds(side,w,h)
        r.border_min_x=x/w
        r.border_max_x=right/w
        r.border_min_y=1.-bottom/h
        r.border_max_y=1.-y/h
        bpy.context.view_layer.update()
        for key in plan['layers']:
            file=folder/(side+'_'+key+'.exr')
            stamp=file.with_suffix('.json')
            if file.is_file() and stamp.is_file() and read(stamp)['sha']==digest(file):
                results.append(read(stamp))
                continue
            if key=='lambert':
                link(diffuse.outputs[0],target.inputs['Surface'])
            else:
                link(emission,target.inputs['Surface'])
                link(outputs[key],rgb)
            s.cycles.samples=plan['diffuse'] if key=='lambert' else plan['samples']
            tmp=file.with_suffix('.partial.exr')
            scene.render(tmp)
            tmp.replace(file)
            item=dict(sha=digest(file),side=side,device=dev,layer=key,box=[x,y,right,bottom],
                      camera_matrix=[list(row) for row in camera.matrix_world],lens=camera.data.lens)
            write(stamp,item)
            results.append(item)
    write(folder/'layers.json',dict(source=digest(folder/'plan.json'),items=results))


def capture(file,folder,options=None):
    from scripts.runtime import blender
    plan=dict(model=digest(file),size=[1024,1280],seed=343675,cameras=['left90','right90'],
              layers=['base','uv','normal','combined','position','lambert'],samples=6,diffuse=39)
    if options:
        plan.update(options)
    path=folder/'plan.json'
    if path.exists() and read(path)!=plan:
        raise ValueError('Another profile measurement exists')
    write(path,plan)
    if not (folder/'layers.json').exists():
        blender('profile-layers','profile_layers',folder,file=file,log=folder/'cycles.log')
    doc=read(folder/'layers.json')
    if doc['source']!=digest(path) or len(doc['items'])!=len(plan['layers'])*len(plan['cameras']):
        raise ValueError('Incomplete profile isolation')
    for m in doc['items']:
        if m['sha']!=digest(folder/(m['side']+'_'+m['layer']+'.exr')):
            raise ValueError('Changed profile layer')
    return doc


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
