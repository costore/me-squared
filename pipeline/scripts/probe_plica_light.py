"""Apply editable tissue transmission by real contact depth. Register both exposed plicae."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view
import numpy as np
from scripts import plica_light as p,scene,probe_iris_flash as bench,trace_reflection
from scripts.common import digest,read,write
from scripts.build_skin_material import MAIN

SECOND='Portrait • eye L'


def material(side,settings):
    globe=bpy.data.objects['Sclera.'+side]
    tissue=bpy.data.objects['Medial canthus.'+side]
    mat=tissue.data.materials[0]
    nodes=mat.node_tree.nodes
    link=mat.node_tree.links.new
    channel=nodes['Material Output'].inputs['Surface']
    radius=1000.*np.linalg.norm([v.co for v in globe.data.vertices],axis=1)
    if (not globe.parent or globe.parent.name!='Gaze.'+side or np.ptp(radius)>.002
         or not np.allclose(globe.scale,(1.,1.,1.)) or not np.allclose(globe.parent.scale,(1.,1.,1.))
         or channel.links[0].from_node!=nodes['Principled BSDF'] or len(tissue.data.vertices)!=336
         or 'Plica • vascular margin' not in tissue.data.attributes):
        raise ValueError('Unexpected sclera or canthus')
    r=float(np.median(radius))
    if settings is not None:
        width,floor=settings
        if not .04<width<1. or not 0.<=floor<1.:
            raise ValueError('Invalid contact')
        def add(kind,title,x,y):
            a=nodes.new('ShaderNode'+kind)
            a.name=a.label='Plica • '+title
            a.location=(x,y)
            return a
        loc=add('TexCoord','Sphere coordinates',-1150,-525)
        loc.object=globe
        dist=add('VectorMath','From globe centre',-922,-525)
        dist.operation='LENGTH'
        link(loc.outputs['Object'],dist.inputs[0])
        mm=add('Math','Distance in mm',-704,-525)
        mm.operation='MULTIPLY'
        mm.inputs[1].default_value=1000.
        link(dist.outputs['Value'],mm.inputs[0])
        margin=add('MapRange','Tissue weight',-464,-525)
        margin.interpolation_type='SMOOTHSTEP'
        margin.clamp=True
        for socket,value in [('From Min',r-.012),('From Max',r+width),('To Min',floor),('To Max',1.)]:
            margin.inputs[socket].default_value=value
        link(mm.outputs[0],margin.inputs['Value'])
        wet=add('BsdfTransparent','Thin outer margin',-151,-494)
        wet.inputs['Color'].default_value=(1.,.995,.992,1.)
        shader=add('MixShader','Wet fold',335,27)
        link(margin.outputs[0],shader.inputs[0])
        link(wet.outputs[0],shader.inputs[1])
        link(nodes['Principled BSDF'].outputs[0],shader.inputs[2])
        link(shader.outputs[0],channel)
        nodes['Material Output'].location=(578,30)
        mat['Transmission width (mm)']=width
        mat['Thin edge fraction']=floor
    return dict(radius_mm=r,falloff=settings,name=mat.name)


def cameras(s):
    near=s.camera
    if near.name!='Portrait • eye' or near.data.sensor_fit!='HORIZONTAL' or near.data.lens!=110.:
        raise ValueError('Missing eye sensor')
    centers=[np.array(bpy.data.objects['Gaze.'+k].matrix_world.translation) for k in 'RL']
    pose=p.opposite(np.array(near.matrix_world),*centers)
    other=near.copy()
    other.data=near.data.copy()
    other.name=other.data.name=SECOND
    near.users_collection[0].objects.link(other)
    other.matrix_world=Matrix(pose)
    # Focus on the actual second iris, preserving the first iris offset.
    bpy.context.view_layer.update()
    def depth(k,cam):
        q=bpy.data.objects['Iris.'+k]
        test=cam.matrix_world.inverted()@q.matrix_world
        return -float(np.median([float((test@v.co).z) for v in q.data.vertices]))
    other.data.dof.focus_distance=near.data.dof.focus_distance+depth('L',other)-depth('R',near)
    return near,other


def register(s,cam,side,head):
    width,height=p.OPT['sensor'],p.OPT['height']
    o=cam.matrix_world.translation
    orient=cam.matrix_world.to_quaternion()
    scale=36./(width*cam.data.lens)
    wet=bpy.data.objects['Medial canthus.'+side]
    ref=trace_reflection.index(wet,True)
    white=trace_reflection.index(bpy.data.objects['Sclera.'+side],True)
    def project(point):
        uv=world_to_camera_view(s,cam,point)
        return np.array([uv.x*width-.5,(1.-uv.y)*height-.5])
    guide=np.array([project(wet.matrix_world@item.co) for item in wet.data.vertices[14:28]])
    def contact(x,y):
        ray=orient@Vector(((x+.5-width/2)*scale,-(y+.5-height/2)*scale,-1.)).normalized()
        a=white.ray_cast(o,ray)[3]
        b=ref.ray_cast(o,ray)[3]
        if a is None or head.ray_cast(o,ray,a-.00002)[0] is not None:
            return -1
        return int(b is not None and b<a)
    points=[]
    sign=1 if side=='R' else -1
    start=int(np.median(guide[:,0]))
    for y in range(int(guide[:,1].min())-4,int(guide[:,1].max())+6):
        last=None
        for u in range(-36,39,2):
            x=start+u*sign
            stamp=contact(x,y)
            if last==0 and stamp==1:
                if contact(x-5*sign,y)!=0 or contact(x+6*sign,y)!=1:
                    break
                a,b=x-2*sign,x
                for _ in range(5):
                    mid=.5*(a+b)
                    if contact(mid,y)==1:
                        b=mid
                    else:
                        a=mid
                points.append([.5*(a+b),y])
                break
            last=stamp
    if len(points)<32:
        raise ValueError('Insufficient overlap in '+side+' '+str((len(points),guide.tolist())))
    a,b=[round(len(points)*f) for f in p.OPT['core_fraction']]
    v=points[a:b]
    return dict(visible_count=len(points),contact=v,center=np.mean(v,axis=0).tolist(),
              pose=list(map(list,cam.matrix_world)),focus=cam.data.dof.focus_distance,eye=cam.name)


def anatomy(doc):
    plan=read(doc)
    if (digest(bpy.data.filepath)!=plan['input'] or digest(__file__)!=plan['worker']
        or digest(trace_reflection.__file__)!=plan['rays']):
        raise ValueError('Different eye scene')
    s=bpy.context.scene
    s.render.resolution_x,s.render.resolution_y=p.OPT['sensor'],p.OPT['height']
    pairs=cameras(s)
    head=BVHTree.FromObject(bpy.data.objects[MAIN],bpy.context.evaluated_depsgraph_get())
    data={k:register(s,cam,k,head) for k,cam in zip('RL',pairs)}
    print('CONTACT',[(k,v['visible_count'],v['center']) for k,v in data.items()],flush=True)
    write(doc.with_name('contacts.json'),dict(input=digest(doc),views=data))


def state(spec):
    for k in 'RL':
        t=bpy.data.objects['Medial canthus.'+k].active_material.node_tree
        terminal=t.nodes['Material Output'].inputs['Surface'].links[0].from_node
        if spec is None:
            if terminal.name!='Principled BSDF':
                return False
        elif (terminal.name!='Plica • Wet fold' or
             t.nodes['Plica • Sphere coordinates'].object!=bpy.data.objects['Sclera.'+k] or
             abs(t.nodes['Plica • Tissue weight'].inputs['To Min'].default_value-spec[1])>1e-5):
            return False
    return True


def setup(doc):
    data=read(doc)
    params=data['treatment']
    if (digest(bpy.data.filepath)!=data['input'] or digest(__file__)!=data['worker'] or not state(None)):
        raise ValueError('Stale plica state')
    details={k:material(k,params) for k in 'RL'}
    cameras(bpy.context.scene)
    bpy.context.view_layer.update()
    model=doc.with_name('portrait.blend')
    bpy.context.preferences.filepaths.save_version=0
    scene.save(model,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(model),load_ui=False,use_scripts=False)
    bpy.context.view_layer.update()
    if (not state(params) or SECOND not in bpy.context.scene.objects or bpy.data.libraries or
        any(i.source=='FILE' and not i.packed_file for i in bpy.data.images)):
        raise ValueError('Unexpected reopening')
    write(doc.with_name('saved.json'),dict(input=digest(doc),sha=digest(model),details=details))


def capture(doc):
    plan=read(doc)
    s=bpy.context.scene
    if (digest(__file__)!=plan['worker'] or digest(bpy.data.filepath)!=plan['asset']
          or not state(plan['treatment']) or digest(bench.__file__)!=plan['border']):
        raise ValueError('Unregistered capture')
    projection=plan['projection']
    s.camera=bpy.data.objects[projection['eye']]
    bpy.context.view_layer.update()
    if (list(map(list,s.camera.matrix_world))!=projection['pose'] or
       s.camera.data.dof.focus_distance!=projection['focus'] or 'Lens.R' in bpy.context.view_layer.objects):
        raise ValueError('Changed macro camera')
    c=s.cycles
    r=s.render
    r.resolution_x,r.resolution_y=plan['film']
    r.image_settings.file_format='PNG'
    r.image_settings.color_depth='16'
    r.image_settings.color_mode='RGB'
    bench.border(s,plan['box'])
    c.use_adaptive_sampling=c.use_animated_seed=False
    c.samples=plan['samples']
    c.seed=plan['seed']
    c.use_denoising=True
    c.denoiser='OPENIMAGEDENOISE'
    dev=scene.device()
    image=doc.with_name('eye.png')
    temp=doc.with_name('exposure.partial.png')
    tick=time.monotonic()
    scene.render(temp)
    temp.replace(image)
    write(doc.with_name('receipt.json'),dict(input=digest(doc),image=digest(image),device=dev,
            time=time.monotonic()-tick,samples=c.samples,seed=c.seed))


if __name__=='__main__':
    task,doc=sys.argv[sys.argv.index('--')+1:]
    {'anatomy':anatomy,'setup':setup,'capture':capture}[task](Path(doc))
