"""Cut a real Cycles border using the 4K portrait camera. Project all lens vertices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from bpy_extras.object_utils import world_to_camera_view
from scripts import scene,plates,diffuser_nodes,studio
from scripts.common import digest,read,write


def hull(s,o):
    cam=s.camera
    graph=bpy.context.evaluated_depsgraph_get()
    w,h=s.render.resolution_x,s.render.resolution_y
    proj=cam.calc_matrix_camera(graph,x=w,y=h,scale_x=1.,scale_y=1.)
    change=np.asarray(proj@cam.matrix_world.normalized().inverted()@o.matrix_world)
    points=np.empty(len(o.data.vertices)*3,'f')
    o.data.vertices.foreach_get('co',points)
    P=points.reshape(-1,3)@change[:,:3].T+change[:,3]
    xy=P[:,:2]/P[:,3,None]
    points=(xy*[.5,-.5]+.5)*[w,h]
    check=world_to_camera_view(s,cam,o.matrix_world@o.data.vertices[0].co)
    if np.linalg.norm(points[0]-[check.x*w,(1.-check.y)*h])>.02 or P[:,3].min()<0:
        raise ValueError('Projection disagreement')
    theta=np.arange(120)*np.pi/60.
    ids=np.argmax(points@np.array([np.cos(theta),np.sin(theta)]),axis=0)
    return points[ids].tolist()


def adjust(s,trial,params):
    lights={o.name.removeprefix('Portrait • '):o for o in bpy.data.collections[studio.LIGHTS].objects
            if o.type=='LIGHT' and not o.hide_render}
    if (set(lights)!=set(params['lights']) or any(not o.visible_glossy for o in lights.values())
            or not s.camera.data.dof.use_dof or any(not i.packed_file and i.source=='FILE' for i in bpy.data.images)):
        raise ValueError('Different studio')
    for lamp,spec in trial['lamps'].items():
        diffuser_nodes.install(lights[lamp],spec)
    for lamp in trial['disable']:
        lights[lamp].visible_glossy=False
    s['Diffusion setting']=trial['name']
    s['Diagnostic reflection mask']=','.join(trial['disable'])
    if s['Diagnostic reflection mask']:
        s['Study only']='Direct glossy lamp visibility disabled to isolate optical contributions.'
    return lights


def run(doc):
    trial=read(doc)
    folder=doc.parent
    source=folder.parents[1]/'protocol.json'
    parent=read(source)
    spec=trial['settings']
    if (trial['source']!=digest(source) or parent['portrait']!=digest(bpy.data.filepath)
        or digest(__file__)!=parent['code'] or digest(diffuser_nodes.__file__)!=parent['lamp']):
        raise ValueError('Unverified lamp source')
    s=bpy.context.scene
    adjust(s,trial,parent['config'])
    r=s.render
    r.resolution_x=w=spec['width']
    r.resolution_y=h=spec['height']
    r.resolution_percentage=100
    box=[0,0,w,h]
    if trial['stage']!='review':
        box=np.rint(np.array(parent['config']['bounds'])*[w,h,w,h]).astype(int).tolist()
        r.use_border=r.use_crop_to_border=True
        r.border_min_x,r.border_min_y,r.border_max_x,r.border_max_y=plates.border(w,h,box)
    else:
        r.use_border=r.use_crop_to_border=False
    s.cycles.samples=spec['samples']
    s.cycles.seed=spec['seed']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=True
    bpy.context.view_layer.update()
    geometry={k:hull(s,bpy.data.objects[k]) for k in ('Lens.R','Lens.L','Iris.R','Iris.L')}
    device=scene.device()
    bpy.context.preferences.filepaths.save_version=0
    r.filepath='//portrait.png'
    scene.save(folder/'portrait.blend',pack=False)
    dest=folder/'portrait.partial.png'
    scene.render(dest)
    dest.replace(folder/'portrait.png')
    write(folder/'receipt.json',dict(source=digest(doc),model=digest(folder/'portrait.blend'),
             image=digest(folder/'portrait.png'),geometry=geometry,device=device,
             settings=spec,box=box))
    print('Measured',trial['name'],device,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
