"""Solve for the directions actually seen via oblique frames, including grazing paths."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.common import read,write,digest,CP
from scripts.probe_glass import Optic,index,reflect,refract,transmit,paths,EPS,MAIN
from scripts.studio_paths import eye_samples,exposed
from scripts.photography import apply
from scripts.publish import TITLES


def reflections(origin,ray,lens,cap,skin,wire):
    """Resolve reflection rays outside the cone of frontal studio lamps as well."""
    first=lens.hit(origin,ray)
    if not first or wire.ray_cast(origin,ray,first[2])[0] is not None:
        return
    if skin.ray_cast(origin,ray,max(.0,first[2]-EPS))[0] is not None:
        return
    p,n,_=first
    front=reflect(ray,n)
    if front.y>=-.18 and skin.ray_cast(p+EPS*front,front,.24)[0] is None:
        yield 0,p,front,abs(n.dot(ray))
    inside=refract(ray,n,1./1.475)
    if inside:
        q=lens.hit(p+EPS*inside,inside,.009)
        if q is not None:
            v=reflect(inside,q[1])
            back=transmit(lens,q[0],v,1.475)
            if back and back[1].y>=-.18 and skin.ray_cast(back[0]+EPS*back[1],back[1],.24)[0] is None:
                yield 1,*back,abs(q[1].dot(inside))
    for kind,p,d,cosine in paths(origin,ray,lens,cap,skin,wire):
        if kind==2 or skin.ray_cast(p+EPS*d,d,.24)[0] is None:
            yield kind,p,d,cosine


def trace(dst,request):
    opt=request['options']
    apply(request['profile'])
    bpy.context.view_layer.update()
    skin=index(bpy.data.objects[MAIN],True)
    rows=[]
    for k,eye in enumerate(read(CP/'06_features/fit.json')['eyes']):
        side=eye['side']
        lens=Optic(bpy.data.objects['Lens.'+side])
        wire=index(bpy.data.objects['Eyewire.'+side])
        cap=Optic(bpy.data.objects['Cornea.'+side])
        for j,view in enumerate(opt['views']):
            if view=='eye' and side!='R':
                continue
            name='Camera • reference' if view=='matched' else 'Portrait • '+view.removeprefix('bare_')
            camera=bpy.data.objects[name]
            origin=camera.matrix_world.translation
            bare=view.startswith('bare_') or view=='eye'
            for u,v,ray in eye_samples(camera,eye,dict(opt,lens_field=opt['field']),not bare):
                hits=exposed(origin,ray,cap,skin) if bare else reflections(origin,ray,lens,cap,skin,wire)
                for kind,p,d,cosine in hits:
                    rows.append([j,k,kind,u,v,*p,*d])
            print(side,view,len(rows),flush=True)
    file=dst/'angles.npy'
    data=np.asarray(rows,'f').reshape(-1,11)
    np.save(file,data)
    write(dst/'rays.json',dict(spec=digest(dst/'request.json'),paths=digest(file),shape=list(data.shape)))


def render(dst,request):
    from scripts.render import shot,still
    opt=request['options']
    s=bpy.context.scene
    reference=bpy.data.scenes[TITLES[1]].world
    before=list(reference.node_tree.nodes['Room orientation'].inputs['Rotation'].default_value)
    apply(request['profile'])
    after=list(reference.node_tree.nodes['Room orientation'].inputs['Rotation'].default_value)
    if before!=after or not np.allclose(after,request['unchanged']):
        raise RuntimeError('The capture world changed')
    bpy.context.preferences.filepaths.save_version=0
    model=dst/'portrait.blend'
    if not model.exists() or not (dst/'model.json').exists():
        scene.save(model)
        write(dst/'model.json',dict(source=request['scene'],sha=digest(model),profile=request['profile'],unchanged=after))
    # These nodes are temporary and are never saved in the calibrated studio.
    layer=s.view_layers[0]
    if len(layer.lightgroups) or s.use_nodes:
        raise ValueError('Expected a clean studio')
    layer.lightgroups.add(name='Room')
    s.world.lightgroup='Room'
    layer.update_render_passes()
    layer.update()
    s.use_nodes=True
    s.render.use_compositing=True
    tree=s.node_tree
    tree.nodes.clear()
    data=tree.nodes.new('CompositorNodeRLayers')
    combined=tree.nodes.new('CompositorNodeComposite')
    tree.links.new(data.outputs['Image'],combined.inputs['Image'])
    out=tree.nodes.new('CompositorNodeOutputFile')
    out.base_path=str(dst)
    out.format.file_format='OPEN_EXR'
    out.format.color_depth='16'
    out.format.color_mode='RGB'
    tree.links.new(data.outputs['Combined_Room'],out.inputs[0])
    with np.load(CP/'feedback'/request['version']/'optics.npz') as frame:
        rims=frame['rims'][:,:,[0,2,1]]*[1.,-1.,1.]
    for view in opt['check']:
        path=dst/(view+'.png')
        raw=path.with_suffix('.exr')
        meta=path.with_suffix('.json')
        if path.is_file() and raw.is_file() and meta.is_file() and read(meta).get('environment')==digest(raw):
            continue
        with shot(view,opt['size'],opt['samples']) as active:
            r=active.render
            cam=active.camera
            w,h=r.resolution_x,r.resolution_y
            mat=np.asarray(cam.matrix_world)
            a=(rims*.001-mat[:3,3])@mat[:3,:3]
            xy=a[:,:,:2]*[1.,-1.]*(h*cam.data.lens/36.)/-a[:,:,2:]+[w*.5-.5,h*.5-.5]
            x,y=xy.reshape(-1,2).T
            m=round(h*opt['padding'])
            box=[max(0,int(min(x))-m),max(0,int(min(y))-m),min(w,int(max(x))+m),min(h,int(max(y))+m)]
            r.use_border=True
            r.use_crop_to_border=False
            r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=box[0]/w,box[2]/w,1.-box[3]/h,1.-box[1]/h
            active.cycles.seed=opt['seed']
            active.cycles.use_adaptive_sampling=False
            active.cycles.use_animated_seed=False
            out.file_slots[0].path=view+'_'
            still(active,path)
            (dst/(view+'_%04d.exr'%s.frame_current)).replace(raw)
            write(meta,dict(read(meta),box=box,environment=digest(raw),combined=digest(path)))
    write(dst/'scene.json',dict(profile=request['profile'],version=request['version'],spec=digest(dst/'request.json'),
                  sha=digest(model),views={v:digest(dst/(v+'.json')) for v in opt['check']}))


if __name__=='__main__':
    dest=Path(sys.argv[sys.argv.index('--')+1])
    job=read(dest/'request.json')
    if digest(bpy.data.filepath)!=job['scene'] or bpy.context.scene['version']!=job['version']:
        raise ValueError('Different source portrait')
    (trace if job['mode']=='trace' else render)(dest,job)
