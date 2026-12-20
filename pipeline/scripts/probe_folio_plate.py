"""Render saved cameras only. Read evaluated optics even when this was not the active scene."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,plates
from scripts.common import read,write,digest


def activate(request):
    row=request['proof']
    s=bpy.data.scenes[request['scene']]
    if (digest(bpy.data.filepath)!=request['source'] or digest(__file__)!=request['worker']
        or digest(plates.__file__)!=request['plates'] or digest(scene.__file__)!=request['runtime']
        or bpy.data.libraries or any(im.source=='FILE' and not im.packed_file for im in bpy.data.images)
        or s['Shot']!=request['view'] or s.camera.name!=row['camera'] or s.use_nodes or s.render.use_border
        or s.render.engine!='CYCLES' or s.render.film_transparent or not s.cycles.use_denoising
        or s.cycles.use_animated_seed):
        raise ValueError('Not a sealed portrait scene')
    bpy.context.window.scene=s
    layer=s.view_layers[0]
    layer.update()
    graph=layer.depsgraph
    graph.update()
    cam=s.camera.evaluated_get(graph)
    lens=cam.data
    dof=lens.dof
    v=s.view_settings
    lights={q.name:q for q in layer.objects if q.type=='LIGHT' and not q.hide_render}
    rig={k:dict(energy=o.data.energy,colour=list(o.data.color),
          pose=list(map(list,o.evaluated_get(graph).matrix_world))) for k,o in lights.items()}
    r=s.render
    c=s.cycles
    measured=dict(matrix=list(map(list,cam.matrix_world)),lens=lens.lens,aperture=dof.aperture_fstop,
             focus=dof.focus_distance,dof=dof.use_dof,sensor=[lens.sensor_fit,lens.sensor_width,lens.sensor_height],
             lights=rig,world=s.world.name,frame=[r.resolution_x,r.resolution_y],
             response=[v.view_transform,v.look,v.exposure,v.gamma],
             glasses=not layer.layer_collection.children['05 • Spectacles'].exclude,
             samples=c.samples,threshold=c.adaptive_threshold,seed=c.seed)
    changed=[k for k,val in measured.items() if row[k]!=val]
    if changed or r.resolution_percentage!=100 or r.image_settings.color_depth!='16':
        raise ValueError('Changed sensor or lighting in '+s.name+' '+str(changed))
    if request['kind']=='preview':
        r.resolution_x,r.resolution_y=request['frame']
        c.samples=request['samples']
        c.seed=request['seed']
        c.use_adaptive_sampling=True
        c.adaptive_min_samples=min(12,c.samples//3)
        c.adaptive_threshold=request['threshold']
    if ([r.resolution_x,r.resolution_y]!=request['frame'] or c.samples!=request['samples']
        or c.seed!=request['seed'] or abs(c.adaptive_threshold-request['threshold'])>.000001):
        raise ValueError('Unexpected actual settings')
    device=scene.device()
    print(s.name,'at',request['frame'],cam.name,device,'spp',c.samples,flush=True)
    return s


def shoot(folder,indices):
    manifest=read(folder/'manifest.json')
    request=manifest['request']
    s=activate(request)
    r=s.render
    w,h=request['frame']
    jobs=plates.layout(w,h,request['maximum'],request['margin'])
    if jobs!=manifest['tiles']:
        raise ValueError('Changed film segmentation')
    r.use_persistent_data=True
    for i in indices:
        job=jobs[i]
        image=folder/f'{i:03d}.png'
        settings=dict(**request,tile=job)
        if plates.fresh(image,settings):
            continue
        r.use_border=r.use_crop_to_border=len(jobs)>1
        if r.use_border:
            a,b,c,d=plates.border(w,h,job['box'])
            r.border_min_x,r.border_min_y=0.,0.
            r.border_max_x,r.border_max_y=c,d
            r.border_min_x,r.border_min_y=a,b
        temp=image.with_suffix('.partial.png')
        start=time.monotonic()
        scene.render(temp)
        a,b,c,d=job['box']
        with temp.open('rb') as stream:
            stream.seek(16)
            check=tuple(int.from_bytes(stream.read(n),'big') for n in (4,4,1,1))
        if check!=(c-a,d-b,16,2):
            raise ValueError('Unexpected tile dimensions or bit depth '+str(check))
        temp.replace(image)
        write(image.with_suffix('.json'),dict(request=settings,device=s.cycles.device,sha256=digest(image),
             seconds=time.monotonic()-start,engine='Cycles',blender=bpy.app.version_string))
        print('Confirmed',request['view'],i,'of',len(jobs),flush=True)


if __name__=='__main__':
    root,*targets=sys.argv[sys.argv.index('--')+1:]
    shoot(Path(root),list(map(int,targets)))
