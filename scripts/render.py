"""Physical Cycles renders. Only switch cameras, object visibility, or diagnostic materials."""
from pathlib import Path
from contextlib import contextmanager
import sys,argparse,time,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts.common import CONFIG,CP,OUT,read,write,REPORT
from scripts import scene,studio
from scripts.publish import TITLES
from scripts.build_skin_material import MAIN

OPT=CONFIG['render']
GROOM='04 • Groom'
GLASSES='05 • Spectacles'


def wire_guide(head):
    # Trace actual polygon edges in the unsmoothed, posed quad mesh. No
    # material Wireframe node, since that would display tessellation edges.
    mesh=head.data
    p=np.empty((len(mesh.vertices),3),np.float32)
    key=mesh.shape_keys.key_blocks['Photo expression']
    key.data.foreach_get('co',p.ravel())
    idx=np.empty((len(mesh.edges),2),np.int32)
    mesh.edges.foreach_get('vertices',idx.ravel())
    curves=bpy.data.hair_curves.new('Quad edges')
    curves.add_curves([2]*len(idx))
    curves.set_types(type='POLY')
    curves.attributes['position'].data.foreach_set('vector',np.ascontiguousarray(p[idx]).ravel())
    r=curves.attributes.new('radius','FLOAT','POINT')
    r.data.foreach_set('value',np.full(idx.size,OPT.get('wire_radius_um',36)*1.e-6,np.float32))
    obj=scene.link('Quad edges',curves)
    curves.materials.append(scene.simple('Graphite',(.013,.019,.021),.8,.04))
    obj.visible_shadow=False
    return obj


@contextmanager
def shot(name,size=None,samples=None):
    """Use the saved scene cameras. An artist's edits and the two independent worlds are retained."""
    start=bpy.context.window.scene
    s=bpy.data.scenes[TITLES[int(name=='reference')]]
    bpy.context.window.scene=s
    layer=bpy.context.view_layer
    scene.device()
    size=size or OPT['long_edge']
    old_samples=s.cycles.samples
    if samples:
        s.cycles.samples=int(samples)
    old_camera=s.camera
    old_size=(s.render.resolution_x,s.render.resolution_y)
    height=old_size[1]
    diagnostic=name in ('clay','wireframe')
    bare=diagnostic or name.startswith('bare_') or name in ('eye','skin')
    which='front' if diagnostic else name.removeprefix('bare_')
    if which!='reference':
        s.camera=bpy.data.objects['Portrait • '+which]
        if which in ('eye','skin'):
            s.camera.data.sensor_fit='HORIZONTAL'
            s.camera.data.sensor_width=36
            s.render.resolution_x=size
            s.render.resolution_y=round(size*.65)
        else:
            s.render.resolution_x=round(size*.8)
            s.render.resolution_y=size
    else:
        s.render.resolution_x=round(size*old_size[0]/height)
        s.render.resolution_y=size
    previous={}
    groups={key:bpy.data.collections[key].hide_render for key in [GLASSES,GROOM]}
    wire=None
    sub=None
    try:
        if bare:
            bpy.data.collections[GLASSES].hide_render=True
        if diagnostic:
            bpy.data.collections[GROOM].hide_render=True
            unlit=scene.simple('Chalk',(.345,.319,.288),.63,.21)
            for c in ['01 • Face','02 • Eyes','03 • Mouth']:
                for o in bpy.data.collections[c].objects:
                    if o.type=='MESH' and o.data.materials:
                        previous[o]=o.data.materials[0]
                        o.data.materials[0]=unlit
            if name=='wireframe':
                head=bpy.data.objects[MAIN]
                sub=head.modifiers[0]
                sub.show_render=False
                wire=wire_guide(head)
        layer.update()
        yield s
    finally:
        if wire is not None:
            data=wire.data
            bpy.data.objects.remove(wire,do_unlink=True)
            bpy.data.hair_curves.remove(data)
        if sub is not None:
            sub.show_render=True
        for obj,mat in previous.items():
            obj.data.materials[0]=mat
        for key,state in groups.items():
            bpy.data.collections[key].hide_render=state
        s.camera=old_camera
        s.render.resolution_x,s.render.resolution_y=old_size
        s.cycles.samples=old_samples
        bpy.context.window.scene=start


def still(s,path):
    start=time.monotonic()
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_name('.'+path.stem+'.partial.png')
    scene.render(partial)
    cam=s.camera
    partial.replace(path)
    write(path.with_suffix('.json'),dict(image=path.name,source=Path(bpy.data.filepath).name,
        scene=s.name,version=s['version'],device=s.cycles.device,samples=s.cycles.samples,
        threshold=s.cycles.adaptive_threshold,seconds=time.monotonic()-start,
        eye=cam.name,lens_mm=cam.data.lens,focus_m=cam.data.dof.focus_distance,dof=cam.data.dof.use_dof,
        position_m=list(cam.location),camera_matrix=[list(row) for row in cam.matrix_world],
        resolution=[s.render.resolution_x,s.render.resolution_y],transform=s.view_settings.view_transform))
    print('Complete',path,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--path',type=Path,default=OUT/'renders')
    parser.add_argument('--size',type=int)
    parser.add_argument('--samples',type=int)
    parser.add_argument('--skip-existing',action='store_true')
    parser.add_argument('views',nargs='+')
    opt=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    for name in opt.views:
        path=opt.path.resolve()/(name+'.png')
        if opt.skip_existing and path.is_file() and path.with_suffix('.json').is_file():
            continue
        with shot(name,opt.size,opt.samples) as s:
            still(s,path)


if __name__=='__main__':
    main()
