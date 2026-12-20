"""Append just the measured optical collection, in original Blender coordinates."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from scripts import scene,accessory as ac
from scripts.common import read,write,digest
from scripts.spectacle_contacts import inspect
from scripts.probe_mount import world_mesh


def append(path):
    with bpy.data.libraries.load(str(path),link=False) as (catalog,incoming):
        if ac.OPT['group'] not in catalog.collections:
            raise ValueError('Missing accessory')
        incoming.collections=[ac.OPT['group']]
    group=incoming.collections[0]
    # Blender retains a transient, zero-ID library record until the first save.
    for library in list(bpy.data.libraries):
        if not library.users_id and Path(library.filepath).resolve()==Path(path).resolve():
            bpy.data.libraries.remove(library)
    if len(group.all_objects)!=23:
        raise ValueError('Changed frame group')
    return group


def visible(group):
    s=bpy.context.scene
    for a in bpy.context.screen.areas:
        if a.type=='VIEW_3D':
            v=a.spaces.active
            v.clip_start=.001
            v.clip_end=30
            v.region_3d.view_perspective='CAMERA'
            v.region_3d.view_camera_zoom=12
            v.region_3d.view_distance=.21
            v.region_3d.view_location=s.camera.location+s.camera.matrix_world.to_quaternion()@Vector((0.,0.,-.34))
            v.overlay.show_overlays=False
            v.shading.type='SOLID'
            v.shading.light='STUDIO'
            v.shading.color_type='MATERIAL'
            v.shading.show_cavity=True
    for obj in list(group.all_objects):
        obj.hide_select=False
        obj.select_set(False)
    bpy.context.view_layer.objects.active=group.objects['Bridge']


def product(scene_file,options,table):
    s=scene.reset()
    s.name='237 • Spectacles'
    group=append(scene_file)
    s.collection.children.link(group)
    group.hide_select=group.hide_render=group.hide_viewport=False
    s.render.resolution_x=options['width']
    s.render.resolution_y=options['height']
    s.render.image_settings.color_depth='16'
    s.render.filepath='//spectacles.png'
    s.unit_settings.length_unit='MILLIMETERS'
    s.view_settings.view_transform='AgX'
    s.view_settings.look='AgX - Medium High Contrast'
    scene.environment(options['ambient'],options['tint'])
    # The table and camera live outside the collection, so Append brings in only the frame.
    stage='Studio • display only'
    cam=scene.link('Oblique',bpy.data.cameras.new('Product'),stage)
    s.camera=cam
    cam.location=options['origin']
    scene.point_at(cam,options['aim'])
    cam.data.lens=options['mm']
    cam.data.sensor_width=options['sensor']
    cam.data.clip_start=.004
    cam.data.clip_end=50
    cam.data.passepartout_alpha=1.
    for name,pos,a,b,w,color in options['lights']:
        light=scene.area(name,pos,options['aim'],a,w,color,stage)
        light.data.shape='RECTANGLE'
        light.data.size_y=b
    bpy.context.view_layer.update()
    world=[o.matrix_world@v.co for o in group.all_objects for v in o.data.vertices]
    ax,ay,mm=table['plane_mm']
    floor=lambda x,y: ax*x+ay*y+(mm-.00025)*.001
    mat=scene.simple('Blue-grey matt',options['table_rgb'],.67,.24)
    mesh=bpy.data.meshes.new('Continuous plane')
    mesh.from_pydata([(x,y,floor(x,y)) for x,y in [(-2,-2),(2,-2),(2,2),(-2,2)]],[],[(0,1,2,3)])
    mesh.materials.append(mat)
    scene.link('Tabletop',mesh,stage)
    bpy.context.view_layer.update()
    # Fit all real vertices, including the earpieces and both pins. Keep camera
    # direction and perspective fixed, then use lens shift for even margins.
    def extents():
        q=np.array([world_to_camera_view(s,cam,p)[:2] for p in world])
        return q.min(axis=0),q.max(axis=0)
    a,b=extents()
    cam.data.lens*=min(np.array([.86,.80])/(b-a))
    a,b=extents()
    x,y=(a+b)*.5-.5
    cam.data.shift_x=x
    cam.data.shift_y=y*(s.render.resolution_y/s.render.resolution_x)
    a,b=extents()
    if min(a)<.025 or max(b)>.975:
        raise ValueError('Incomplete accessory projection')
    visible(group)
    scene.quality(options['spp'],.017)
    s.cycles.adaptive_min_samples=24
    s.cycles.max_bounces=12
    s.cycles.transmission_bounces=10
    s.cycles.glossy_bounces=5
    s.cycles.device='CPU'
    title=bpy.data.texts.new('使用说明 • 237')
    title.write('文件 → 追加 → Collection → 05 • Spectacles。保留原模型世界坐标。请先隐藏旧镜架。\n'
             '23 个可独立编辑的部件。镜框正面基于照片。镜架背面、镜腿、转轴和鼻托采用推断值，不能作为验光或生产数据。\n'
             'Append only the 05 • Spectacles collection. Hide the original frame before use.\n'
             'Preserves the original world coordinates. Hidden surfaces and dimensions are inferred.\n')
    return dict(bounds=[list(a),list(b)],focal_mm=cam.data.lens)


def verify(geometry):
    g=bpy.context.evaluated_depsgraph_get()
    state={o.name:world_mesh(o,g) for o in bpy.data.collections[ac.OPT['group']].all_objects if not o.hide_render}
    exact=ac.match(geometry,state)
    report=inspect(state)
    if not report['closed'] or not report['complete']:
        raise ValueError('Invalid accessory geometry')
    if (bpy.data.libraries or any(i.source=='FILE' and not i.packed_file for i in bpy.data.images)
             or any(o.type!='MESH' or not o.data.materials for o in
                    bpy.data.collections[ac.OPT['group']].all_objects)):
        raise ValueError('Missing optical material or external dependency')
    return dict(**exact,report=report)


def run(action,doc):
    plan=read(doc)
    path=doc.parent
    original,after,before,revision=ac.sources()
    if revision!=plan['measurements'] or plan['config']!=ac.OPT or digest(__file__)!=plan['probe']:
        raise ValueError('Stale accessory recipe')
    name=plan['name']
    file=path/(name+'.blend')
    model=plan['name']==ac.PAIR
    if action=='write':
        if model:
            from scripts.probe_install_frame import install
            extra=install(original,before,after,plan)
        else:
            extra=product(original,ac.OPT['case'],plan['table'])
        bpy.context.view_layer.update()
        verify(after)
        s=bpy.context.scene
        s['Spectacle revision']=ac.OPT['donor']
        s['Spectacle donor SHA256']=revision['donor']['parent']
        bpy.context.preferences.filepaths.save_version=0
        scene.save(file,pack=False)
        write(path/'build.json',dict(inputs=digest(doc),sha256=digest(file),detail=extra))
    elif action=='check':
        source=read(path/'build.json')
        if source['sha256']!=digest(bpy.data.filepath) or source['inputs']!=digest(doc):
            raise ValueError('Frame was not reopened')
        detail=verify(after)
        s=bpy.context.scene
        if model:
            from scripts.probe_install_frame import compare,portrait
            compare(source['detail'])
            portrait(s,ac.OPT['pair'])
        else:
            if len(bpy.data.images)>2 or len(bpy.data.objects)!=29 or len(bpy.data.scenes)!=1:
                raise ValueError('Unrelated assets in optical file')
            scene.device()
        dest=path/(name+'.partial.png')
        scene.render(dest)
        dest.replace(path/(name+'.png'))
        write(path/'audit.json',dict(inputs=digest(doc),source=digest(path/'build.json'),
                        picture=digest(path/(name+'.png')),**detail))
        print('Reopened',len(detail['report']['inspected']),'pairs,',detail['vertices'],'vertices')
    else:
        raise ValueError(action)


if __name__=='__main__':
    a,b=sys.argv[sys.argv.index('--')+1:]
    run(a,Path(b))
