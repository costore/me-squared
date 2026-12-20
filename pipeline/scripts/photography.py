"""Independent physical lighting profiles on a second, shared-geometry Blender scene."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,studio
from scripts.common import read,write,ROOT,CP,digest
from scripts.publish import TITLES


def bank(opt):
    """Split the large fill into distinct panels without changing its total radiant flux."""
    import numpy as np,math
    from mathutils import Vector
    group=bpy.data.collections[studio.LIGHTS]
    for obj in list(group.objects):
        if obj.get('panel_of')=='Bounce':
            lamp=obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            if not lamp.users:
                bpy.data.lights.remove(lamp)
    if not opt:
        return
    original=group.objects['Bounce']
    if original.data.shape!='RECTANGLE':
        raise ValueError('The segmented fill must be rectangular')
    nx,ny=opt['columns'],opt['rows']
    weights=np.asarray(opt['gain'],float)
    if np.any(weights<0.) or weights.sum()<.1 or len(weights)!=nx*ny or not 0.<=opt['spacing']<.7:
        raise ValueError('Invalid fill partition')
    powers=original.data.energy*weights/weights.sum()
    origin=original.location.copy()
    original.rotation_euler.rotate_axis('Z',math.radians(opt['roll_deg']))
    axes=original.rotation_euler.to_matrix()
    w,h=original.data.size/nx,original.data.size_y/ny
    for i,power in enumerate(powers):
        if i==0:
            lamp=original
        else:
            lamp=original.copy()
            lamp.data=original.data.copy()
            lamp.name='Window panel %02d'%i
            lamp['panel_of']='Bounce'
            group.objects.link(lamp)
        lamp.location=origin+axes@Vector(((i%nx-.5*(nx-1))*w,(i//nx-.5*(ny-1))*h,0.))
        lamp.data.energy=power
        lamp.data.size=w*(1.-(opt['spacing'] if nx>1 else 0.))
        lamp.data.size_y=h*(1.-(opt['spacing'] if ny>1 else 0.))


def lock_macro():
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from scripts.build_skin_material import MAIN
    deps=bpy.context.evaluated_depsgraph_get()
    for label,name in [('eye','Cornea.R'),('skin',MAIN)]:
        cam=bpy.data.objects['Portrait • '+label]
        target=bpy.data.objects[name]
        tree=BVHTree.FromObject(target,deps)
        inverse=target.matrix_world.inverted()
        eye=cam.matrix_world.translation
        axes=cam.matrix_world.to_quaternion()
        front=axes@Vector((0.,0.,-1.))
        readings=[]
        for x in np.linspace(-.023,.023,7):
            for y in np.linspace(-.019,.019,7):
                ray=axes@Vector((x*36/cam.data.lens,y*36/cam.data.lens,-1.))
                p,_,_,_=tree.ray_cast(inverse@eye,inverse.to_3x3()@ray)
                if p is not None:
                    readings.append(front.dot(target.matrix_world@p-eye))
        if len(readings)>15 and 0.085<np.median(readings)<.63:
            cam.data.dof.focus_distance=float(np.median(readings))
            cam['focus_on']=name
            cam['depth_sample_count']=len(readings)


def catchlight(opt,secondary=None):
    """Place a physical rectangular lamp parallel to the fitted reception plane."""
    from mathutils import Vector
    group=bpy.data.collections[studio.LIGHTS]
    for obj in list(group.objects):
        if obj.get('eye_panel'):
            data=obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            if not data.users:
                bpy.data.lights.remove(data)
    for label,light in [('Eye • reflected strip',opt),('Eye • lower softbox',secondary)]:
        if not light:
            continue
        p=Vector(light['location'])
        w,h=light['size']
        src=scene.area(label,p,p+Vector((0.,1.,0.)),w,light['power'],light['color'],group=studio.LIGHTS)
        src.data.shape=light.get('shape','RECTANGLE')
        src.data.size_y=h
        src['eye_panel']=True
        src.visible_transmission=light.get('transmit',True)


def apply(settings):
    s=bpy.context.scene
    if s.name!=TITLES[0]:
        raise ValueError('Only the independent studio may be relit')
    s['studio_name']=settings['name']
    s.view_settings.view_transform='AgX'
    s.view_settings.look=settings['look']
    s.view_settings.exposure=settings['exposure']
    s.view_settings.gamma=1.
    # The same smooth surround is visible directly and through the spectacle lenses.
    nodes=s.world.node_tree.nodes
    if 'room_rotation' in settings:
        from scripts.studio_turn import apply as reflect_room
        reflect_room(s.world,bpy.data.scenes[TITLES[1]].world,settings['room_rotation'])
    nodes['Ambient'].inputs[1].default_value=settings['environment']
    ramp=nodes['Backdrop'].inputs[0].links[0].from_node.color_ramp
    for stop,colour in zip(ramp.elements,settings['gradient']):
        stop.color=(*colour,1.)
    from scripts.studio_sweep import update
    update(s)
    for label,(position,diameter,power,color) in settings['lights'].items():
        lamp=bpy.data.collections[studio.LIGHTS].objects[label]
        lamp.location=position
        scene.point_at(lamp,(0.,-.048,.028))
        lamp.data.energy=power
        lamp.data.color=color
        if isinstance(diameter,list):
            lamp.data.shape='RECTANGLE'
            lamp.data.size,lamp.data.size_y=diameter
        else:
            lamp.data.shape='DISK'
            lamp.data.size=diameter
        lamp.visible_transmission=False
    bank(settings.get('bank'))
    catchlight(settings.get('eyelight'),settings.get('companion'))
    if 'transport' in settings:
        from scripts.rebound import verify
        verify(settings['transport'])
        s.cycles.sample_clamp_indirect=settings['transport']['clamp']
        s.cycles.blur_glossy=settings['transport']['glossy']
    for name,angle in studio.ANGLES.items():
        ob=bpy.data.objects['Portrait • '+name]
        if angle==180:
            continue
        profile=abs(angle)==90
        ob.data.lens=settings['lens'] if not profile else max(80.,settings['lens'])
        target=settings['target'] if not profile else studio.STYLE['portrait']['target_m']
        distance=settings['distance'] if not profile else studio.STYLE['portrait']['profile_distance_m']*ob.data.lens/85.
        elevation=settings['elevation'] if not profile else 1.25
        ob.data.dof.aperture_fstop=settings['f_stop'] if not profile else 14.
        focus=(.031*(1 if angle>0 else -1),-.094,.034)
        studio.orbit(ob,angle,elevation,distance,target,focus)
    bpy.context.view_layer.update()
    lock_macro()


def proof(folder):
    from scripts.render import shot,still
    request=read(folder/'params.json')
    s=bpy.context.scene
    origin=s['version']
    device=scene.device()
    original=Path(bpy.data.filepath)
    destination=folder/'portrait.blend'
    apply(request['profile'])
    bpy.context.preferences.filepaths.save_version=0
    scene.save(destination)
    opt=request['render']
    for label in opt['sizes']:
        output=folder/(label+'.png')
        if output.is_file() and output.with_suffix('.json').exists():
            continue
        with shot('front' if label=='matched' else label,opt['sizes'][label],opt['samples']) as current:
            if label=='matched':
                # Retain the physical reference pose but deliberately use the new studio lighting.
                r=bpy.data.scenes[TITLES[1]]
                current.camera=r.camera
                calib=read(CP/'03_relief/fit.json')['cameras'][0]
                current.render.resolution_x=round(opt['sizes'][label]*calib['width']/calib['height'])
                current.render.resolution_y=opt['sizes'][label]
            still(current,output)
    write(folder/'scene.json',dict(base=origin,illumination=s['studio_name'],device=device,
        resolution=read(folder/'matched.json')['resolution'],shared_geometry=digest(original),
        camera='Calibrated pinhole, studio AgX. Fitted lighting on separate reference layer.'))


if __name__=='__main__':
    proof(Path(sys.argv[sys.argv.index('--')+1]).resolve())
