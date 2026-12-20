"""Editable physical cameras and an independent four-light studio on a neutral sweep."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from mathutils import Vector
from scripts import scene
from scripts.common import CONFIG,ROOT,read,CP

STYLE=read(ROOT/'configs/studio.json')
LIGHTS='08 • Studio lights'
REF='07 • Reference lights'
CAMERAS='06 • Cameras'
REFERENCE='Camera • reference'
ANGLES=dict(front=0,right45=-45,left45=45,right90=-90,left90=90,back=180)
REF_WORLD='Seamless backdrop'
STUDIO_WORLD='Portrait • graphite'
LARGE=CONFIG['render']['long_edge']


def orbit(cam,angle,elevation,distance,target,focus):
    phi=math.radians(angle)
    alpha=math.radians(elevation)
    ray=Vector((math.sin(phi)*math.cos(alpha),-math.cos(phi)*math.cos(alpha),math.sin(alpha)))
    cam.location=Vector(target)+ray*distance
    scene.point_at(cam,target)
    cam.data.dof.focus_distance=abs(ray.dot(cam.location-Vector(focus)))


def new_camera(name,angle,elevation,focal,distance,target,f_stop,focus=None):
    d=bpy.data.cameras.new(name)
    d.type='PERSP'
    d.lens=focal
    d.sensor_fit='VERTICAL'
    d.sensor_height=36
    d.clip_start=.003
    d.clip_end=10.
    d.dof.use_dof=True
    d.dof.aperture_fstop=f_stop
    d.dof.aperture_blades=9
    cam=scene.link('Portrait • '+name,d,CAMERAS)
    cam.hide_select=True
    cam.data.display_size=.045
    orbit(cam,angle,elevation,distance,target,focus if focus else target)
    return cam


def portrait(name,az):
    opt=STYLE['portrait']
    focus=(.031*(1 if az>0 else -1),-.094,.034) if abs(az)<=100 else (0.,.075,.043)
    if abs(az)==90:
        return new_camera(name,az,opt['profile_elevation_deg'],opt['focal_length_mm'],
                          opt['profile_distance_m'],opt['target_m'],opt['profile_f_stop'],focus)
    return new_camera(name,az,opt['elevation_deg'],opt['focal_length_mm'],
                      opt['distance_m'],opt['target_m'],opt['f_stop'],focus)


def background():
    reference=bpy.data.worlds[REF_WORLD]
    reference.use_fake_user=True
    studio=reference.copy()
    bpy.context.scene.world=studio
    studio.name=STUDIO_WORLD
    studio.use_fake_user=True
    n=studio.node_tree.nodes
    link=studio.node_tree.links.new
    n['Ambient'].inputs[0].default_value=(.94,.962,1.,1.)
    n['Ambient'].inputs[1].default_value=STYLE['environment']
    # Smooth optical backdrop, isolated from the environment for lighting.
    coord=n.new('ShaderNodeTexCoord')
    coord.location=(-1300,-380)
    dist=n.new('ShaderNodeVectorMath')
    dist.operation='DISTANCE'
    dist.location=(-970,-380)
    dist.inputs[1].default_value=(.46,.53,0.)
    ramp=n.new('ShaderNodeValToRGB')
    ramp.location=(-650,-380)
    for stop,color,pos in zip(ramp.color_ramp.elements,STYLE['gradient'],[.10,.81]):
        stop.position=pos
        stop.color=(*color,1.)
    ramp.color_ramp.interpolation='EASE'
    link(coord.outputs['Window'],dist.inputs[0])
    link(dist.outputs['Value'],ramp.inputs[0])
    link(ramp.outputs['Color'],n['Backdrop'].inputs[0])


def install():
    if bpy.data.objects.get('Portrait • front'):
        return
    for label,az in ANGLES.items():
        portrait(label,az)
    for label,values in STYLE['macro'].items():
        new_camera(label,*values)
    for label,(xyz,diameter,energy,col) in STYLE['lights'].items():
        lamp=scene.area(label,xyz,(0.,-.048,.028),diameter,energy,col,group=LIGHTS)
        lamp.visible_transmission=False
        if label=='Strip':
            lamp.data.shape='RECTANGLE'
            lamp.data.size_y=.58
            lamp.data.size=.174
    if bpy.data.objects.get('Medial canthus.L'):
        scene.catchlights(read(ROOT/'configs/polish.json')['ocular']['lights'],LIGHTS)
    for lamp in bpy.data.collections[LIGHTS].objects:
        # Prevent the entire back surface of a spectacle lens from becoming
        # an image of a studio lamp in a grazing profile view.
        lamp.visible_transmission=False
    background()
    select('front')


def select(name,long_edge=LARGE):
    s=bpy.context.scene
    ref=name=='reference'
    for group,hide in [(LIGHTS,ref),(REF,not ref)]:
        for obj in bpy.data.collections[group].objects:
            obj.hide_render=hide
            obj.hide_viewport=hide
    s.camera=bpy.data.objects[REFERENCE if ref else 'Portrait • '+name]
    s.world=bpy.data.worlds[REF_WORLD if ref else STUDIO_WORLD]
    s.view_settings.view_transform='Standard' if ref else STYLE['transform']
    s.view_settings.look='None' if ref else STYLE['look']
    s.view_settings.exposure=s.get('capture_exposure',0.) if ref else STYLE['exposure']
    s.view_settings.gamma=s.get('capture_gamma',1.) if ref else 1.
    s.render.resolution_percentage=100
    if ref:
        calib=read(CP/'03_relief/fit.json')['cameras'][0]
        r=calib['width']/calib['height']
        s.render.resolution_x=round(long_edge*min(r,1))
        s.render.resolution_y=round(long_edge*min(1./r,1))
    else:
        macro=name in ['eye','skin']
        if macro:
            s.camera.data.sensor_fit='HORIZONTAL'
            s.camera.data.sensor_width=36
        s.render.resolution_x=long_edge if macro else round(long_edge*.8)
        s.render.resolution_y=round(long_edge*.65) if macro else long_edge
    return s.camera


def proof():
    install()
    scene.device()
    scene.quality(10,.028)
    s=bpy.context.scene
    s.render.use_persistent_data=True
    base=Path(bpy.data.filepath).parent/'studies'
    base.mkdir(exist_ok=True)
    for name in sys.argv[sys.argv.index('--')+1:]:
        actual=name.removeprefix('bare_')
        if bpy.data.collections.get('05 • Spectacles'):
            bpy.data.collections['05 • Spectacles'].hide_render=actual!=name
        select(actual,1000)
        scene.render(base/(name+'.png'))


if __name__=='__main__':
    proof()
