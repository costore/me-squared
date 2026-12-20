"""Measure light transport and installed display transforms in the studio. No edits are saved."""
import bpy,sys
import numpy as np
from mathutils import Vector
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import digest,read,write
from scripts import scene,studio,photography,publish,probe_layers
from scripts.portrait_meter import nodes


def color(lab,s,opt):
    n=opt['grid']
    levels=nodes(n)
    rgb=np.stack(np.meshgrid(levels,levels,levels,indexing='ij'),axis=-1).reshape(-1,3)
    rgba=np.column_stack([rgb,np.ones(len(rgb))])
    img=bpy.data.images.new('Photometric calibration',width=n*n,height=n,alpha=False,float_buffer=True)
    img.colorspace_settings.name='Linear Rec.709'
    img.pixels.foreach_set(np.ascontiguousarray(rgba,'f').ravel())
    img.update()
    r=s.render
    r.image_settings.file_format='PNG'
    r.image_settings.color_depth='16'
    r.image_settings.color_mode='RGB'
    r.dither_intensity=0.
    s.view_settings.view_transform='AgX'
    s.view_settings.exposure=0.
    s.view_settings.gamma=1.
    hashes=[]
    for i,look in enumerate(opt['looks']):
        s.view_settings.look=look
        file=lab/f'view_{i}.png'
        img.save_render(str(file),scene=s)
        hashes.append(digest(file))
    bpy.data.images.remove(img)
    write(lab/'display.json',dict(spec=digest(lab/'spec.json'),lut=hashes,version=bpy.app.version_string))


def study(lab):
    spec=read(lab/'spec.json')
    opt=spec['settings']
    s=bpy.context.scene
    anchor=spec['anchor']
    anchor.pop('bank',None)
    anchor.update(environment=opt['ambient'],gradient=opt['gradient'],exposure=opt['exposure'])
    photography.apply(anchor)
    s.camera=bpy.data.scenes[publish.TITLES[1]].camera
    s.render.resolution_x,s.render.resolution_y=spec['resolution']
    for label in anchor['lights']:
        bpy.data.collections[studio.LIGHTS].objects[label].hide_render=True
    for item in spec['lamps']:
        eye=item['role']=='Eye'
        xyz=item['xyz']
        target=Vector(xyz)+Vector((0.,1.,0.)) if eye else (0.,-.048,.028)
        size=item['size']
        width=size[0] if isinstance(size,list) else size
        lamp=scene.area(spec['sources'][item['code']],xyz,target,width,item['probe_watt'],
                         item['color'],group=studio.LIGHTS)
        lamp.visible_transmission=eye
        if isinstance(size,list):
            lamp.data.shape='RECTANGLE'
            lamp.data.size_y=size[1]
    bpy.context.view_layer.update()
    color(lab,s,opt)
    probe_layers.capture(lab)


if __name__=='__main__':
    study(Path(sys.argv[sys.argv.index('--')+1]).resolve())
