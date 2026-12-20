"""Calibrate the radiance of each physical source. The probe is never saved as a model."""
from pathlib import Path
import sys
import bpy
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene,studio,photography,publish,probe_layers,probe_softbox
from scripts.common import CP,read,write
from scripts.render import shot,GLASSES


def meter(lab):
    spec=read(lab/'spec.json')
    opt=spec['settings']
    anchor=spec['anchor']
    anchor.pop('companion')
    photography.apply(anchor)
    for i,panel in enumerate(spec['panels']):
        location=Vector(panel['location'])
        width,height=panel['size']
        label=spec['sources'][f'Lower{i:02d}']
        lamp=scene.area(label,location,location+Vector((0.,1.,0.)),width,
              panel['power']*spec['gain'],panel['color'],group=studio.LIGHTS)
        lamp.data.shape=panel.get('shape','RECTANGLE')
        lamp.data.size_y=height
        lamp.visible_transmission=True
    tag=spec['shot']
    size=spec['edge']
    with shot('front' if tag=='matched' else tag,size,opt['samples']) as s:
        if tag=='matched':
            s.camera=bpy.data.scenes[publish.TITLES[1]].camera
            calib=read(CP/'03_relief/fit.json')['cameras'][0]
            s.render.resolution_x=round(size*calib['width']/calib['height'])
            s.render.resolution_y=size
        bpy.context.view_layer.update()
        probe_softbox.color(lab,s,opt)
        cam=s.camera
        write(lab/'camera.json',dict(eye=cam.name,version=s['version'],camera_matrix=[list(r) for r in cam.matrix_world],
           lens_mm=cam.data.lens,resolution=[s.render.resolution_x,s.render.resolution_y],
           bare=bpy.data.collections[GLASSES].hide_render,position_m=list(cam.location)))
        probe_layers.capture(lab)


if __name__=='__main__':
    meter(Path(sys.argv[sys.argv.index('--')+1]).resolve())
