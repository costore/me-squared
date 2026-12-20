"""Use the original rays and the neutral portrait studio to cross-light the same follicles."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import studio,scene,probe_relay,probe_sub_labial
from scripts.common import read


def setup(spec):
    apply=probe_sub_labial.controller(spec)
    rig=bpy.data.collections[studio.LIGHTS]
    def lighting():
        return {k:dict(matrix=[list(row) for row in rig.objects[k].matrix_world],
                    power=rig.objects[k].data.energy) for k in spec['lighting']}
    lamps=lighting()
    def one(trial):
        change=apply(trial)
        values=lighting()
        if values!=lamps:
            raise ValueError('Re-light rig moved during paired exposure')
        return dict(settings=trial['params'],lights=values,groom=change['hair']['sha'],
                    albedo=change['pigment'],roots_mm=change['hair']['root_error_mm'])
    return one


def pairs(lab):
    s=bpy.context.scene
    spec=read(lab/'plan.json')
    r=s.render
    if s.camera.name!=studio.REFERENCE or spec['resolution']!=[r.resolution_x,r.resolution_y]:
        raise ValueError('Original camera required')
    ref=s.camera
    studio.install()
    studio.select('front')
    s.camera=ref
    r.resolution_x,r.resolution_y=spec['resolution']
    lamps=bpy.data.collections[studio.LIGHTS]
    if (any(not o.hide_render for o in bpy.data.collections[studio.REF].objects)
          or s.world.name!=studio.STUDIO_WORLD or set(spec['lighting'])!={'Softbox','Bounce'}):
        raise ValueError('Reference light leakage')
    for name,xyz in spec['lighting'].items():
        obj=lamps.objects[name]
        obj.location=xyz
        scene.point_at(obj,(0.,-.048,.028))
        if obj.hide_render or obj.type!='LIGHT' or not np.allclose(obj.location,xyz):
            raise ValueError('Missing or misplaced portrait light')
    bpy.context.view_layer.update()
    probe_relay.study(lab,setup)


if __name__=='__main__':
    pairs(Path(sys.argv[sys.argv.index('--')+1]).resolve())
