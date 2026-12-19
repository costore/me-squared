"""Build a complete matched-perspective candidate in an isolated Blender process."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import bpy
from scripts.common import CP,ROOT,CONFIG,read,write
from scripts import scene
from scripts.build_skin_material import make_head,skin
from scripts.build_eyes import eyes,caruncle
from scripts.build_mouth import mouth
from scripts.build_glasses import glasses
from scripts.build_hair import hair


def build(directory):
    folder=Path(directory).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    cfg=read(folder/'params.json' if (folder/'params.json').exists() else ROOT/'configs/look.json')
    write(folder/'params.json',cfg)
    s=scene.reset()
    device=scene.device()
    h=CONFIG['feedback']['height']
    scene.quality(cfg.get('quality',CONFIG['feedback']['samples']),.025)
    calibration=read(CP/'03_relief/fit.json')['cameras'][0]
    cam=scene.camera_from_fit(calibration)
    s.view_settings.exposure=cfg['camera'].get('exposure',0.)
    s.view_settings.gamma=cfg['camera'].get('gamma',1.)
    s['capture_exposure']=s.view_settings.exposure
    s['capture_gamma']=s.view_settings.gamma
    cam.data.lens*=cfg['camera']['zoom']
    cam.data.shift_x=cfg['camera']['shift_x']
    cam.data.shift_y=cfg['camera']['shift_y']
    s.render.resolution_x=round(h*calibration['width']/calibration['height'])
    s.render.resolution_y=h
    base=folder/'albedo.png'
    m=skin(cfg['material'],base if base.exists() else None)
    head=make_head(m)
    xyz=np.load(CP/'03_relief/geometry.npz')['posed'][0]
    if (folder/'delta.npy').exists():
        delta=np.load(folder/'delta.npy')
        key=head.data.shape_keys.key_blocks['Photo expression']
        a=np.empty(len(key.data)*3,dtype='f')
        key.data.foreach_get('co',a)
        key.data.foreach_set('co',a+scene.world(delta).astype('f').ravel())
    bindings=None
    if (folder/'bindings.npz').is_file():
        bindings=np.load(folder/'bindings.npz')
        xyz[bindings['tear_ids']]+=bindings['tear_offsets']
    scene.ref_light(cfg['light'])
    eyes(xyz,cfg['eyes'])
    if cfg['eyes'].get('caruncle'):
        posed=np.load(CP/'04_surface/view0_level1.npz')['v']+delta
        caruncle(posed,0)
        caruncle(posed,1)
        scene.catchlights(cfg['eyes']['lights'])
    mouth(xyz)
    glasses(cfg['glasses'],folder/'optics.npz')
    groups=hair(cfg['groom'],bindings,CP/cfg['hair_variant'] if 'hair_variant' in cfg else None)
    if cfg.get('optical_scene'):
        from scripts.optical_scene import finish
        finish(cfg,folder)
    bpy.context.view_layer.objects.active=head
    head.select_set(True)
    s.render.filepath='//matched.png'
    s['reference_capture']='Estimated pinhole camera. No backdrop image, screen-aligned plate or emission in the skin.'
    s['version']=folder.name
    s['known_limits']='One measured view. Back, profile depth, mouth and microstructure are inferred.'
    scene.save(folder/'portrait.blend')
    scene.render(folder/'matched.png')
    write(folder/'scene.json',dict(objects=len(s.objects),device=device,
              hair_curves=sum(len(obj.data.curves) for obj in groups),quads=len(head.data.polygons),
              images={i.name:i.packed_file is not None for i in bpy.data.images if i.source=='FILE'},
              blender=bpy.app.version_string,resolution=[s.render.resolution_x,s.render.resolution_y]))


if __name__=='__main__':
    build(sys.argv[sys.argv.index('--')+1])
