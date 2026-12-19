import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from scripts import studio
from scripts.build_skin_material import MAIN
from scripts import scene
s=bpy.context.scene
ref=s.camera
prev=ref.matrix_world.copy()
studio.install()
assert s.camera!=ref and ref.matrix_world==prev
assert s.camera.data.dof.use_dof
assert all(x.hide_render for x in bpy.data.collections['07 • Reference lights'].objects)
head=bpy.data.objects[MAIN]
for name in ['front','right45','left45','right90','left90','back']:
    cam=studio.select(name)
    bpy.context.view_layer.update()
    pts=[world_to_camera_view(s,cam,v.co) for v in head.data.shape_keys.key_blocks[-1].data[:][::23] if v.co.z>-.079]
    xs,ys=[p.x for p in pts],[p.y for p in pts]
    assert min(xs)>.005 and max(xs)<.995 and min(ys)>.006 and .80<max(ys)<.976,(name,min(xs),max(xs),min(ys),max(ys))
    assert cam.data.lens>=70 and abs(cam.data.shift_x)<.06
studio.select('reference')
assert s.camera==ref and not bpy.data.objects['Overhead'].hide_render
print('STUDIO_OK')
