from pathlib import Path
import sys,bpy
from mathutils import Vector
sys.path.insert(0,str(Path.cwd()))
from scripts.probe_shadow import combine,blocked
bpy.ops.wm.read_factory_settings(use_empty=True)
for x in [-2.,2.]:
    bpy.ops.mesh.primitive_cube_add(size=.42,location=(x*.05,-.61,.3))
    bpy.context.object.scale=(.06,.06,.08)
    bpy.context.view_layer.update()
hits=combine(list(bpy.context.scene.objects))
p=Vector((0.,0.,.3))
assert not blocked(hits,p,Vector((0.,-.83,.3)))
assert not blocked(hits,p,Vector((.012,-.122,.3)))
assert blocked(hits,p,Vector((-.2,-1.22,.3)))
assert blocked(hits,p,Vector((.2,-1.22,.3)))
print('BVH_SHADOW_OK')
