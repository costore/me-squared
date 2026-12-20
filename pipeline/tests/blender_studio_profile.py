from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from scripts import studio
import bpy
studio.install()
s=bpy.context.scene
front=studio.select('front')
left=studio.select('left90')
assert (left.location.length>front.location.length-.01)
assert all(not o.visible_transmission for o in bpy.data.collections[studio.LIGHTS].objects)
assert all(o.visible_glossy for o in bpy.data.collections[studio.LIGHTS].objects)
print('PASS profile lighting, headroom and corneal reflections')
