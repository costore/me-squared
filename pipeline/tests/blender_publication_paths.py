"""A publication must not truncate rays reflected at the cornea behind two refracting boundaries."""
import bpy,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from scripts.publish import performance
doc=bpy.data
if not doc.collections.get('09 • Reflection cards'):
    doc.collections.new('09 • Reflection cards')
s=bpy.context.scene
s.cycles.transmission_bounces=8
s.cycles.max_bounces=9
performance()
assert s.cycles.transmission_bounces>=8, s.cycles.transmission_bounces
assert s.cycles.max_bounces>=9, s.cycles.max_bounces
print('PASS full optical path survives publication')
s.cycles.transmission_bounces=10
s.cycles.max_bounces=11
performance()
assert s.cycles.transmission_bounces>=10 and s.cycles.max_bounces>=11
print('PASS tear margin path also preserved')
