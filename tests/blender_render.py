from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import bpy
from scripts.render import shot,wire_guide
from scripts.build_skin_material import MAIN
from scripts.publish import TITLES
doc=bpy.data
head=doc.objects[MAIN]
orig=head.data.materials[0]
for name in ('left45','bare_face','eye','clay','wireframe','reference','front','right90'):
    with shot(name,2160,12) as s:
        assert s.render.resolution_x<=2160 and s.render.resolution_y<=2160
        assert max(s.render.resolution_x,s.render.resolution_y)==2160
        if name=='reference':
            assert s.name==TITLES[1] and s.camera.name=='Camera • reference'
            assert abs(s.render.resolution_x/2160.-1280/1707)<.001
        if name=='left45':
            assert s.camera.location.x>.4
        if name=='right90':
            assert s.camera.location.x<-.4
        if name in ('bare_face','eye','clay','wireframe'):
            assert doc.collections['05 • Spectacles'].hide_render
        if name=='wireframe':
            obj=doc.objects['Quad edges']
            assert obj.type=='CURVES' and len(obj.data.curves)==len(head.data.edges)
            assert not head.modifiers[0].show_render
        if name in ('clay','wireframe'):
            assert doc.collections['04 • Groom'].hide_render
            assert head.data.materials[0]!=orig
    assert doc.objects.get('Quad edges') is None
    assert head.data.materials[0]==orig and head.modifiers[0].show_render
    assert not doc.collections['04 • Groom'].hide_render
print('PASS independent Cycles shots, cameras and quad edges')
