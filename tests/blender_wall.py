from pathlib import Path
import sys,bpy,tempfile,numpy as np
sys.path.insert(0,str(Path.cwd()))
from scripts import scene
from scripts.wall_nodes import install

with tempfile.TemporaryDirectory() as folder:
    s=scene.reset()
    scene.environment(power=.032)
    cam=bpy.data.cameras.new('Test')
    camera=bpy.data.objects.new('View',cam)
    s.collection.objects.link(camera)
    s.camera=camera
    s.render.resolution_x=48
    s.render.resolution_y=60
    s.render.resolution_percentage=100
    s.cycles.samples=2
    s.cycles.use_denoising=False
    s.cycles.device='CPU'
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_depth='32'
    field=[[.05,.1,.2],[.7,.1,.2],[.05,.3,.2],[.7,.3,.2],[.05,.5,.2],[.7,.5,.2]]
    install(s,dict(coefficients=field))
    target=Path(folder)/'field.exr'
    scene.render(target)
    img=bpy.data.images.load(str(target))
    pix=np.array(img.pixels[:]).reshape(60,48,4)
    assert np.allclose(pix[0,0,:3],field[0],atol=.021),pix[0,0,:3]
    assert np.allclose(pix[-1,-1,:3],field[-1],atol=.021),pix[-1,-1,:3]
    assert np.allclose(pix[29,23,:3],[.375,.3,.2],atol=.021)
    assert np.isclose(s.world.node_tree.nodes['Ambient'].inputs[1].default_value,.032)
print('WALL_OK')
