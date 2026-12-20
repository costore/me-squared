"""The studio may change lenses and lights, never the physical reference camera or its view layer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from scripts.common import ROOT,read
import bpy,numpy as np
from scripts import studio
from scripts.photography import apply
doc=bpy.data
assert doc.scenes['01 • Portrait']==bpy.context.scene
ref=doc.scenes['02 • Photo match']
original=np.array(ref.camera.matrix_world)
start=ref.camera.data.lens
src={o.name:(o.data.energy,tuple(o.location)) for o in doc.collections[studio.REF].objects}
previous=doc.objects['Softbox'].data.energy
study=read(ROOT/'configs/portraits.json')['options'][1]
apply(study)
main=bpy.context.scene
assert main['studio_name']==study['name']
assert doc.objects['Softbox'].data.energy!=previous
assert main.render.engine=='CYCLES' and main.view_settings.view_transform=='AgX'
assert main.world!=ref.world
assert ref.view_settings.view_transform=='Standard' and ref.camera.data.lens==start
assert main.camera.data.lens==study['lens']
assert main.camera.data.dof.use_dof and .21<main.camera.data.dof.focus_distance<.9
assert src=={o.name:(o.data.energy,tuple(o.location)) for o in doc.collections[studio.REF].objects}
np.testing.assert_allclose(np.array(ref.camera.matrix_world),original,atol=1e-7)
assert not main.use_nodes
print('PASS separate physical studio and fitted reference')
