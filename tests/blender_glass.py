import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from scripts import scene,build_glasses
scene.reset()
assert hasattr(build_glasses,'coated_lens')
optics=build_glasses.coated_lens(.08)
n=optics.node_tree.nodes
assert n['Clear polymer'].inputs['IOR'].default_value>1.3
assert .001<n['AR reflectance'].inputs[1].default_value<.2
assert n['AR reflectance'].inputs[0].is_linked
assert n['Clear polymer'].outputs[0].is_linked
print('PASS paired refraction with AR coating')
