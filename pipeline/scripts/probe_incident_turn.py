"""Orient a single high dynamic range light field, store its scene and expose the reopened file."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mathutils import Euler
import bpy
from scripts import scene,probe_ambient_portrait as bench,probe_incident_light
from scripts.render import still
from scripts.common import read,write,digest
from scripts.publish import TITLES


def apply(s,light):
    r=s.world.node_tree.nodes['Measured orientation']
    r.inputs['Rotation'].default_value=light['angles']
    s['Lighting orientation (radians, XYZ)']=light['angles']


def verify(s,light):
    tree=s.world.node_tree.nodes
    node=tree['Measured orientation']
    pose=Euler(tuple(node.inputs['Rotation'].default_value),'XYZ').to_matrix()
    if (node.vector_type!='VECTOR' or max(abs(x-y) for first,second in zip(pose,light['rotation'])
           for x,y in zip(first,second))>1.3e-6 or not tree['Incident panorama'].image.packed_file
           or abs(tree['Incident radiance'].inputs['Strength'].default_value-light['gain'])>1.e-6
           or max(abs(x-y) for x,y in zip(tree['Room white balance'].inputs[1].default_value,light['tint']))>1e-6):
        raise ValueError('Unequal illumination after storage')


def expose(doc,rig=apply,check=verify,worker=__file__):
    root=doc.parent
    recipe=read(doc)
    if (digest(worker)!=recipe['worker'] or digest(probe_incident_light.__file__)!=recipe['hardware']
       or digest(bench.__file__)!=recipe['original'] or digest(__file__)!=recipe['setup']
       or digest(bpy.data.filepath)!=recipe['source']):
        raise ValueError('Changed metering equipment or scene')
    original={k:bench.state(bpy.data.scenes[k]) for k in TITLES}
    src=bpy.data.scenes[TITLES[1]]
    if any(bench.state(src)[k]!=v for k,v in recipe['response'].items()):
        raise ValueError('Unregistered photographic response')
    p=bench.create(src,recipe)
    if recipe['light']:
        rig(p,recipe['light'])
    bpy.context.view_layer.update()
    bpy.context.preferences.filepaths.save_version=0
    model=root/'portrait.blend'
    pose=bench.state(p)
    scene.save(model,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(model),load_ui=False,use_scripts=False)
    p=bpy.data.scenes[pose['name']]
    bpy.context.window.scene=p
    bpy.context.view_layer.update()
    if (not p.use_fake_user or bench.state(p)!=pose
        or any(bench.state(bpy.data.scenes[k])!=original[k] for k in TITLES)
        or any(i.source=='FILE' and not i.packed_file for i in bpy.data.images)):
        raise ValueError('Camera, world, or retained setup changed')
    if recipe['light']:
        check(p,recipe['light'])
    device=scene.device()
    still(p,root/'matched.png')
    write(root/'exposure.json',dict(state=pose,reopened=True,device=device,source=digest(doc),model=digest(model),
         image=digest(root/'matched.png'),meta=digest(root/'matched.json'),original=original))


if __name__=='__main__':
    expose(Path(sys.argv[sys.argv.index('--')+1]))
