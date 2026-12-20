"""Reconcile each actual material's packed bytes with the external, editable maps."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path.cwd()))
import bpy
from scripts.common import read
from scripts.build_skin_material import MAIN


doc=read(sys.argv[sys.argv.index('--')+1])
s=bpy.context.scene
assert s['version']==doc['selected']
high=MAIN not in bpy.data.objects
head=bpy.data.objects['Head • sculpt' if high else MAIN]
n=head.data.materials[0].node_tree.nodes
matched={}
for key,spec in doc['active'].items():
    if high and key in ('normal','displacement'):
        continue
    name={'pores':'Regional pore weight','film':'Epidermal film'}.get(key,key)
    slot=n[name]
    im=slot.image
    assert im is not None and im.packed_file, key
    sha=hashlib.sha256(im.packed_file.data).hexdigest()
    assert sha==spec['sha256'],(name,im.filepath,sha,spec['sha256'])
    assert im.colorspace_settings.name==spec['space']
    matched[key]=sha
assert len(matched)==len(doc['active'])-(2 if high else 0)
print('MATERIAL_OK',len(matched),head.name)
