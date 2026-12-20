from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import bpy
from scripts import scene
from scripts.common import ROOT,read
from scripts.build_skin_material import skin
scene.reset()
style=read(ROOT/'configs/polish.json').get('microstructure',dict(distance_um=22))
m=skin({'pores':style})
n=m.node_tree.nodes
assert n.get('Pore relief')
p=n['Pore relief']
assert p.type=='BUMP' and p.inputs['Normal'].is_linked
assert .000004 < p.inputs['Distance'].default_value < .0001
assert n['Skin'].inputs['Normal'].links[0].from_node==p
assert n['Pore pits'].type=='TEX_VORONOI'
assert n['Pore pits'].inputs['Vector'].is_linked
print('PASS physical scale and region-weighted render-time pore shader')
