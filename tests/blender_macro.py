from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import bpy,numpy as np
from scripts import studio,photography
from scripts.common import ROOT,read
from scripts.publish import TITLES
from scripts.build_skin_material import MAIN
from scripts.trace_reflection import index
from mathutils import Vector
s,ref=[bpy.data.scenes[k] for k in TITLES]
fit=read(ROOT/'configs/portraits.json')['options'][3]
fit['bank']={'rows':1,'columns':3,'spacing':.19,'gain':[1.,.7,.81],'roll_deg':-7.}
fit['lights']['Bounce'][1]=[.71,.45]
prior=(ref.camera.data.lens,ref.camera.data.dof.focus_distance)
photography.apply(fit)
lamps=[o for o in bpy.data.collections[studio.LIGHTS].objects if o.get('panel_of')=='Bounce' or o.name=='Bounce']
assert len(lamps)==3 and all(o.data.shape=='RECTANGLE' for o in lamps)
assert abs(sum(l.data.energy for l in lamps)-fit['lights']['Bounce'][2])<1.e-5
pos=sum((o.location for o in lamps),Vector((0,0,0)))/len(lamps)
assert np.allclose(pos,fit['lights']['Bounce'][0])
for key,object_name in [('eye','Cornea.R'),('skin',MAIN)]:
    cam=bpy.data.objects['Portrait • '+key]
    d=cam.matrix_world.to_quaternion()@Vector((0.,0.,-1.))
    _,_,_,dist=index(bpy.data.objects[object_name],True).ray_cast(cam.matrix_world.translation,d)
    assert abs(cam.data.dof.focus_distance-dist)<.00065
    print(key,cam.data.dof.focus_distance*1000.,dist*1000.)
assert prior==(ref.camera.data.lens,ref.camera.data.dof.focus_distance)
assert ref.view_layers[0].layer_collection.children[studio.LIGHTS].exclude
photography.apply(fit)
assert len([o for o in bpy.data.collections[studio.LIGHTS].objects if o.get('panel_of')=='Bounce'])==2
del fit['bank']
photography.apply(fit)
assert all(o.get('panel_of')!='Bounce' for o in bpy.data.collections[studio.LIGHTS].objects)
print('Measured macro focus and lamp energy verified')
