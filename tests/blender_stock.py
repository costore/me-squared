"""Validate the variable cross section against the subdivided face."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import bpy
from scripts.rim_section import install
from scripts.trace_reflection import index,MAIN
from scripts.common import read,ROOT


def verify():
    ob=bpy.data.objects['Eyewire.R']
    if not ob.get('stock_rear_mm'):
        install(read(ROOT/'configs/rim-section.json'))
    bpy.context.view_layer.update()
    head=index(bpy.data.objects[MAIN],True)
    for side in 'RL':
        ob=bpy.data.objects['Eyewire.'+side]
        assert len(ob.data.polygons)>1100 and not ob.data.validate()
        distances=[]
        for vert in ob.data.vertices:
            v=ob.matrix_world@vert.co
            p,n,_,d=head.find_nearest(v)
            distances.append(d*1000 if (v-p).dot(n)>0. else -d*1000)
        print('Clearance',side, float(np.min(distances)),np.quantile(distances,[.01,.50]))
        assert min(distances)>.18
    print('PASS closed wire contact')

verify()
