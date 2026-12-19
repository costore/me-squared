from pathlib import Path
import bpy,sys,tempfile
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from scripts import finishing,canthal
from scripts.common import ROOT,read,write
with tempfile.TemporaryDirectory() as tree:
    out=Path(tree)
    write(out/'params.json',dict(material={}))
    finishing.install(dict(canthal=read(ROOT/'configs/canthal.json')),out)
    d=read(out/'canthus.json')
    for s in ['R','L']:
        assert d[s]['after']['max_edge_mm']<0.
        ob=bpy.data.objects['Medial canthus.'+s]
        assert ob.data.color_attributes
        assert ob.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Base Color'].links
        center,r=canthal.globe(s)
        from scripts.scene import BASIS
        mesh=ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        distances=np.linalg.norm(np.array([v.co for v in mesh.vertices])@BASIS*1000.-center,axis=1)-r
        assert (distances<0.).sum()>=12
        assert distances.min()>-.21
        print('Verified canthus',s,round(distances.min(),4),int((distances<0.).sum()),len(distances))
