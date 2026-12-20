"""Save an editable geometry checkpoint and a matching Cycles proof."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.common import CP, read
from scripts import scene as a
from scripts.face_model import load

path=CP/sys.argv[sys.argv.index('--')+1]
d=read(path/'fit.json')
v=np.load(path/'geometry.npz')['posed'][0]
sc=a.reset()
a.device()
a.quality(10)
a.camera_from_fit(d['cameras'][0])
a.ref_light()
clay=a.simple('Clay',(.43,.38,.335),.59,.23)
head=a.head_mesh(v,material=clay)
a.subd(head,1,2)
m=load()
for name,start,end in [('Left',21496,22296),('Right',23094,23894)]:
    f=m.faces[start:end]
    k=f.min()
    orb=a.mesh(name,a.world(v[k:f.max()+1]),f-k,material=clay)
    a.subd(orb)
a.save(path/'head.blend')
a.render(path/'clay.png')
