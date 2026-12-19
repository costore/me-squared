"""Check segments against the evaluated skin, globe and lenses before fitting their shadow."""
import bpy
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mathutils import Vector
from scripts import scene
from scripts.trace_reflection import index,MAIN
from scripts.probe_shadow import combine
from scripts.common import read,write,digest


def contacts(points,skin,globe,meniscus,limit):
    def test(curve):
        k=0
        wet=0.
        for j,(u,v) in enumerate(zip(curve,curve[1:])):
            d=v-u
            if skin.ray_cast(u,d,d.length)[0] is not None:
                k+=1
            if globe.ray_cast(u,d,d.length)[0] is not None:
                return k,True,wet
            q=meniscus.ray_cast(u,d,d.length)[0]
            if q is not None:
                wet=max(wet,(q-curve[0]).length*1000.)
        return k,False,wet
    hits=np.asarray([test([Vector(v) for v in row]) for row in points])
    errors=int(np.sum(hits[:,0]!=1))
    pierces=int(hits[:,1].sum())
    meniscus_mm=float(hits[:,2].max())
    return dict(incorrect_exits=errors,globe_intersections=pierces,wet_contact_mm=meniscus_mm,
           collision=bool(errors or pierces or meniscus_mm>limit),strands=len(points))


def execute(folder):
    spec=read(folder/'study.json')
    if digest(bpy.data.filepath)!=spec['sha']:
        raise ValueError('Invalid portrait file for lash calibration')
    cfg=spec['cfg']
    device=scene.device()
    s=bpy.context.scene
    s.cycles.samples=cfg['probe_samples']
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    w,h=spec['wh']
    left,top,right,bottom=spec['box']
    s.render.border_min_x=max(.0,(left-8)/w)
    s.render.border_max_x=min(1.,(right+8)/w)
    s.render.border_min_y=max(.0,1.-(bottom+8)/h)
    s.render.border_max_y=min(1.,1.-(top-8)/h)
    skin=index(bpy.data.objects[MAIN],True)
    globe=combine([o for o in bpy.data.objects if o.name.startswith(('Lens.','Cornea.','Sclera.','Medial canthus.'))])
    meniscus=combine([o for o in bpy.data.objects if o.name.startswith('Tear line.')])
    curves=bpy.data.objects['Eyelashes'].data
    rows=[]
    for i in range(len(cfg['rows'])):
        file=folder/('%02d.npz'%i)
        with np.load(file) as f:
            p=scene.world(f['p'])
            r=f['r']*.001
        report=contacts(p,skin,globe,meniscus,cfg['max_coat_contact_mm'])
        out=file.with_suffix('.png')
        if not out.exists():
            for attr,prop,values in [('position','vector',p),('radius','value',r)]:
                curves.attributes[attr].data.foreach_set(prop,np.ascontiguousarray(values,'f').ravel())
            curves.update_tag()
            bpy.context.view_layer.update()
            tmp=out.with_suffix('.partial.png')
            scene.render(tmp)
            tmp.replace(out)
        rows.append(dict(variant=digest(file),image=digest(out),**report))
        print('Eyelash probe',i,report,flush=True)
    write(folder/'status.json',dict(input=digest(folder/'study.json'),device=device,rows=rows))


if __name__=='__main__':
    execute(Path(sys.argv[sys.argv.index('--')+1]))
