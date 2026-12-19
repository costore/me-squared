"""Resolve local surface creases that remain under calibrated, grazing illumination."""
import numpy as np
from scipy import sparse
from .common import CP,ROOT,read
from .generate_textures import load_level
from .advanced import register
from .periocular import validate_roots
from .shape_light import predict
from .regions import smooth
from .bake import recompute,check_normals


def polish_local(p,q,weights,steps,relax):
    """Normal-only flow with a distance-normalized one-ring. Planar patches are fixed."""
    v=p.copy()
    edges=np.c_[q.ravel(),np.roll(q,1,axis=1).ravel()]
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    w=1./np.maximum(np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1),.07)
    adj=sparse.coo_matrix((w,edges.T),shape=(len(v),len(v))).tocsr()
    adj=adj+adj.T
    adj=sparse.diags(1./np.maximum(1.e-7,adj.sum(axis=1).A.ravel()))@adj
    for _ in range(steps):
        normal=recompute(v,q)
        bend=np.sum((adj@v-v)*normal,axis=1)
        v+=normal*(np.clip(bend,-.24,.24)*weights*relax)[:,None]
    return v


def proposal(parent,folder,cfg,view):
    """Integrate residual diffuse relief around the eyes, nasolabial folds and cheeks. Relax isolated alar curvature near visible wing boundaries."""
    opt=read(ROOT/'configs/precision.json')['contour']
    new,report=predict(parent,folder,cfg,view,opt)
    v,n,q,u=load_level(0,1)
    initial=v+np.load(parent/'delta.npy')
    x,y,z=new.T
    alar=np.exp(-((abs(x)-15.3)/5.9)**4-((y-5.9)/6.9)**4)
    weight=alar*smooth((z-97.)/12.)*smooth((y+.83)/3.41)
    weight+=.62*np.exp(-((abs(x)-10.)/4.6)**4-((y-10.94)/8.1)**4)*smooth((z-97.)/13.)
    weight=np.clip(weight,0.,1.)
    refined=polish_local(new,q,weight,opt['steps'],opt['relax'])
    move=np.linalg.norm(refined-new,axis=1)
    gain=min(1.,opt['max_fair_mm']/max(1.e-6,move.max()))
    final=new+gain*(refined-new)
    if check_normals(v,final,q):
        raise ValueError('Invalid wing contact')
    report.update(wing_peak_mm=gain*move.max(),total_peak_mm=np.linalg.norm(final-initial,axis=1).max())
    report['sculpt']=register(parent,folder,cfg,final)
    validate_roots(folder,cfg,v,final)
    return report
