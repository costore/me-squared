"""Submillimetre inspection of strand emergence from the render-resolution eyelid."""
import numpy as np
from .common import ROOT,CP,OUT,REPORT,digest,read,write

OPT=read(ROOT/'configs/lash-surface.json')
PAGE=REPORT/'studies/follicles'
WORK=CP/'rehearsal/follicles'


def cardinal(p,steps):
    """Use the Catmull–Rom centre line with reflected ghost points at the ends."""
    if p.ndim!=3 or p.shape[1]<3 or not np.isfinite(p).all() or steps<2:
        raise ValueError('Bad curve data')
    n=p.shape[1]
    t=np.arange((n-1)*steps+1)/steps
    i=np.minimum(t.astype(int),n-2)
    a=(t-i)[None,:,None]
    g=np.gradient(p,axis=1)
    q=p[:,i]+(p[:,i+1]-p[:,i])*a*a*(3.-2.*a)
    q+=a*(1.-a)*((1.-a)*g[:,i]-a*g[:,i+1])
    return t,q


def sample(tex,uv):
    if (uv.ndim!=2 or uv.shape[1]!=2 or not np.isfinite(uv).all()
            or uv.min()<-1.e-5 or uv.max()>1.00001 or tex.ndim!=2):
        raise ValueError('Invalid UV map')
    size=np.array(tex.shape[::-1])
    p=np.clip(uv*size-.5,0,size-1)
    i,j=p.astype(int).T
    u,v=np.minimum(p.astype(int)+1,size-1).T
    x,y=(p-p.astype(int)).T
    return (1.-x)*((1.-y)*tex[j,i]+y*tex[v,i])+x*((1.-y)*tex[j,u]+y*tex[v,u])


def frame(xyz,uv,hit):
    d=uv[1:]-uv[0]
    t=xyz[1:]-xyz[0]
    if (xyz.shape!=(3,3) or uv.shape!=(3,2) or abs(np.linalg.det(d))<1.e-14
            or np.linalg.norm(np.cross(t[0],t[1]))<1.e-11):
        raise ValueError('Collapsed differential')
    s=np.linalg.lstsq(t.T,hit-xyz[0],rcond=None)[0]
    if np.linalg.norm(s@t+xyz[0]-hit)>.001:
        raise ValueError('Surface mismatch')
    return uv[0]+s@d,np.linalg.solve(d,t)


def evidence():
    from .runtime import blender
    from .journal import signature
    model=ROOT/OPT['path']
    edit=read(OUT/'edit.json')
    if digest(model)!=edit['sha'] or edit['version']!=OPT['subject']:
        raise ValueError('Unexpected master')
    spec=dict(model=edit['sha'],settings=OPT,worker=digest(ROOT/'scripts/probe_lash_surface.py'),
        math=digest(__file__),pose=read(OUT/'renders/eye.json')['camera_matrix'])
    folder=WORK/signature(None,spec,[])[:15]
    plan=folder/'plan.json'
    if not plan.is_file():
        write(plan,spec)
    if read(plan)!=spec:
        raise ValueError('Conflicting stored contacts')
    if not (folder/'evidence.json').exists():
        blender('Trace skin attachments','probe_lash_surface',plan,file=model,log=folder/'trace.log')
    record=read(folder/'evidence.json')
    if record['setup']!=digest(plan) or record['capture']!=digest(folder/'contacts.npz'):
        raise ValueError('Invalid lash evidence')
    write(PAGE/'evidence.json',dict(record,folder=folder.relative_to(ROOT)))
    return folder,record
