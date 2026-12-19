"""Fit an acetate ear tip to the actual displaced skull and helix, locking the temple joint."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from .saddle import rings,unit,volume

OPT=read(ROOT/'configs/ear-hook.json')


def wrap(path,cols,cap=False):
    tangent=unit(np.gradient(path,axis=0))
    u=unit(np.cross(tangent,[0.,1.,0.]))
    for i in range(1,len(u)):
        u[i]=unit(u[i-1]-tangent[i]*np.dot(u[i-1],tangent[i]))
    w=np.cross(tangent,u)
    a=np.arange(cols)*2.*np.pi/cols
    pos=np.linspace(0.,1.,len(path))
    r=1.+.47*np.sin(pos*np.pi)
    h=1.28+.74*np.sin(pos*np.pi)
    ring=np.cos(a)[None,:,None]*r[:,None,None]*u[:,None]
    ring+=np.sin(a)[None,:,None]*h[:,None,None]*w[:,None]
    v=path[:,None]+ring
    if cap:
        t=np.linspace(.0,np.pi*.49,13)[1:,None,None]
        end=path[-1]+1.17*np.sin(t)*tangent[-1]+np.cos(t)*ring[-1]
        v=np.concatenate([v,end],axis=0)
    return v


def clearance(surf,shape):
    """Evaluate both rings and mid-sections, including the broad side of the acetate."""
    a=.5*(shape+np.roll(shape,1,axis=1))
    b=np.concatenate([shape,a],axis=1)
    samples=np.empty((len(b)*2-1,*b.shape[1:]),float)
    samples[::2]=b
    samples[1::2]=.5*(b[1:]+b[:-1])
    d,n=surf.distance(samples)
    worst=np.argmin(d,axis=1)
    row=np.arange(len(d))
    return d[row,worst],n[row,worst]


def cushion(demand,n,rows,opt):
    """Minimum bending under unilateral contact constraints at half-row intervals."""
    from scipy.optimize import minimize
    valid=np.where(demand>1e-6)[0]
    if len(valid)==0:
        return np.zeros((rows,3))
    L=np.diff(np.eye(rows),n=2,axis=0)
    J=np.diff(np.eye(rows),axis=0)
    Q=.38*np.eye(rows)+opt['smoothing']*(L.T@L)+1.1*(J.T@J)
    free=4
    basis=np.eye(rows)[:,free:]
    lookup=np.minimum(rows-1,.5*valid)
    i=lookup.astype(int)
    j=np.minimum(i+1,rows-1)
    A=basis[i]+(lookup-i)[:,None]*(basis[j]-basis[i])
    # Dual of a convex obstacle problem. Contact pressures are nonnegative.
    G=(A[:,:,None]*n[valid,None,:]).reshape(len(valid),-1)
    inverse=np.linalg.solve(Q[free:,free:],np.eye(rows-free))
    H=np.kron(inverse,np.eye(3))@G.T
    matrix=G@H
    target=demand[valid]
    def cost(p):
        q=matrix@p
        return p@(.5*q-target),q-target
    x=minimize(cost,np.zeros(len(valid)),jac=True,method='L-BFGS-B',
               bounds=[(0.,None)]*len(valid),options={'ftol':1e-14,'maxiter':360})
    return basis@(H@x.x).reshape(-1,3)


class InvalidContact(ValueError):
    pass


def seat(surf,path,opt=OPT):
    original=wrap(path,14)
    prior=clearance(surf,original)[0]
    p=path.copy()
    for k in range(opt['passes']):
        shape=wrap(p,opt['sectors'],cap=True)
        d,n=clearance(surf,shape)
        if d.min()>=opt['gap_mm']-.0025:
            break
        change=cushion(opt['gap_mm']-d,n,len(p),opt)
        if np.abs(change).max()>opt['displacement_mm']:
            raise InvalidContact('Acetate would have to move beyond the fitted support')
        p+=change
    v=wrap(p,opt['sectors'],cap=True)
    current=clearance(surf,v)[0]
    shift=p-path
    info=dict(before_mm=prior.min(),after_mm=current.min(),
              samples=int(2*opt['sectors']*len(current)),
              max_move_mm=np.linalg.norm(shift,axis=1).max(),
              max_step_change_mm=np.linalg.norm(np.diff(shift,axis=0),axis=1).max(),
              volume_mm3=volume(v.reshape(-1,3),rings(len(v),opt['sectors'])))
    return p,info


def proposal(parent,folder,cfg,view):
    """Lock the hinge and metal arm. Solve inequality constraints on the displaced helix and postauricular surface, then round the acetate tips. Concealed shape is inferred."""
    from .anchor import Contact
    surf=Contact.surface(CP/cfg['material']['bake_dir'])
    records,parts={},{}
    with np.load(parent/'optics.npz') as data:
        for j,side in enumerate('RL'):
            path=data['temples'][j,86:]
            new,info=seat(surf,path)
            records[side]=info
            parts[side]=wrap(new,OPT['sectors'],cap=True)
    write(folder/'postauricular.json',records)
    if not all(0.<v['after_mm'] and v['max_move_mm']<=OPT['displacement_mm']
        and v['max_step_change_mm']<=OPT['step_mm'] and v['volume_mm3']>0. for v in records.values()):
        raise InvalidContact('Unresolved intersection or excessive bending')
    if min(v['before_mm'] for v in records.values())>0.:
        raise InvalidContact('Both temples were clear already')
    path=folder/'tips.npz'
    np.savez_compressed(path,**parts)
    cfg['quality']=OPT['samples']
    cfg['optical_scene']['detailed']['tips']=dict(file=str(path.relative_to(CP)),sha=digest(path))
    return dict(measurements=records,options=OPT)


def install(opt):
    import bpy
    from .scene import world
    path=CP/opt['file']
    if digest(path)!=opt['sha']:
        raise ValueError('Incorrect earpiece file')
    with np.load(path) as data:
        for side in 'RL':
            shape=data[side]
            m=bpy.data.objects['Earpiece.'+side].data
            m.clear_geometry()
            m.from_pydata(world(shape.reshape(-1,3)).tolist(),[],rings(*shape.shape[:2]))
            m.polygons.foreach_set('use_smooth',np.ones(len(m.polygons),bool))
            m.update()
            m['inferred_support']=True


def criterion(parent,folder,before,after):
    rec=read(folder/'postauricular.json')
    motion=after['render_landmarks']['mean_px']-before['render_landmarks']['mean_px']
    return (min(r['before_mm'] for r in rec.values())<0. and
       motion<OPT['max_projection_motion_px'] and
       all(0.<r['after_mm']<max(r['before_mm']+.005,OPT['max_retained_gap_mm']) for r in rec.values())),dict(
          supports=rec,delta_projection_px=motion)


if __name__=='__main__':
    import sys
    from .feedback import WORK
    from .surface_pass import search
    parent=WORK/read(WORK/'saddle.json')['best']
    reason='' if (parent/'optics.npz').is_file() else 'No measured frame'
    search(sys.modules[__name__],'saddle','ear_hook','p118_hook','left90 right90 back front',reason,
           errors=(InvalidContact,))
