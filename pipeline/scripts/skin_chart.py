"""A local isometric UV parameterization in millimetres. No changes to shape or albedo UVs."""
import numpy as np
from .common import CP,ROOT,REPORT,read,write,digest
from .journal import signature

OPT=read(ROOT/'configs/skin-chart.json')
PAGE=REPORT/'studies/skin-detail'
WORK=CP/'rehearsal/skin-detail'


def gradient(v,q):
    from scipy import sparse
    if (q.ndim!=2 or q.shape[1]!=4 or v.shape[1]!=3 or not np.isfinite(v).all()
        or not np.issubdtype(q.dtype,np.integer) or q.min()<0 or q.max()>=len(v)):
        raise ValueError('Expected a surface patch')
    t=q[:,[0,1,2,0,2,3]].reshape(-1,3)
    a,b,c=v[t].astype(float).transpose(1,0,2)
    length=lambda m:np.linalg.norm(m,axis=1)
    area=length(np.cross(b-a,c-a))*.5
    if area.min()<=1.e-9:
        raise ValueError('Degenerate face')
    x=length(b-a)
    u=np.einsum('ij,ij->i',b-a,c-a)/x
    h=2.*area/x
    # Reference triangle is (0,0), (x,0), (u,h).
    coeff=np.column_stack([-1./x,1./x,np.zeros_like(x),(u/x-1.)/h,-u/(x*h),1./h])
    mat=sparse.csr_matrix((coeff.ravel(),np.repeat(t,2,axis=0).ravel(),np.arange(0,6*len(t)+1,3)),
                          shape=(2*len(t),len(v)))
    return mat,area


def stretch(op,uv):
    f=np.asarray(op@uv).reshape(-1,2,2)
    return np.linalg.svd(f,compute_uv=False),np.linalg.det(f)


def flatten(v,q,initial,joint,steps):
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu
    if not np.isfinite(initial).all() or initial.shape!=(len(v),2) or joint<=0 or steps<1:
        raise ValueError('Invalid initialization')
    op,area=gradient(v,q)
    # Minimize area-weighted local rigidity, with a gentle large-scale prior.
    wt=op.T.multiply(np.repeat(area,2)).tocsc()
    mass=joint*np.bincount(q.ravel(),weights=np.repeat(area.reshape(-1,2).sum(1)*.25,4),minlength=len(v))
    if mass.min()<=0.:
        raise ValueError('Disconnected chart vertex')
    step=splu((wt@op+diags(mass)).tocsc(),permc_spec='MMD_AT_PLUS_A')
    value=initial.copy()
    for _ in range(steps):
        aa,ab,ba,bb=(op@value).reshape(-1,4).T
        x,y=aa+bb,ab-ba
        n=np.maximum(np.hypot(x,y),1e-11)
        r=np.column_stack((x,y,-y,x))/n[:,None]
        uv=step.solve(wt@r.reshape(-1,2)+mass[:,None]*initial)
        uv+=initial.mean(0)-uv.mean(0)
        if np.max(abs(uv-value))<1.e-7:
            value=uv
            break
        value=uv
    return value


def fade(v,q,bad,width):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    if bad.shape!=(len(q),) or bad.dtype!=bool or width<=0:
        raise ValueError('Invalid contact support')
    e=np.c_[q.ravel(),np.roll(q,-1,axis=1).ravel()]
    edges,n=np.unique(np.sort(e,axis=1),axis=0,return_counts=True)
    a,b=edges.T
    boundary=n!=2
    anchors=np.unique(np.r_[a[boundary],b[boundary],q[bad].ravel()])
    if not len(anchors):
        raise ValueError('Expected a bounded facial chart')
    distance=np.linalg.norm(v[a]-v[b],axis=1)
    mesh=csr_matrix((distance,(a,b)),shape=(len(v),len(v)))
    extent=dijkstra(mesh,directed=False,indices=anchors,min_only=True,limit=width)
    f=np.minimum(1.,extent/width)
    return f*f*(3.-2.*f)


def patch(v,q,opt=OPT):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a,b,c,d=v[q].transpose(1,0,2)
    mean=(a+b+c+d)*.25
    norm=lambda x:np.linalg.norm(x,axis=-1)
    normal=np.cross(c-a,d-b)
    normal/=np.maximum(1.e-8,norm(normal)[:,None])
    x,y,z=mean.T
    direction=mean-np.array(opt['orientation_center'])
    direction[:,1]*=.33
    angle=np.einsum('ij,ij->i',normal,direction)/norm(direction)
    ymin,ymax,zmin,xmax=opt['envelope']
    keep=((y>ymin)&(y<ymax)&(z>zmin)&(abs(x)<xmax)&(angle>opt['orientation_limit'])&
          (norm(np.cross(b-a,c-a))>1e-6)&(norm(np.cross(c-a,d-a))>1e-6))
    # Exclude the receding walls beyond the lips, nostril pits and tear ducts.
    keep&=~((abs(x)<35.)&(y< -17.)&(y> -43.)&(z<93.))
    chosen=q[keep]
    support=coo_matrix((np.ones(chosen.size),(chosen.ravel(),np.roll(chosen,1,axis=1).ravel())),
                       shape=(len(v),len(v)))
    n,parts=connected_components(support,directed=False)
    allowed=np.bincount(parts).argmax()
    keep&=parts[q[:,0]]==allowed
    ids,reduced=np.unique(q[keep],return_inverse=True)
    return ids,reduced.reshape(-1,4),keep


def solve():
    source=CP/'04_surface/view0_level1.npz'
    corrections=CP/'feedback'/OPT['version']/'delta.npy'
    settings=dict(geometry=digest(source),motion=digest(corrections),config=OPT,worker=digest(__file__))
    root=WORK/signature(None,settings,[])[:14]
    output=root/'sheet.npz'
    proof=root/'surface.json'
    if not proof.is_file():
        root.mkdir(parents=True,exist_ok=True)
        with np.load(source) as raw:
            v=raw['v'].astype(float)+np.load(corrections)
            q=raw['q']
        ids,quads,usable=patch(v,q)
        xyz=v[ids]
        x,y,z=xyz.T
        prior=np.c_[np.arctan2(x,z)*OPT['curvature_mm'],y]
        uv=flatten(xyz,quads,prior,OPT['relaxation'],OPT['iterations'])
        op,area=gradient(xyz,quads)
        values,sign=stretch(op,uv)
        lo,hi=OPT['stretch']
        bad=((sign<0.)|(values[:,0]>hi)|(values[:,1]<lo)).reshape(-1,2).any(1)
        strength=fade(xyz,quads,bad,OPT['fade_mm'])
        # The face mesh remains unchanged. Values outside the facial chart have zero influence.
        full=np.c_[np.arctan2(v[:,0],v[:,2])*OPT['curvature_mm'],v[:,1]]
        mask=np.zeros(len(v))
        full[ids]=uv
        mask[ids]=strength
        borders=q[~usable]
        mask[np.unique(borders)]=0.
        active=mask[q][usable].max(1)>0.
        span=area.reshape(-1,2).sum(1)
        weighted=span*mask[q][usable].mean(1)
        coverage=mask[q].mean(1)
        mean=v[q].mean(1)
        test={}
        for region,box in {'forehead':[0,42,62,92],'cheeks':[26,56,-21,12],
                      'bridge':[0,9,10,32],'ala':[10,18,-8,8]}.items():
            x1,x2,y1,y2=box
            ok=(abs(mean[:,0])>=x1)&(abs(mean[:,0])<x2)&(mean[:,1]>y1)&(mean[:,1]<y2)&usable
            test[region]=float(np.average(coverage[ok],weights=span[ok[usable]]))
        area_dense=float(weighted.sum())
        if (not np.isfinite(uv).all() or bad[active].any() or np.any(mask[borders])
                or area_dense<OPT['min_support_mm2'] or min(test['forehead'],test['cheeks'])<.68):
            raise ValueError('Insufficient supported surface '+str((area_dense,test)))
        ratios=values.reshape(-1,2,2)[active]
        temp=output.with_suffix('.pending.npz')
        np.savez_compressed(temp,photo=v.astype('f'),coords=full.astype('f'),weight=mask.astype('f'),faces=q)
        temp.replace(output)
        write(proof,dict(recipe=settings,chart=digest(output),valid_points=int((mask>0).sum()),
              faces=int(active.sum()),selected=len(quads),distorted=int(bad.sum()),tested=test,
              inverted_in_use=int((sign.reshape(-1,2)[active]<=0).sum()),area_mm2=area_dense,
              ratio_range=[float(ratios.min()),float(ratios.max())],
              p05_median_p95=np.percentile(ratios,[5.,50.,95.]).tolist()))
    result=read(proof)
    if result['chart']!=digest(output) or result['recipe']!=settings:
        raise ValueError('Unverified dermal chart')
    write(PAGE/'chart.json',dict(folder=root.relative_to(ROOT),proof=digest(proof),summary=result))
    return root,result


if __name__=='__main__':
    a,b=solve()
    print(a,{k:v for k,v in b.items() if k not in ('recipe','chart')})
