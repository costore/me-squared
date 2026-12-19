"""Contact native Curves against actual displaced sculpt triangles in millimetres."""
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from .common import CP,ROOT,read
from .lash_fit import revise


@njit(cache=True)
def _fan(q,num):
    offsets=np.zeros(num+1,np.int32)
    for key in q.ravel():
        offsets[key+1]+=1
    for i in range(1,len(offsets)):
        offsets[i]+=offsets[i-1]
    cursor=offsets.copy()
    adj=np.empty(q.size,np.int32)
    for i in range(len(q)):
        for j in range(4):
            index=q[i,j]
            adj[cursor[index]]=i
            cursor[index]+=1
    return offsets,adj


@njit(cache=True)
def _closest(p,a,b,c):
    ab=b-a
    ac=c-a
    ap=p-a
    d1=np.dot(ab,ap)
    d2=np.dot(ac,ap)
    if d1<=0 and d2<=0:
        return a
    bp=p-b
    d3=np.dot(ab,bp)
    d4=np.dot(ac,bp)
    if d3>=0 and d4<=d3:
        return b
    va=d1*d4-d3*d2
    if va<=0 and d1>=0 and d3<=0 and d1-d3>1.e-14:
        return a+np.float32(d1/(d1-d3))*ab
    cp=p-c
    d5=np.dot(ab,cp)
    d6=np.dot(ac,cp)
    if d6>=0 and d5<=d6:
        return c
    vb=d5*d2-d1*d6
    if vb<=0 and d2>=0 and d6<=0 and d2-d6>1.e-14:
        return a+np.float32(d2/(d2-d6))*ac
    vc=d3*d6-d5*d4
    if vc<=0 and d4-d3>=0 and d5-d6>=0 and d4-d3+d5-d6>1.e-14:
        return b+np.float32((d4-d3)/(d4-d3+d5-d6))*(c-b)
    total=max(1.e-19,va+vb+vc)
    return a+np.float32(vb/total)*ab+np.float32(va/total)*ac


@njit(cache=True)
def _distance(points,nearest,vertices,faces,offsets,adj,normals):
    gaps=np.empty(len(points),np.float32)
    for k in range(len(points)):
        p=points[k]
        best=1.e16
        projected=np.float32(0.)
        for j in nearest[k]:
            for m in range(offsets[j],offsets[j+1]):
                idx=faces[adj[m]]
                a=vertices[idx[0]]
                for t in range(2):
                    u=_closest(p,a,vertices[idx[1+t]],vertices[idx[2+t]])
                    delta=p-u
                    distance=np.dot(delta,delta)
                    if distance<best:
                        best=distance
                        projected=np.dot(delta,normals[nearest[k,0]])
        gaps[k]=projected
    return gaps


class Contact:
    def __init__(self,v,q,n):
        self.v=np.ascontiguousarray(v,dtype='f')
        self.q=np.ascontiguousarray(q,dtype='i')
        self.n=np.ascontiguousarray(n,dtype='f')
        self.fan=_fan(self.q,len(self.v))
        self.tree=cKDTree(self.v)

    def distance(self,sites):
        src=np.ascontiguousarray(sites,dtype='f').reshape(-1,3)
        _,near=self.tree.query(src,k=2,workers=6)
        d=_distance(src,near,self.v,self.q,*self.fan,self.n)
        return d.reshape(sites.shape[:-1]),self.n[near[:,0]].reshape(sites.shape)

    @classmethod
    def surface(cls,path):
        with np.load(path/'registered.npz') as m:
            return cls(np.load(path/'portrait_sculpt.npy'),m['q'],m['n'])


def stats(gaps):
    root,tip=gaps.T
    return dict(unattached=int((root>0.).sum()),submerged_tips=int((tip<0.).sum()),
                max_root_mm=root.max(),min_tip_mm=tip.min(),n=len(root),
                root_q_mm=np.percentile(root,[1,50,99]),tip_q_mm=np.percentile(tip,[1,50,99]))


def seat(p,contact,inset,tip,min_root,repeat):
    v=p.copy()
    d,n=contact.distance(v[:,[0,-1]])
    record=dict(before=stats(d))
    t=np.linspace(0.,1.,p.shape[1],dtype='f')[None,:,None]
    for k in range(repeat):
        bury=np.clip(d[:,0],-min_root,-inset)-d[:,0]
        lift=np.maximum(.0,tip-d[:,1])
        ids=np.flatnonzero((np.abs(bury)>.0015)|(lift>.0015))
        if len(ids)==0:
            break
        root=bury[ids,None,None]*n[ids,0:1]
        end=lift[ids,None,None]*n[ids,1:]
        # Smooth offsets are confined to their end of the guide.
        v[ids]+=(1.-t)**2.3*root + t**1.18*end
        d[ids],n[ids]=contact.distance(v[ids][:,[0,-1]])
    record.update(after=stats(d),peak_adjustment_mm=np.max(np.linalg.norm(p-v,axis=-1)))
    return v,record


def proposal(parent,folder,cfg,view):
    """Test both ends of every strand against the displaced sculpt. Embed exposed roots, recover occluded tips and preserve the original guide count."""
    opt=read(ROOT/'configs/anchor.json')
    data=Contact.surface(CP/cfg['material']['bake_dir'])
    def adjust(key,p,r):
        v,record=seat(p,data,*opt[key],opt['repeat'])
        return v,r,record
    info=revise(parent,folder,cfg,adjust)
    cfg['quality']=opt['samples']
    return dict(**info,options=opt,distance_method='Closest triangle in the face fans of the two nearest displaced vertices. Signed along the registered surface normal.')


def criterion(parent,folder,before,after):
    items=read(folder/'changes.json')['updates']['diagnostics']
    numbers={k:sum(q[k]['unattached']+q[k]['submerged_tips'] for q in items.values()) for k in ('before','after')}
    return numbers['after']<numbers['before']*.03,numbers
