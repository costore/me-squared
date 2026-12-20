"""Fit an independent local metric over the nasal dome. Preserve the full face in all other regions."""
from itertools import product
import numpy as np
from . import skin_chart as a
from .common import ROOT,read,write,digest
from .journal import signature

OPT=read(ROOT/'configs/nasal-chart.json')


def fuse(left,right):
    if left.shape!=right.shape or not np.isfinite([left,right]).all() or min(left.min(),right.min())<0. or max(left.max(),right.max())>1.:
        raise ValueError('Invalid support')
    fb=right*(1.-left)**2
    return np.maximum(left,right),fb/np.maximum(1.e-12,left+fb)


def value(ala,dome):
    if not (0.<=ala<=1. and 0.<=dome<=1.):
        raise ValueError('Invalid surface coverage')
    return .5*(ala+dome)+min(ala,dome)


def fit(v,q,seq):
    base,cy,cz,limit=seq
    opt=dict(a.OPT,envelope=[base,*OPT['bounds']],orientation_center=[0.,cy,cz],orientation_limit=limit)
    ids,quads,usable=a.patch(v,q,opt)
    xyz=v[ids]
    x,y,z=xyz.T
    r,s,t=OPT['initial_scale']
    seed=np.c_[r*np.arctan2(x,z-OPT['origin']),y+s*(z-t)]
    uv=a.flatten(xyz,quads,seed,OPT['joint'],OPT['steps'])
    op,area=a.gradient(xyz,quads)
    sizes,sign=a.stretch(op,uv)
    ratio=OPT['ratio']
    bad=((sign<0.)|(sizes[:,1]<1./ratio)|(sizes[:,0]>ratio)).reshape(-1,2).any(1)
    band=a.fade(xyz,quads,bad,OPT['relax_mm'])
    weight=np.zeros(len(v))
    weight[ids]=band
    weight[np.unique(q[~usable])]=0.
    coords=np.zeros((len(v),2))
    coords[ids]=uv
    active=(weight[q[usable]].max(1)>0.)
    if bad[active].any() or np.any(weight[q[~usable]]) or not np.isfinite(uv).all():
        raise ValueError('Discontinuous perinasal coverage')
    span=sizes.reshape(-1,2,2)[active]
    return coords,weight,dict(faces=int(active.sum()),selected=len(usable.nonzero()[0]),
               range=[float(span.min()),float(span.max())],p05_median_p95=np.percentile(span,[5,50,95]).tolist(),
               sum_mm2=float(np.sum(area.reshape(-1,2).sum(1)*weight[q[usable]].mean(1))))


def solve():
    root,original=a.solve()
    source=root/'sheet.npz'
    plan=dict(source=original['chart'],recipe=OPT,solver=digest(__file__))
    folder=root/('alar-'+signature(None,plan,[])[:12])
    proof=folder/'registration.json'
    output=folder/'fields.npz'
    if not proof.exists():
        folder.mkdir(parents=True,exist_ok=True)
        with np.load(source) as file:
            v,q,primary,points=[file[k] for k in ['photo','faces','weight','coords']]
        v=v.astype(float)
        ids,faces,chosen=a.patch(v,q)
        span=a.gradient(v[ids],faces)[1].reshape(-1,2).sum(1)
        x,y,z=v[q[chosen]].mean(1).T
        areas=[]
        for x1,x2,y1,y2 in OPT['target']:
            check=(abs(x)>=x1)&(abs(x)<x2)&(y>y1)&(y<y2)
            areas.append((q[chosen][check],span[check]))
        def coverage(w):
            return [float(np.average(w[c].mean(1),weights=g)) for c,g in areas]
        limits=OPT['range']
        table=[]
        best=-1
        for seq in product(*(limits[k] for k in ('low','center_y','center_z','minimum_cosine'))):
            uv,w,rec=fit(v,q,seq)
            overlay,mix=fuse(primary,w)
            amounts=coverage(overlay)
            score=value(*amounts)
            row=dict(values=list(seq),score=score,coverage=amounts,measurement=rec)
            table.append(row)
            if score>best:
                best=score
                chosen_row=row
                data=dict(global_uv=points,nasal_uv=uv.astype('f'),mesh=q,photo=v.astype('f'),
                   gate=overlay.astype('f'),crossfade=mix.astype('f'))
        if any(x<y for x,y in zip(chosen_row['coverage'],OPT['minimum'])):
            raise ValueError('No reliable nasal parameterization')
        temp=output.with_suffix('.pending.npz')
        np.savez_compressed(temp,**data)
        temp.replace(output)
        write(proof,dict(input=plan,sha=digest(output),previous=coverage(primary),selected=chosen_row,choices=table))
    status=read(proof)
    if status['input']!=plan or digest(output)!=status['sha']:
        raise ValueError('Changed tissue coordinates')
    write(a.PAGE/'nasal.json',dict(folder=folder.relative_to(ROOT),fields=status['sha'],proof=digest(proof),
                                 previous=status['previous'],selected=status['selected']))
    return folder,status


if __name__=='__main__':
    folder,state=solve()
    print(folder,state['selected'],flush=True)
