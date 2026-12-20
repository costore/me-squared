"""Measure actual hair emergence and redistribute fused exits without shifting the ends."""
import numpy as np
from scipy.spatial import cKDTree
from .common import CP,ROOT,read,write

OPT=read(ROOT/'configs/stubble.json')


def unit(p):
    return p/np.maximum(1.e-11,np.linalg.norm(p,axis=-1,keepdims=True))


def contacts(p,r,skin):
    d,n=skin.distance(p)
    if (d[:,0]>.0001).any() or (d[:,-1]<.0001).any():
        raise ValueError('Invalid hair endpoints relative to the skin')
    i=np.arange(len(p))
    b=(d>0.).argmax(1)
    a=b-1
    t=-d[i,a]/(d[i,b]-d[i,a])
    vector=p[i,b]-p[i,a]
    exit=p[i,a]+vector*t[:,None]
    normal=unit((1.-t[:,None])*n[i,a]+t[:,None]*n[i,b])
    tangent=unit(vector-normal*np.sum(normal*vector,axis=1,keepdims=True))
    return dict(xyz=exit,normal=normal,tangent=tangent,
                crossing=(a+t)/(p.shape[1]-1),radius=r[i,a]*(1.-t)+r[i,b]*t,
                repeat=int((np.diff(d>0.,axis=1).sum(1)>1).sum()))


def conflicts(c,options):
    x,r=c['xyz'],c['radius']
    cap=max(r.max()*2.1+options['minimum_ring_gap_mm'],options['minimum_distance_mm'])
    i,j=cKDTree(x).query_pairs(cap,output_type='ndarray').T
    v=x[i]-x[j]
    dist=np.linalg.norm(v,axis=1)
    gap=dist-r[i]-r[j]
    error=np.maximum(r[i]+r[j]+options['minimum_ring_gap_mm'],options['minimum_distance_mm'])-dist
    violation=gap<0.
    active=error>.0001
    audit=dict(collisions=int(violation.sum()),touching_fibres=len(np.unique(np.r_[i[violation],j[violation]])),
               within_collar=int(active.sum()),deepest_mm=float((-gap).max(initial=0.)),repeat=c['repeat'])
    return (audit,i[active],j[active],v[active],error[active])


def separate(p,r,skin,opt=OPT):
    # Contact in 3D, hence independent of camera and the direction of the key light.
    q=p.astype('d').copy()
    c=contacts(q,r,skin)
    before,*pairs=conflicts(c,opt)
    now=before
    rng=np.random.default_rng(opt['seed'])
    nsteps=0
    t=np.linspace(0.,1.,p.shape[1])[None]
    for _ in range(opt['iterations']):
        i,j,v,error=pairs
        if not len(i) or not now['collisions']:
            break
        nsteps+=1
        exact=np.linalg.norm(v,axis=1)<.0005
        v[exact]=rng.normal(size=(exact.sum(),3))
        normal=unit(c['normal'][i]+c['normal'][j])
        v=unit(v-normal*np.sum(normal*v,axis=1,keepdims=True))
        dz=np.zeros((len(p),3))
        denominator=c['radius'][i]+c['radius'][j]
        force=v*error[:,None]*1.061
        np.add.at(dz,i,force*(c['radius'][j]/denominator)[:,None])
        np.add.at(dz,j,-force*(c['radius'][i]/denominator)[:,None])
        dz-=c['normal']*np.sum(dz*c['normal'],axis=1,keepdims=True)
        dz/=np.maximum(1,np.bincount(np.r_[i,j],minlength=len(p)))[:,None]**.59
        # Preserve the measured tip and the final tangent. Hold the insertion angle at the root.
        t0=c['crossing'][:,None]
        weight=np.clip((1.-t)/np.minimum(1.-t0,opt['half_length']),0.,1.)
        weight=weight**2*(3.-2.*weight)
        delta=q+weight[:,:,None]*dz[:,None]-p
        length=np.linalg.norm(delta,axis=2).max(1)
        q=p+delta/np.maximum(1.,length/opt['maximum_reseat_mm'])[:,None,None]
        active=np.unique(np.r_[i,j])
        adjusted=contacts(q[active],r[active],skin)
        for key in ['xyz','normal','tangent','crossing','radius']:
            c[key][active]=adjusted[key]
        now,*pairs=conflicts(c,opt)
    q=q.astype(p.dtype)
    final=conflicts(contacts(q,r,skin),opt)[0]
    move=np.linalg.norm(q-p,axis=2).max(axis=1)
    info=dict(initial=before,final=final,passes=nsteps,max_mm=move.max(),
              changed=int(np.sum(move>.001)),quantiles_mm=np.percentile(move,[50,80,95,99]))
    return q,info


class PoorContact(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Separate coincident beard insertion points in millimetres using signed contact against the current sculpt. Preserve widths, pigment, shaft length controls and tips."""
    from .lash_fit import revise
    from .anchor import Contact
    from .camera import Camera
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    skin=Contact.surface(CP/cfg['material']['bake_dir'])
    def adjust(key,p,r):
        if key!='beard':
            return p,r,None
        try:
            v,info=separate(p,r,skin)
        except ValueError as e:
            if 'endpoints' in str(e):
                raise PoorContact(str(e)) from e
            raise
        info['max_motion_px']=np.linalg.norm(cam.project(v)-cam.project(p),axis=-1).max()
        write(folder/'ostia.json',info)
        if not info['initial']['collisions']:
            raise PoorContact('No overlapping exits')
        return v,r,info
    table=revise(parent,folder,cfg,adjust)
    cfg['quality']=OPT['samples']
    return dict(operations=table,controls=OPT,method='Overlap of circular cross-sections where the piecewise guide pierces the displaced skin. This does not count collisions between free tips.')


def compare(parent,folder,before,after,opt=OPT):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .filament_fit import decision_mask
    from .complexion import consistency
    view=selected()[0]
    src=view['rgb'].astype('f')/255.
    use=decision_mask(view,'beard')>.55
    diff=[abs(src-load_rgb(p/'matched.png',src.shape[1::-1]))[use].mean()*255. for p in (parent,folder)]
    detail=consistency(parent,folder,before,after,['beard'])
    d=detail['delta_e'][:,0]
    e=detail['regional'][:,0]
    return (diff[1]<diff[0]+opt['rgb_tolerance'] and d[1]<d[0]+opt['color_tolerance'] and
            e[1]<e[0]+opt['feature_tolerance']),dict(local_rgb_mae=diff,**detail)


def criterion(parent,folder,before,after):
    ok,detail=compare(parent,folder,before,after)
    row=read(folder/'ostia.json')
    a,b=row['initial'],row['final']
    ratio=(a['collisions']-b['collisions'])/a['collisions']
    return (ok and ratio>=OPT['required_reduction'] and b['repeat']<=a['repeat']),dict(
           proportional_reduction=ratio,contacts=row,**detail)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .feedback import WORK
    parent=WORK/read(WORK/'ear_hook.json')['best']
    cfg=read(parent/'params.json')
    reason='' if 'beard' in cfg['optical_scene'].get('filament',{}) else 'No registered beard'
    search(sys.modules[__name__],'ear_hook','stubble','p119_stubble','face front right45 bare_face',reason,
           errors=(PoorContact,))
