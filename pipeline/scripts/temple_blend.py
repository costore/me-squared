"""Confine frontal coverage estimates to the visible temple and blend into the clipped side."""
import numpy as np
from . import temple_taper as t
from .common import ROOT,CP,digest,read,write
from .regions import smooth

OPT=dict(t.GRADE,**read(ROOT/'configs/temple-blend.json'))


def blend(p,r,d,w,response,mode,opt=OPT):
    values=np.asarray(mode,dtype=float)
    if (values.shape!=(6,) or not np.all(np.isfinite(values)) or not 0<=values[5]<=opt['max_support_log']
            or not np.all(np.isfinite(d)) or not np.all((w>=0)&(w<=1))):
        raise ValueError('Unbounded coverage transfer')
    if not values.any():
        return p.copy(),r.copy()
    a,b=opt['observed_mm']
    z0,z1=opt['rise_mm']
    z=abs(p[:,0,1]-opt['centre_mm'])
    height=w*smooth((z1-z)/(z1-z0))
    visible=height*smooth((d-a)/(b-a))
    q,s=t.apply(p,r,d,visible,values[:4],opt)
    radii=t.grade(s,response,visible,values[4],opt)
    # A compact cubic support for a small increase in shaft coverage towards the scalp.
    u,v,y=opt['support_mm']
    base=smooth((d-u)/(v-u))*smooth((y-d)/(y-v))*height
    base*=np.exp(-.5*(z/opt['height_sigma_mm'])**2)
    root=radii[:,0]
    corrected=np.clip(root*np.exp(base*values[5]),*opt['width_mm'])
    gain=np.where(base>0,corrected/root,1.)
    out=(radii*gain[:,None]).astype(r.dtype)
    stay=(visible==0)&(base==0)
    out[stay]=r[stay]
    return q,out


def bundle(src,lab,view,opt=OPT,verify=False):
    """Generate a batch of guide edits, or replay edits from unchanged curves."""
    from .anchor import Contact,stats
    from .temple_light import registry
    from .strand_bundle import package
    area,p,r,n=registry(src,opt)
    d=area['xy'][:,0]+opt['distance_mm'][0]
    section=next(r for r in t.f.tc.targets(view) if r['sign']==opt['sign'])
    response=t.f.image_prior(src,view,section,p,opt)
    scalp=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
    req=dict(input=digest(src/'portrait.blend'),photo=digest(src/'matched.png'),options=opt)
    records=[]
    moves=[]
    for mode in opt['modes']:
        q,s=blend(p,r,d,area['w'],response,mode,opt)
        clipped=scalp.distance(q[:,[0,-1]])[0][:,1]<opt['tip_floor']
        q[clipped],s[clipped]=p[clipped],r[clipped]
        result=stats(scalp.distance(q[:,[0,-1]])[0])
        shift=np.linalg.norm(q-p,axis=2).max(1)
        change=(shift>.001)|(np.abs(s[:,0]-r[:,0])>1.e-5)
        if (result['unattached'] or result['submerged_tips'] or not np.array_equal(q[:,0],p[:,0])
            or not (s>0.).all() or shift.max()>opt['max_shift_mm']+1.e-5 or change[d<-31].any()):
            raise t.f.Weak('Unprotected scalp roots or detached hair')
        moves.append((q,s))
        records.append(dict(contacts=result,max_shift_mm=shift.max(),protected=int(clipped.sum()),
                       changes=int(change.sum()),root_change=np.percentile(s[:,0]/r[:,0],[1,10,90,99])))
    samples,radii=map(np.stack,zip(*moves))
    asset=lab/'motion.npz'
    form=lab/'motion.json'
    if not verify and not form.exists():
        info=package(asset,n,area['ids'],samples,radii,opt['modes'])
        write(form,dict(info,records=records,request=req,sign=opt['sign']))
    data=read(form)
    if (data['request']!=req or data['digest']!=digest(asset)
         or CP/data['file']!=asset or data['initial']!=n or data['options']['options']!=opt['modes']):
        raise ValueError('Different temporal calibration')
    with np.load(asset) as z:
        if not (np.array_equal(z['ids'],area['ids']) and np.array_equal(z['points'],samples)
                and np.array_equal(z['radii'],radii)):
            raise ValueError('Hair diameter or direction differs from the measured recipe')
    return data


def study(src,lab,view):
    bundle(src,lab,view)
    return t.study(src,lab,view,OPT)


def proposal(parent,folder,cfg,view):
    """Limit the front camera's influence to visible hair. Add local shaft coverage on the side and test the result on three cameras, preserving the original attachment points."""
    if not (folder/'bench/decision.json').is_file():
        study(parent,folder/'bench',view)
    return t.create(parent,folder,cfg,view,'temple_blend',OPT)


def criterion(parent,folder,before,after):
    return t.metric(parent,folder,before,after,OPT)


def inspect(src,dst):
    from .analyze_photos import selected
    view=selected()[0]
    bundle(src,dst/'bench',view,verify=True)
    return t.recheck(src,dst,view,OPT)


def stage():
    from .native_selection import build
    return build('temple_grade','temple_blend',224,'blend',
       'temple_taper probe_temple_taper temporal_spacing temple_light hair_profile '
       'scalp_partition probe_scalp_partition temporal_crop falloff shaft_flow lash_fit strand_bundle '
       'optical_series coverage appearance_metrics complexion anchor studio publish render '
       'studio_sweep raster gloss sideburn labial_light',
       ['temple-blend','temple-taper','temple-grade','scalp-partition','temporal-spacing','falloff','studio','anchor'],
       criterion,inspect)


def main():
    from .native_pass import perform
    return perform('temple_grade','temple_blend','p224_blend',proposal,criterion,
                   'front face left45 right45 left90 right90 eye',t.f.Weak)


if __name__=='__main__':
    main()
