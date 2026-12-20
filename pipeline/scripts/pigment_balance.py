"""Refine a spatial PBR update with its measured residual from a second illumination."""
import numpy as np
from . import soft_skin as ss
from .common import CP,ROOT,read,write,digest
from .regions import srgb
from .irradiance import display

WORK=CP/'feedback'
FIRST=WORK/'p168_field'
OPT=read(ROOT/'configs/pigment-balance.json')


def updated(initial,measured,response,field,opt=OPT):
    """Damped, bounded local secant correction. Predict the actual last render at its applied step."""
    if (initial.shape!=measured.shape or initial.shape!=response.shape[:3] or
        field.shape!=(*initial.shape[:2],8) or response.shape!=(*initial.shape,8)
        or not all(np.isfinite(v).all() for v in [initial,measured,response,field])):
        raise ValueError('Invalid paired response')
    est=np.einsum('hwck,hwk->hwc',response,field)
    residual=measured-initial-est
    denom=np.sum(field**2,-1)+opt['response_floor']
    v=opt['jacobian_fraction']*field/denom[...,None]
    r=residual[...,None]*v[:,:,None,:]
    limit=opt['correction_radius']*np.maximum(.021,abs(response))
    jac=response+np.clip(r,-limit,limit)
    return measured-np.einsum('hwck,hwk->hwc',jac,field),jac


def rank(photo,rgb,studio,neutral,w,held,px):
    # No measurements from the validation split enter profile selection.
    blank=np.where(held[...,None],rgb,photo)
    result=ss.compare(rgb,blank,studio,neutral,w,held,px)
    return {k:result[k] for k in ['fit','studio','chroma']}


def choose(trials,start,opt=OPT):
    base=trials[0]
    def better(q):
        return (q['fit']<=min(base['fit']*(1.+opt['training_backslide']),
                      start['fit']*(1.-opt['minimum_training_gain'])) and
              q['studio']<base['studio']*(1.-opt['improve_studio']) and
              q['chroma']<base['chroma']*(1.-opt['improve_chroma']))
    def score(k):
        row=trials[k]
        return row['fit']+opt['studio_weight']*row['studio']+opt['chroma_weight']*row['chroma']
    return min([0]+[k for k,row in enumerate(trials) if better(row)],key=score)


def approve(start,base,new,opt=OPT):
    return (choose([base,new],start,opt)==1 and new['held']<min(
             base['held']*(1.+opt['max_holdout_increase']),start['held']) and
           new['detail']<=base['detail']*opt['detail_ratio'])


def apply(base,target,w,step,opt=OPT):
    if not 0.<=step<=1.:
        raise ValueError('Invalid fraction of the measured step')
    maximum=np.array(ss.OPT['bound'],'f')
    val=base+np.clip(step*(target-base),-opt['max_delta'],opt['max_delta'])
    return np.clip(val,-maximum,maximum)*(w>0.)[...,None]


def pass_pair(pair,whole,opt=OPT):
    first,source,edited=whole
    return bool(approve(*pair,opt) and
        edited['held']<min(first['held'],source['held']*(1.+opt['max_holdout_increase'])) and
        edited['fit']<min(first['fit'],source['fit']*(1.+opt['training_backslide'])) and
        edited['detail']<source['detail']*opt['detail_ratio'])


def earlier():
    base=read(WORK/'soft_skin.json')
    return WORK/base['initial']


def measurements(view):
    path=FIRST/'measured'
    estimate=read(FIRST/'estimate.json')
    rect=estimate['rect']
    cam=estimate['camera']
    control=ss.measure(path/'capture',rect,cam)
    portrait=ss.measure(path/'portrait',rect,dict(gamma=1.,exposure=0.))
    neutral=srgb(portrait['neutral'])
    cap=ss.images(FIRST/'confirm/new/capture',rect,[0])[0]
    studio=ss.images(FIRST/'confirm/new/portrait',rect,[0])[0]
    _,photo,px=ss.sites(FIRST,view,rect)
    with np.load(FIRST/'response.npz') as z:
        w,held,trial=z['w'],z['held'],z['field']
    return dict(rect=rect,cam=cam,px=px,w=w,held=held,field=trial,
               control=control,portrait=portrait,photo=photo,neutral=neutral,
               first=[display(cap,**cam)[0],srgb(studio)])


def predict(data,parent,folder,opt=OPT):
    source=earlier()
    if parent not in (source,FIRST):
        raise ValueError('Unexpected parent for a calibrated update')
    cap=data['control']
    studio=data['portrait']
    trial=data['field']
    base=trial if parent==FIRST else np.zeros_like(trial)
    a,b=data['first']
    z1,j1=updated(cap['rgb'],a,cap['jacobian'],trial,opt)
    z2,j2=updated(studio['rgb'],b,studio['jacobian'],trial,opt)
    pigment=.5*(cap['albedo']+studio['albedo'])
    photo,w,held,px,neutral=[data[k] for k in ('photo','w','held','px','neutral')]
    def evaluate(u,v):
        return rank(photo,np.clip(u,0.,1.),np.clip(v,0.,1.),neutral,w,held,px)
    before=evaluate(cap['rgb'],studio['rgb'])
    previous=evaluate(a,b)
    scores=[previous if parent==FIRST else before]
    options=[dict(label='unchanged',step=0.)]
    winner=0
    selected=base
    for i,(tau,lum,chroma,radius,ratio) in enumerate(opt['brackets']):
        args=dict(ss.OPT,prior_strength=tau,intrinsic=[lum,chroma],radius=radius,relighting=ratio)
        prior=ss.prior(pigment,w,px,args)
        target=ss.solve(j1,j2,photo-z1,w,held,prior,px,args)
        for t in opt['step_widths']:
            field=apply(base,target,w,t,opt)
            new=evaluate(z1+np.einsum('hwck,hwk->hwc',j1,field),
                         z2+np.einsum('hwck,hwk->hwc',j2,field))
            scores.append(new)
            options.append(dict(label=i,step=t,settings=opt['brackets'][i]))
            k=choose(scores,before,opt)
            if k!=winner:
                winner=k
                selected=field
        print('Pigment balance',i+1,'best',winner,scores[winner],flush=True)
    record=dict(origin=source.name,parent=parent.name,observed=FIRST.name,start=before,first=previous,
                scores=scores,options=options,winner=winner,rect=data['rect'],camera=data['cam'],
                response=digest(FIRST/'response.npz'),assay=digest(FIRST/'estimate.json'))
    write(folder/'estimate.json',record)
    if winner>0:
        np.savez_compressed(folder/'response.npz',field=selected,w=w,held=held)
    return record


def proposal(parent,folder,cfg,view):
    """Fit a second response to actual relighting residuals. Improve low-frequency colour under a different physical light within a small training-error budget."""
    from .ray_map import install
    original=earlier()
    report=predict(measurements(view),parent,folder)
    if report['winner']==0:
        raise ss.Insufficient('No relighting gain within the photographic tolerance')
    for p in {parent,original}:
        install(p,folder,src=FIRST/'rays')
    old=read(original/'params.json')
    # Express the accumulated edit relative to the original calibrated maps.
    # This avoids multiplying two changes into the same pigment texel.
    cfg['material']=old['material']
    spec=ss.transfer(original,folder,ss.source_model(),cfg,report['rect'])
    cfg.update(native=dict(surface_response=spec),quality=OPT['samples'])
    return dict(first=FIRST.name,applied=report['options'][report['winner']],transfer=spec,study=report)


def criterion(parent,folder,before,after):
    from .feedback import load_rgb
    from .analyze_photos import selected
    from .complexion import consistency
    from .generate_textures import png
    view=selected()[0]
    src=earlier()
    data=measurements(view)
    x,y,r,b=data['rect']
    photo,neutral,w,held,px=[data[k] for k in ('photo','neutral','w','held','px')]
    def measure(rgb,studio):
        return ss.compare(rgb,photo,studio,neutral,w,held,px)
    previous=data['first'] if parent==FIRST else [data['control']['rgb'],data['portrait']['rgb']]
    paths=[src,parent,folder]
    current=[]
    check=[]
    for label in ['capture','portrait']:
        record,request=ss.check_proof(parent,FIRST/'confirm/new' if parent==FIRST else FIRST/'measured',view,label)
        item,doc=ss.check_proof(folder,folder/'confirm/new',view,label,record['device']=='CPU')
        if not ss.compatible(record,item,request,doc):
            # The device may have fallen back. Remeasure each member of the pair on CPU.
            values,proof=ss.pair(parent,folder,view,label,None)
            values=[display(v,**data['cam'])[0] if label=='capture' else srgb(v) for v in values]
            previous[int(label=='portrait')]=values[0]
            current.append(values[1])
        else:
            value=ss.images(folder/'confirm/new'/label,data['rect'],[0])[0]
            current.append(display(value,**data['cam'])[0] if label=='capture' else srgb(value))
            proof=[record,item]
        check.append(proof)
    comparisons=[[data['control']['rgb'],data['portrait']['rgb']],previous,current]
    paired=[measure(*z) for z in comparisons]
    full=[measure(load_rgb(path/'matched.png')[y:b,x:r],studio)
          for path,(_,studio) in zip(paths,comparisons,strict=True)]
    png(folder/'double-light.png',np.vstack([np.hstack(z) for z in zip(*comparisons,strict=True)]),16)
    diag=consistency(parent,folder,before,after,['skin','forehead','periocular','nose','cheek_left','cheek_right'])
    colour=[row['regions']['skin']['delta_e76'] for row in (before,after)]
    d,s,m=diag['dino'],diag['aligned'],diag['regional']
    ok=(pass_pair(paired,full) and d[1]<d[0]*OPT['dino'] and s[1]>s[0]-OPT['shared'] and
        np.all(m[1]<=m[0]*OPT['regional']) and colour[1]<=colour[0]*OPT['full_skin'])
    return bool(ok),dict(paired=paired,full=full,colour=colour,controls=check,**diag)


def main():
    from .revision import search
    ready=(FIRST/'changes.json').is_file() and (FIRST/'response.npz').exists()
    search('soft_skin','pigment_balance','p169_chromatics',proposal,criterion,
           'front left45 right45 face bare_face skin','' if ready else 'No dual-rig reference calibration',
           errors=(ss.Insufficient,))


if __name__=='__main__':
    main()
