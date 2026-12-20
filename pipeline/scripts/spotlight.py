"""Sparse inverse fitting of directional downlights and low-frequency fill."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2 as cv
import numpy as np
from .common import CP,ROOT,read,write,digest
from .feedback import WORK,load_rgb
from .practicals import sections,scan,to_linear,to_display
from .irradiance import display as encode
from .transport import LUMA

OPT=read(ROOT/'configs/spotlight.json')
LAB=CP/'26_incident'


def lamp(azimuth,elevation,distance,diameter,degrees,focus,normalize=True):
    a,b=np.deg2rad([azimuth,elevation])
    spread=np.deg2rad(degrees)
    if not (distance>0. and diameter>0. and 0.<spread<=np.pi):
        raise ValueError('Nonphysical spotlight')
    direction=np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
    position=np.asarray(focus)+distance*direction
    # Keep the approximate axial irradiance similar during the first sweep.
    # Throughput is later measured in linear radiance, not assumed from this rule.
    weight=np.sin(spread*.5)**2/3. if normalize else 1.
    return dict(position=position.tolist(),target=list(focus),diameter=float(diameter),
                 energy=float(20.*distance**2*weight),spread=float(spread))


def bank(opt):
    return [lamp(*row[:-1],opt['targets'][row[-1]]) for row in opt['measurements']]


def group(lamps):
    buckets={}
    for i,d in enumerate(lamps):
        if d['position'] is None:
            key='world'
        else:
            v=np.asarray(d['position'])-d['target']
            theta=np.rad2deg(np.arctan2(v[2],np.linalg.norm(v[:2])))
            size=d['diameter']/np.linalg.norm(v)
            if theta<21.:
                key='lower' if theta<.0 else 'side'
            else:
                key=('left' if v[0]<0 else 'right')+('soft' if size>.24 else 'direct')
        buckets.setdefault(key,[]).append(i)
    return list(buckets.values())


def restore(gains,original,blocks,candidates):
    if len(gains)!=len(blocks)+len(candidates) or np.min(gains)<0 or not np.isfinite(gains).all():
        raise ValueError('Invalid light powers')
    mapping={i:k for k,g in enumerate(blocks) for i in g}
    lamps=[]
    for i,source in enumerate(original+candidates):
        if i<len(original):
            factor=gains[mapping[i]]
        else:
            factor=gains[len(blocks)+i-len(original)]
        color=np.asarray(source.get('color',[1.]*3))*factor
        intensity=color.max()*source['energy']
        if intensity<1.e-8:
            continue
        lamps.append(dict(source,color=(color/color.max()).tolist(),energy=float(intensity),
                          path='%02d.exr'%len(lamps)))
    return lamps


def log_profile(y,u,additive=.039):
    """Mean contrast of the flanking skin relative to an observed trace."""
    values=np.log(np.maximum(.00001,y+additive))
    return values[:,abs(u)>.69].mean(1)-values[:,abs(u)<.23].mean(1)


def sample_profile(view,size):
    scale=size[0]/view['rgb'].shape[1]
    return sections(view['ann']['cast_shadow_bands'],scale)


def capture(parent,folder=LAB,opt=OPT):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    lights=read(parent/'params.json')['light']['calibrated']
    groups=group(lights)
    entry=dict(source=parent.name,scene=digest(parent/'portrait.blend'),settings=opt,original=lights,
                  emitters=bank(opt),blocks=groups)
    spec=folder/'lights.json'
    if spec.exists() and read(spec)!=entry:
        raise ValueError('Cannot resume an unrelated light sweep')
    write(spec,entry)
    status=folder/'results.json'
    if not status.exists():
        blender('directional-lamps','probe_spot',folder,file=parent/'portrait.blend',log=folder/'lamps.log')
    if read(status)['spec']!=digest(spec):
        raise ValueError('Stale lamp measurements')
    return entry


def beam_loss(x,pack,prior,gamma0,exposure,pressure):
    """Analytic derivative of linear transport, sensor curve and signed log shadow contrast."""
    from .irradiance import spectrum,pseudo_huber,profiles
    values=x[:-1].reshape(-1,4)
    gamma=x[-1]
    beams,pull=spectrum(values,.196)
    n=len(pack['points'])
    image=pack['fixed']+np.einsum('nci,ic->nc',pack['field'],beams)
    display,jac=encode(image,gamma,exposure)
    residual=display-pack['reference']
    weight=pack['points'][:,None]/3.
    broad,bg=pseudo_huber(residual[:n],weight,.048)
    shape=pack['arc_weight'].shape
    yp=(display[n:]@LUMA).reshape(shape)
    yt=(pack['reference'][n:]@LUMA).reshape(shape)
    mask=pack['arc_weight']
    logarithm=np.log((yp+.093)/(yt+.093))
    # The log contrast and its absolute counterpart constrain shadow depth
    # independently of the luminance of the underlying cheek.
    a,da=profiles(logarithm,mask,pack['u'])
    b,db=profiles(yp-yt,mask,pack['u'])
    gradient=np.concatenate([bg,pressure*(.236*da/(yp+.093)+.58*db).reshape(-1,1)*LUMA])
    dg=-np.sum(gradient*display*np.log(np.maximum(display,1.e-6)))/gamma
    optical=gradient*jac
    # Include a penalty before clipping, where a clamped display gradient would vanish.
    sat=np.maximum(0.,image[:n]*2.**exposure-.935)
    excess=.316*np.sum(weight*sat**2)
    optical[:n]+=.632*(2.**exposure)*weight*sat
    dm=np.einsum('nci,nc->ic',pack['field'],optical)
    flag=(prior[:,0:1]==0.)
    regular=.000117-.000073*flag
    prior_cost=np.sum(regular*(beams-prior)**2)
    coeff=pull(dm+2.*regular*(beams-prior))
    color=.0000084
    prior_cost+=color*np.sum(values[:,1:]**2)
    coeff[:,1:]+=2.*color*values[:,1:]
    l1=.000031*flag[:,0]
    coeff[:,0]+=l1
    prior_cost+=np.dot(l1,values[:,0])
    prior_cost+=.00136*(gamma-gamma0)**2
    dg+=.00272*(gamma-gamma0)
    return (broad+pressure*(.236*a+.58*b)+prior_cost+excess),np.r_[coeff.ravel(),dg]


def strongest(power,reserved,limit):
    keys=list(range(reserved))
    scores=power[reserved:].mean(1)
    return keys+[int(i+reserved) for i in np.argsort(-scores)[:limit] if scores[i]>.004]


def control_score(reference,frame,visibility,hold,xy,profile_weight,u,px):
    from .regions import blur
    from .practicals import darkness
    def read_line(y):
        return scan(blur(y,px*1.55),xy)
    weight=hold*visibility
    def avg(z):
        return np.average(z,weights=weight)
    color=frame-reference
    diff=color@LUMA
    a,b=map(read_line,[reference@LUMA,frame@LUMA])
    mass=profile_weight.mean(1)
    line=lambda t:np.average(abs(t),weights=mass)
    depth=line(darkness(a,u)-darkness(b,u))
    contrast=line(log_profile(a,u)-log_profile(b,u))
    slope=np.average(np.abs(np.gradient(a-b,axis=1)),weights=profile_weight)
    tone=avg(abs(color).mean(2))
    tint=avg(abs(color-diff[:,:,None]).mean(2))
    broad=avg(abs(blur(diff,7.32*px)))
    clip=avg(np.maximum(.0,frame.max(2)-np.maximum(.922,reference.max(2)))**2)/.08**2
    shadow=.47*depth+.21*contrast+.54*slope
    return dict(absolute=tone,broad=broad,chroma=tint,clip=clip,contrast=contrast,
          depth=depth,slope=slope,shadow=shadow,loss=tone+.375*broad+.47*tint+.524*shadow+.186*clip)


def solve(data,initial,camera,pressure,opt):
    from .irradiance import spectrum
    from scipy.optimize import minimize
    def fit(subset,start):
        records=dict(data,field=np.ascontiguousarray(data['field'][:,:,subset],dtype='d'))
        prior=initial[subset]
        def loss(x):
            val,g=beam_loss(x,records,prior,camera['gamma'],camera['exposure'],pressure)
            return val*1.e4,g*1.e4
        bound=[]
        for k in prior:
            bound+=([(.14,1.43)] if k[0]>.5 else [(0.,1.61)])
            bound.extend([(-1.,1.)]*3)
        bound.append((max(.50,camera['gamma']-.042),min(1.1,camera['gamma']+.034)))
        result=minimize(loss,start,method='L-BFGS-B',jac=True,bounds=bound,
            options=dict(maxiter=opt['iterations'],gtol=1.e-6,maxcor=16,ftol=1.e-11))
        if not np.isfinite(result.fun):
            raise ValueError('No finite lamp configuration')
        gains=np.zeros_like(initial)
        coeff=result.x[:-1].reshape(-1,4)
        gains[subset]=spectrum(coeff,.196)[0]
        return gains,coeff,dict(gamma=result.x[-1],termination=str(result.message),
            cost=result.fun/1.e4,iterations=result.nit,converged=bool(result.success),subset=subset)
    start=np.c_[initial[:,0],np.zeros_like(initial)]
    a,coeff,report=fit(list(range(len(initial))),np.r_[start.ravel(),camera['gamma']])
    active=strongest(a,int((initial[:,0]>.5).sum()),opt['cap_keys'])
    power,_,check=fit(active,np.r_[coeff[active].ravel(),report['gamma']])
    return power,dict(loose=report,restricted=check)


def prepare(view,scene,opt):
    """Use fixed, disjoint blocks in the face and fixed strips along each indicated shadow."""
    from .practicals import targets
    from .shadow_rays import traces
    size=scene.shape[1::-1]
    w,h=size
    px=view['row']['face_width_px']/710.*w/view['rgb'].shape[1]
    target=cv.resize(view['rgb'].astype('f')/255.,size,interpolation=cv.INTER_AREA)
    xy,confidence,u,_=sample_profile(view,size)
    broad,region,detail,guard=targets(view,size)
    y,x=np.ogrid[:h,:w]
    side=opt['detail_block']
    hold=(x//side+2*(y//side))%8==5
    profile=np.arange(len(xy))
    arc=((profile//4)%6==1)
    # Hide all four bilinear corners of a check profile from the broad fit.
    pts=np.floor(xy[arc]).astype('i').reshape(-1,2)
    for sx,sy in ((0,0),(0,1),(1,0),(1,1)):
        hold[(pts[:,1]+sy).clip(0,h-1),(pts[:,0]+sx).clip(0,w-1)]=True
    sampling=confidence*scan(guard,xy)
    start=0
    for j,section in enumerate(traces(view)):
        stop=start+len(section['coords'])
        # The right-of-image diagonal has two visible shoulders. It carries the
        # most spatial information. Unresolved temple observations have less.
        sampling[start:stop]*=[2.518,.82,1.13,.48,.62][min(j,4)]
        start=stop
    surface=broad+.224*detail+.884*region
    a=surface*(~hold)
    possible=np.flatnonzero(a>.07)
    prob=np.sqrt(a.ravel()[possible].astype('d'))
    picks=np.random.default_rng(opt['seed']).choice(possible,min(len(possible),opt['training_sites']),
                       replace=False,p=prob/prob.sum())
    q=a.ravel()[picks].astype('d')
    return dict(visible=surface,tile=hold,check=arc,px=px,target=target,arcs=xy,u=u,strip=sampling,
              sites=picks,weights=q/q.sum())


def exposures(folder):
    from .ray_map import exposure
    spec=folder/'lights.json'
    schedule=read(spec)
    measured=read(folder/'results.json')
    if measured['spec']!=digest(spec):
        raise ValueError('Invalid illumination study')
    images=[]
    for i,rec in enumerate(measured['measurements']):
        file='%02d'%i
        if rec['sha']!=digest(folder/(file+'.exr')) or rec['spec']!=digest(spec):
            raise ValueError('Invalid incident light exposure')
        image=exposure(folder,file)
        if not np.isfinite(image).all():
            raise ValueError('Invalid radiance')
        images.append(image)
    fixed=images.pop(0)
    if len(images)!=len(schedule['blocks'])+len(schedule['emitters']):
        raise ValueError('Missing incident light profile')
    gains=np.zeros((len(images),3))
    gains[:len(schedule['blocks'])]=1.
    return fixed,np.stack([np.maximum(a-fixed,0.) for a in images],axis=-1),gains,schedule


def organize(data,source,fields):
    """The photographic colour of no held-out site is used to form the design matrix."""
    xy=data['arcs'][~data['check']]
    def gather(array):
        points=array.reshape(-1,*array.shape[2:])[data['sites']]
        profile=scan(array.reshape(*array.shape[:2],-1),xy).reshape(-1,*array.shape[2:])
        return np.concatenate([points,profile]).astype('d')
    return dict(points=data['weights'],arc_weight=data['strip'][~data['check']],u=data['u'],
        field=gather(fields),fixed=gather(source),reference=gather(data['target']))


def rank(start,rows,opt):
    allowed=[record for record in rows if record['shadow']<start['shadow']
             and record['absolute']<start['absolute']*opt['guard']
             and record['chroma']<start['chroma']*1.067 and record['clip']<start['clip']+.01]
    def trade(r):
        return (r['loss']+max(.0,r['broad']-start['broad'])*.38+
                opt['principal']*r['depth']+.198*max(.0,r['chroma']-start['chroma']))
    return min(allowed or rows,key=trade)


def solve_lamps(parent,folder,view,opt=OPT,experiment=LAB):
    from .irradiance import rebase
    from .generate_textures import png
    from .regions import blur
    cv.setNumThreads(6)
    camera=read(parent/'params.json')['camera']
    fixed,field,prior,plan=exposures(experiment)
    data=prepare(view,fixed,opt)
    size=fixed.shape[1::-1]
    existing=load_rgb(parent/'matched.png',size)
    ref=load_rgb(WORK/plan['source']/'matched.png',size)
    ref_cam=read(WORK/plan['source']/'params.json')['camera']
    origin=fixed+np.einsum('hwci,ic->hwc',field,prior.astype('f'))
    rendered=to_display(origin,ref_cam['gamma'],ref_cam['exposure'])
    error=np.average(abs(rendered-ref).mean(2),weights=data['visible'])
    if error>.086:
        raise ValueError('Lamp groups did not reproduce the reference exposure')
    # Skin adjustments made after this measurement are kept in the differential
    # baseline. Require a new sweep if the actual source positions change.
    if plan['original']!=read(parent/'params.json')['light']['calibrated']:
        raise ValueError('Lamp directions changed since acquisition')
    base=to_linear(existing,camera['gamma'],camera['exposure'])
    constant,J=rebase(fixed,field,prior.astype('f'),base)
    system=organize(data,constant,J)
    predictions=folder/'contenders'
    predictions.mkdir(exist_ok=True)
    valid=data['check']
    def control(frame):
        return control_score(data['target'],frame,data['visible'],data['tile'],
            data['arcs'][valid],data['strip'][valid],data['u'],data['px'])
    status=dict(source=digest(parent/'matched.png'),lab=digest(experiment/'results.json'),options=opt)
    initial=control(existing)
    rows=[]
    for i,x in enumerate(opt['fit_pressure']):
        report=predictions/('%02d.json'%i)
        if report.is_file() and read(report)['settings']==status:
            rows.extend(read(report)['rows'])
            continue
        gains,stats=solve(system,prior,camera,x,opt)
        trial=[]
        for j,t in enumerate(opt['incoming_gain']):
            values=np.maximum(.0,(1.-t)*prior+t*gains)
            gamma=camera['gamma']*(1.-t)+stats['restricted']['gamma']*t
            delta=np.einsum('hwci,ic->hwc',J,values.astype('f'))
            photo=to_display(np.maximum(.0,constant+delta),gamma,camera['exposure'])
            trial.append(dict(i=i,j=j,weight=x,mix=t,gamma=gamma,**control(photo),gain=values))
            png(predictions/('%02d_%d.png'%(i,j)),photo)
        rows+=trial
        write(report,dict(settings=status,rows=trial,solution=stats))
        print('Spotlight',x,[(round(r['absolute'],4),round(r['depth'],4)) for r in trial],flush=True)
    choice=rank(initial,rows,opt)
    lamps=restore(np.array(choice['gain']),plan['original'],plan['blocks'],plan['emitters'])
    config=dict(settings=status,initial=initial,selected=choice,lamps=lamps,
          group_reconstruction_mae=error,selected_count=sum('spread' in lamp for lamp in lamps),
          proxies='Neighbouring exposure only. Final decision always uses a fresh complete Cycles frame.')
    np.savez(folder/'support.npz',surface=data['visible'],hold=data['tile'],xy=data['arcs'][valid],
             profile=data['strip'][valid],u=data['u'])
    write(folder/'directions.json',config)
    return config


def proposal(parent,folder,cfg,view):
    """Fit a sparse set of narrow downlights with physical angular spread and reweight grouped bounce sources. Train on signed absolute and log contrasts across projected frame shadows. Evaluate on separate traces, skin regions and full-image exposure."""
    origin=WORK/read(WORK/'cuticle.json')['best']
    if read(origin/'params.json')['light']['calibrated']!=cfg['light']['calibrated']:
        origin=parent
    capture(origin,LAB,OPT)
    record=folder/'directions.json'
    if not record.exists():
        solve_lamps(parent,folder,view)
    spec=read(record)
    if spec['settings']['source']!=digest(parent/'matched.png'):
        raise ValueError('Directional lighting parent has changed')
    cfg['light']['calibrated']=spec['lamps']
    cfg['camera']['gamma']=spec['selected']['gamma']
    apertures=[dict(index=i,value=s['spread']) for i,s in enumerate(spec['lamps']) if 'spread' in s]
    cfg['optical_scene'].setdefault('detailed',{})['angular']=apertures
    cfg['quality']=OPT['samples']
    return spec


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .rim_section import score_shadow
    v=selected()[0]
    with np.load(folder/'support.npz') as f:
        weight,hold,xy,strip,u=(f[k] for k in ['surface','hold','xy','profile','u'])
    size=weight.shape[::-1]
    px=v['row']['face_width_px']/710.*size[0]/v['rgb'].shape[1]
    src=cv.resize(v['rgb'].astype('f')/255.,size,interpolation=cv.INTER_AREA)
    a,b=[control_score(src,load_rgb(p/'matched.png',size),weight,hold,xy,strip,u,px) for p in (parent,folder)]
    goal,old,new=score_shadow(v,parent,folder)
    d=consistency(parent,folder,before,after,['skin','nose','periocular','glasses'])
    success=(b['shadow']<a['shadow']*.965 and b['loss']<a['loss'] and
         np.sum(abs(new-goal))<np.sum(abs(old-goal)) and b['clip']<a['clip']+.008)
    ok=success and d['dino'][1]<d['dino'][0]*1.032 and d['aligned'][1]>d['aligned'][0]-.013
    return bool(ok),dict(earlier=a,current=b,contrast_levels=[goal,old,new],recovered=success,**d)


if __name__=='__main__':
    import sys
    from .analyze_photos import selected
    from .surface_pass import search
    reason='' if 'cast_shadow_bands' in selected()[0]['ann'] else 'No measured optical shadow strips'
    search(sys.modules[__name__],'depth_field','incident','p107_spots',
           'front bare_front skin eye right45 face',reason)
