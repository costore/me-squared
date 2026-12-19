"""Profile-aware relighting. Gains refer to real Cycles lights and never to texels."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from .incident_layers import relight,pixels
OPT=read(ROOT/'configs/direct-balance.json')
WORK=CP/'feedback'


def attenuation(base,combined,field):
    """Anchor derivatives of the noisy transport pass to the clean exposure."""
    scaled=np.clip((base+.009)/(combined+.009),.575,1.7)
    return field*scaled[...,None]


def objective(blob,pressure,opt=OPT):
    from .transport import LUMA
    from .irradiance import pseudo_huber,display,profiles,spectrum
    A=np.asarray(blob['field'],'d')
    prior=np.asarray(blob['start'],'d')
    goal=np.asarray(blob['target'],'d')
    n=blob['count']
    weight=blob['importance'][:,None]/3.
    lam=opt['ridge']*np.asarray(blob['penalty'])[:,None]
    nb=A.shape[-1]
    cam=blob['camera']
    begin=np.tile([1.,0.,0.,0.],(nb,1))
    x0=np.r_[begin.ravel(),cam['gamma']]
    limits=opt['gamma_limits']
    interval=(max(limits[0],cam['gamma']-opt['gamma_change']),min(limits[1],cam['gamma']+opt['gamma_change']))
    bounds=([tuple(opt['range'])]+[(-1.,1.)]*3)*nb+[interval]
    def evaluate(x):
        power=x[:-1].reshape(nb,4)
        energy,back=spectrum(power,opt['tint_range'])
        gamma=x[-1]
        image,deriv=display(prior+np.einsum('nci,ic->nc',A,energy-1.),gamma,cam['exposure'])
        diff=image-goal
        grad=np.zeros_like(diff)
        cost,grad[:n]=pseudo_huber(diff[:n],weight,opt['threshold'])
        for row in blob['profile']:
            chosen=row['range']
            shape=row['weight'].shape
            bias=diff[chosen]
            relative,dl=profiles((bias@LUMA).reshape(shape),row['weight'],row['u'])
            wt=row['weight'].ravel()[:,None]/max(row['weight'].sum()*3.,1.e-7)
            absolute,da=pseudo_huber(bias,wt,opt['threshold'])
            score=pressure*row['importance']
            cost+=score*(opt['intensity']*absolute+opt['profile_gain']*relative)
            grad[chosen]=score*(opt['intensity']*da+opt['profile_gain']*dl.reshape(-1,1)*LUMA)
        slope=-np.sum(grad*image*np.log(np.maximum(image,.000001)))/gamma
        delta=gamma-cam['gamma']
        dev=energy-1.
        slope+=2.*opt['gamma_regularization']*delta
        cost+=opt['gamma_regularization']*delta**2+np.sum(lam*dev**2)+opt['colour']*np.sum(power[:,1:]**2)
        dloss=back(np.einsum('nci,nc->ic',A,grad*deriv)+2.*lam*dev)
        dloss[:,1:]+=2.*opt['colour']*power[:,1:]
        scale=1.e5
        return scale*cost,scale*np.r_[dloss.ravel(),slope]
    return evaluate,x0,bounds


def solve(blob,pressure,opt=OPT):
    from .irradiance import spectrum
    from scipy.optimize import minimize
    cost,x,bounds=objective(blob,pressure,opt)
    job=minimize(cost,x,bounds=bounds,jac=True,method='L-BFGS-B',
                 options=dict(maxiter=opt['max_iterations'],ftol=1.e-10,gtol=1.e-8,maxcor=17))
    if not np.isfinite(job.x).all():
        raise ValueError('Invalid lighting parameters')
    gain=spectrum(job.x[:-1].reshape(-1,4),opt['tint_range'])[0]
    return dict(gain=gain,gamma=job.x[-1],pressure=pressure,initial=cost(x)[0],final=job.fun,
          steps=job.nit,converged=job.success,termination=str(job.message))


def recover(bank,gain):
    if gain.shape!=(len(bank),3) or not np.isfinite(gain).all() or gain.min()<=0.:
        raise ValueError('Lamp response cannot be negative')
    rows=[]
    for i,q in enumerate(bank):
        component=np.asarray(q['color'])*gain[i]
        peak=component.max()
        rows.append(dict(q,energy=q['energy']*peak,color=(component/peak).tolist()))
    return rows


def holdout(shape,box,low,guard):
    import cv2 as cv
    y,x=np.indices(shape)
    h=((x//box)*3+(y//box)*5+1)%7==0
    enlarged=cv.dilate((h|guard).astype('uint8'),np.ones((2*low+1,2*low+1),'uint8'))>0
    return ~enlarged,h&~guard


def layout(view,opt=OPT):
    import cv2 as cv
    from .rim_light import withheld
    from .practicals import sections
    from .evaluate import sample_regions
    marks=view['ann']['cast_shadow_bands']
    h,w=view['rgb'].shape[:2]
    scale=view['row']['face_width_px']/710.
    regions=sample_regions(view)
    protect=np.zeros((h,w),'uint8')
    curves=[]
    for number,importance in opt['profiles']:
        xy,weight,u,_=sections([marks[number]],1.)
        hidden=withheld(marks,number)
        for row in np.rint(xy).astype('i'):
            cv.polylines(protect,[row],False,1,3)
        curves.append(dict(xy=xy,weight=weight,u=u,hidden=hidden,importance=importance,index=number))
    fit,valid=holdout((h,w),max(8,round(scale*opt['box'])),opt['edge'],protect>0)
    rng=np.random.default_rng(opt['seed'])
    controls=.56*regions['head']+1.31*regions['skin']+.31*regions['forehead']+1.07*regions['eyes']
    controls+=.81*regions['lips']+.52*regions['brows']+.52*regions['periocular']+.51*regions['nose']
    # Suppress refractions, high-frequency lens edges and rays without a matching surface.
    controls*=1.-.884*regions['glasses']
    sets=[]
    for mask,key in [(fit,'count'),(valid,'validation_count')]:
        y,x=np.where(mask&regions['head'])
        idx=rng.choice(len(y),min(len(y),opt[key]),replace=False)
        a,b=x[idx],y[idx]
        q=controls[b,a]
        tray=[np.c_[a,b]]
        n=len(b)
        cursor=n
        arcs=[]
        for curve in curves:
            active=curve['hidden'] if key=='validation_count' else ~curve['hidden']
            patch=curve['xy'][active].reshape(-1,2)
            tray.append(patch)
            arcs.append(dict(index=curve['index'],range=slice(cursor,cursor+len(patch)),
                     weight=curve['weight'][active],u=curve['u'],importance=curve['importance']))
            cursor+=len(patch)
        sets.append(dict(coords=np.concatenate(tray),importance=q/q.sum(),count=n,profile=arcs,
                 masks={label:t[b,a] for label,t in regions.items()}))
    return sets


def samples(parent,lab,view,opt=OPT):
    from .raster import sample
    from .feedback import load_rgb
    from .regions import linear,blur
    cam=read(parent/'params.json')['camera']
    photo=view['rgb'].astype('f')/255.
    fitted=load_rgb(parent/'matched.png',photo.shape[1::-1])
    size=np.array(fitted.shape[1::-1])
    layers=read(lab/'spec.json')['original']
    fit,held=layout(view,opt)
    xy=np.vstack([fit['coords'],held['coords']])
    px=view['row']['face_width_px']/710.
    def read_layer(name):
        a=pixels(lab/(name+'.exr'))
        ratio=np.array(a.shape[1::-1])/size
        return sample(blur(a,2.43*px*ratio[0]),(xy+.5)*ratio-.5)
    total=read_layer('Combined')
    raw=np.stack([read_layer(f'Key{k:02d}') for k in range(len(layers))],-1)
    before=sample(fitted,xy)
    target=sample(photo,xy)
    start=linear(before**cam['gamma'])/(2.**cam['exposure'])
    a=attenuation(sample(blur(linear(fitted**cam['gamma'])/(2.**cam['exposure']),2.43*px),xy),total,raw)
    # Reapply the local ratio with limited gain on unmodelled glare or edges.
    a*=np.clip((start+.01)/(sample(blur(linear(fitted**cam['gamma'])/(2.**cam['exposure']),2.43*px),xy)+.01),
                .44,1.68)[:,:,None]
    limits=np.asarray([.34 if v.get('spread') else (.85 if v['position'] is not None else .74) for v in layers])
    mid=len(fit['coords'])
    for part,s in [(fit,slice(None,mid)),(held,slice(mid,None))]:
        part.update(camera=cam,start=start[s],target=target[s],field=a[s],penalty=limits,initial=before[s])
    return fit,held


def errors(blob,image):
    from .transport import LUMA
    from .practicals import darkness
    import cv2 as cv
    n=blob['count']
    goal=blob['target']
    def lab(a):
        return cv.cvtColor(np.ascontiguousarray(a[:n,None,:],'f'),cv.COLOR_RGB2LAB)[:,0]
    delta=lab(image)-lab(goal)
    error=np.linalg.norm(delta,axis=1)
    stats={k:error[mask].mean() for k,mask in blob['masks'].items() if mask.any()}
    stats['chromatic']=np.average(np.linalg.norm(delta[:,1:],axis=1),weights=blob['importance'])
    arcs=[]
    for profile in blob['profile']:
        section=profile['range']
        w=profile['weight']
        u=profile['u']
        a,b=[(z[section]@LUMA).reshape(w.shape)*255. for z in (goal,image)]
        contrast=[darkness(d,u) for d in (a,b)]
        levels=[np.mean(d[:,abs(u)<.24]) for d in (a,b)]
        core=abs(levels[0]-levels[1])
        ma=np.average(abs(a-b),weights=w)
        offset=abs(np.mean(contrast[1]-contrast[0]))
        shadow=np.mean(abs(contrast[1]-contrast[0]))
        arcs.append(dict(number=profile['index'],error=ma,levels=levels,contrast=[v.mean() for v in contrast],
                    gap=core,detail=shadow,depth=offset,loss=.55*ma+.20*core+.25*shadow))
    stats['arcs']=arcs
    stats['shadow']=np.average([a['loss'] for a in arcs],weights=[a['importance'] for a in blob['profile']])
    stats['weighted']=np.average(error,weights=blob['importance'])
    return stats


def project(blob,gamma,gain):
    from .irradiance import display
    return display(relight(blob['start'],blob['field'],gain),gamma,blob['camera']['exposure'])[0]


def acceptable(a,b,opt=OPT):
    g=opt['limits']
    return bool(all(b[key]<=a[key]*g[key] for key in ['skin','head','chromatic','shadow','eyes','weighted'])
         and all(t['loss']<z['loss']*(g['target_max'] if not i else g['other'])
                 for i,(z,t) in enumerate(zip(a['arcs'],b['arcs'],strict=True))))


def report(pattern,vals):
    print(pattern,*[round(vals[k],4) for k in ('weighted','skin','chromatic','head','eyes','shadow')],
          np.round([w['loss'] for w in vals['arcs']],3),flush=True)


def optimize(parent,lab,view,opt=OPT):
    fit,held=samples(parent,lab,view,opt)
    a=errors(fit,fit['initial'])
    check=errors(held,held['initial'])
    report('Start',check)
    write(lab/'profiles.json',dict(training=a,held=check))
    initial=fit['camera']['gamma']
    trials=[]
    for pressure in opt['pressures']:
        result=solve(fit,pressure,opt)
        choices=[]
        for level in opt['factor']:
            gain=1.+level*(result['gain']-1.)
            gamma=initial+level*(result['gamma']-initial)
            if gain.min()<=0. or not opt['gamma_limits'][0]<=gamma<=opt['gamma_limits'][1]:
                continue
            b=errors(fit,project(fit,gamma,gain))
            choice=acceptable(a,b,opt)
            controls=dict(pressure=pressure,level=level,gamma=gamma,gain=gain)
            scope=errors(held,project(held,gamma,gain))
            print('fit' if choice else '  -',end=' ')
            report('yes' if acceptable(check,scope,opt) else '  -',scope)
            choices.append(dict(fit=b,held=scope,choice=choice,controls=controls))
        trials.append(dict(pressure=pressure,solution=result,choices=choices))
        write(lab/'response.json',trials)
    return dict(tested=len(trials))


def preferred(start,rows,opt=OPT):
    def rank(item):
        val=item['fit']
        energy=np.mean(np.square(np.asarray(item['controls']['gain'])-1.))
        return (val['weighted']/start['weighted']+
                opt['shadow_weight']*val['shadow']/start['shadow']+opt['power_penalty']*energy)
    return min((v for row in rows for v in row['choices'] if v['choice']),key=rank,default=None)


def compatible(a,b):
    def layout(q):
        return {k:v for k,v in q.items() if k not in ('energy','color')}
    return len(a)==len(b) and all(layout(x)==layout(y) for x,y in zip(a,b))


class NoLampSolution(ValueError):
    pass


def reference(parent):
    # Cheek stubble may affect peripheral sampling. Only reuse the physical
    # linearized response when all receiver maps and the optical rig agree.
    previous=WORK/read(WORK/'cheek_silhouette.json')['best']
    a,b=(read(p/'params.json') for p in (parent,previous))
    if parent==previous or any(a[k]!=b[k] for k in ('material','camera','light','eyes','glasses')):
        return parent
    for f in ('albedo.png','roughness.png','specular.png','subsurface.png','delta.npy','optics.npz'):
        if digest(parent/f)!=digest(previous/f):
            return parent
    return previous


def calibrated(src,lab,view):
    import shutil
    from .incident_layers import capture,OPT as settings
    # A prior exploration can be reused only if it measured exactly this
    # packed scene with an identical optical setup. Do not copy its fit.
    measured=CP/'rehearsal/groups_real'/src.name
    if not (lab/'spec.json').exists() and (measured/'groups.json').exists():
        plan=read(measured/'spec.json')
        receipt=read(measured/'groups.json')
        if (plan['source']==digest(src/'portrait.blend') and plan['settings']==settings and
                receipt['spec']==digest(measured/'spec.json') and all(
                digest(measured/(k+'.exr'))==h for k,h in receipt['channels'].items())):
            lab.mkdir(exist_ok=True,parents=True)
            for k in receipt['channels']:
                shutil.copy2(measured/(k+'.exr'),lab/(k+'.exr'))
            for f in ('cycles.log','cycles.stats.json','groups.json','spec.json'):
                if (measured/f).exists():
                    shutil.copy2(measured/f,lab/f)
    return capture(src,lab,view)


def install(folder,spec):
    import bpy
    source=WORK/spec['parent']
    initial=read(source/'params.json')
    proposed=read(folder/'params.json')
    a=initial['light']['calibrated']
    b=proposed['light']['calibrated']
    if not compatible(a,b) or len(b)!=spec['count']:
        raise ValueError('Light geometry changed during spectral calibration')
    s=bpy.context.scene
    s.view_settings.gamma=proposed['camera']['gamma']
    state=[]
    for i,(old,new) in enumerate(zip(a,b,strict=True)):
        if old['position'] is None:
            node=s.world.node_tree.nodes['Ambient']
            previous=node.inputs[1].default_value
            node.inputs[0].default_value=(*new['color'],1.)
            node.inputs[1].default_value=new['energy']
        else:
            obj=bpy.data.objects[f'Recovered • {i:02d}']
            light=obj.data
            previous=light.energy
            if (not np.allclose(obj.location,new['position'],atol=1.e-6) or
                  not np.isclose(light.spread,new.get('spread',np.pi),atol=.0001)):
                raise ValueError('Unexpected spectral emitter layout')
            light.energy=new['energy']
            light.color=new['color']
        if not np.isclose(previous,old['energy'],rtol=.00003,atol=1.e-7):
            raise ValueError('Wrong parent lamp power')
        state.append(dict(index=i,before=previous,after=new['energy']))
    write(folder/'power.json',dict(gamma=s.view_settings.gamma,scene=s.name,changes=state))


def proposal(parent,folder,cfg,view):
    """Measure individual linear light paths in a single Cycles exposure. Fit positive spectra and a global transfer curve, with separate cast-shadow sections and whole skin blocks held out."""
    lab=folder/'radiometry'
    source=reference(parent)
    audit=calibrated(source,lab,view)
    optimize(parent,lab,view)
    rows=read(lab/'response.json')
    earlier=read(lab/'profiles.json')
    choice=preferred(earlier['training'],rows)
    if not choice or not acceptable(earlier['held'],choice['held']):
        raise NoLampSolution('No independent gain in both skin colour and the measured shadow profile')
    controls=choice['controls']
    bank=cfg['light']['calibrated']
    cfg['light']['calibrated']=recover(bank,np.asarray(controls['gain']))
    cfg['camera']['gamma']=controls['gamma']
    cfg['native']=dict(balance=dict(parent=parent.name,count=len(bank)))
    return dict(settings=OPT,source=source.name,relative_mae=audit['relative_mae'],
             lamps=digest(lab/'groups.json'),calibration=digest(lab/'response.json'),chosen=choice,
             caveat='Absolute capture intensity and gamma are estimated. No screen-space lighting correction is used.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    from .analyze_photos import selected
    from .raster import sample
    src=selected()[0]
    fit,held=layout(src)
    photo=src['rgb'].astype('f')/255.
    shots=[load_rgb(p/'matched.png',photo.shape[1::-1]) for p in [parent,folder]]
    results={}
    ok=True
    for mode,group in [('fit',fit),('held',held)]:
        group['target']=sample(photo,group['coords'])
        a,b=[errors(group,sample(scene,group['coords'])) for scene in shots]
        ok&=acceptable(a,b)
        results[mode]=dict(before=a,after=b)
    stats=consistency(parent,folder,before,after,['head','skin','eyes','cheek_left','cheek_right','nose','glasses'])
    bound=OPT['limits']
    ok=bool(ok and stats['dino'][1]<stats['dino'][0]*bound['dino']
             and stats['aligned'][1]>stats['aligned'][0]-bound['aligned']
             and stats['delta_e'][1,1]<stats['delta_e'][0,1])
    return ok,dict(**results,**stats)


def main():
    from .revision import search
    from .analyze_photos import selected
    src=WORK/read(WORK/'fibre_guard.json')['best']
    previous=read(src/'params.json')
    positive=previous.get('light',{}).get('calibrated',[])
    eligible=positive and (len(selected()[0]['ann'].get('cast_shadow_bands',[]))>
                                     max(x[0] for x in OPT['profiles']))
    search('fibre_guard','direct_balance','p153_balance',proposal,criterion,'front face eye left45 right45',
           '' if eligible else 'No angular lamp bank and profile annotations',errors=(NoLampSolution,))


if __name__=='__main__':
    main()
