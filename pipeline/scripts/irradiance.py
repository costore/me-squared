"""Bounded spectral fitting with differentiable camera transfer and masked profile derivatives."""
import numpy as np
from scipy.optimize import minimize
from .common import CP,ROOT,digest,read,write
from .practicals import LUMA,scan,to_linear,objective,active_lamps,targets
from .regions import blur


def rebase(fixed,field,prior,actual):
    """Apply only the differential transport to the last measured high quality image."""
    old=fixed+np.einsum('hwci,ic->hwc',field,prior)
    gain=np.clip(blur(actual+.017,3.34)/blur(old+.017,3.34),.77,1.24)
    delta=actual-(old-fixed)*gain
    return delta,field*gain[:,:,:,None]


def display(a,gamma,exposure):
    e=2.**exposure
    x=np.maximum(a*e,0.)
    p=np.maximum(x,.000001)**(1./2.4)
    base=np.where(x>.0031308,1.055*p-.055,12.92*x)
    value=np.clip(base,0.,1.)**(1./gamma)
    derivative=np.where(x>.0031308,1.055/2.4*p/np.maximum(x,.000001),12.92)
    jacobian=e*derivative*value/(gamma*np.maximum(base,.000001))
    return value,np.where((a>0)&(base<1.),jacobian,0.)


def pseudo_huber(a,w,k):
    denom=np.hypot(a,k)
    return np.sum(w*k*(denom-k)),w*k*a/denom


def profiles(diff,weight,u):
    """Relative intensity of each strip, plus the signed centre-to-flank difference."""
    mass=weight.sum(1,keepdims=True)
    prob=weight/np.maximum(.0001,mass)
    centered=diff-(prob*diff).sum(1,keepdims=True)
    loss,grad=pseudo_huber(centered,weight/max(.0001,mass.sum()),.062)
    grad-=prob*grad.sum(1,keepdims=True)
    shoulder=weight*(abs(u)>.64)
    shadow=weight*(abs(u)<.25)
    a=shoulder.sum(1,keepdims=True)
    b=shadow.sum(1,keepdims=True)
    signed=shoulder/np.maximum(a,.0001)-shadow/np.maximum(b,.0001)
    focus=np.minimum(a,b).ravel()
    focus/=max(.0001,focus.sum())
    contrast,g=pseudo_huber((diff*signed).sum(1),focus,.092)
    return loss+.742*contrast,grad+.742*g[:,None]*signed


def spectrum(parameters,range_):
    energy=parameters[:,0:1]
    tint=1.+parameters[:,1:]*range_
    def pullback(g):
        return np.c_[(g*tint).sum(1),energy*range_*g]
    return energy*tint,pullback


def solve(pack,prior,camera,pressure,cfg):
    """L-BFGS spectral intensities. Use the analytic response curve for sRGB and the fitted gamma."""
    n=len(pack['pixel_weight'])
    w=pack['pixel_weight'][:,None]/3.
    mask=pack['profile_weight']
    A=np.ascontiguousarray(pack['response'],dtype='d')
    fixed,goal=pack['fixed'],pack['desired']
    exposure=camera['exposure']
    limit=cfg['range']
    initial_energy=.5*(np.min(prior,axis=1)+np.max(prior,axis=1))
    chroma=(prior-initial_energy[:,None])/np.maximum(.00001,limit*initial_energy[:,None])
    start=np.r_[np.c_[initial_energy,np.clip(chroma,-1.,1.)].ravel(),camera['gamma']]
    bounds=([(0.,cfg['max_input'])]+[(-1.,1.)]*3)*len(prior)+[tuple(cfg['gamma_bounds'])]
    def cost(x):
        values=x[:-1].reshape(-1,4)
        gamma=x[-1]
        gains,backward=spectrum(values,limit)
        linear=fixed+np.einsum('nci,ic->nc',A,gains)
        image,jac=display(linear,gamma,exposure)
        residual=image-goal
        primary,g=pseudo_huber(residual[:n],w,.064)
        detail,dl=profiles((residual[n:]@LUMA).reshape(mask.shape),mask,pack['u'])
        gradient=np.concatenate([g,pressure*dl.reshape(-1,1)*LUMA])
        gamma_gradient=-np.sum(gradient*image*np.log(np.maximum(image,.00001)))/gamma
        radiance_gradient=np.einsum('nci,nc->ic',A,gradient*jac)
        energy=gains-prior
        regular=cfg['ridge']*(energy**2).sum()
        derivative=backward(radiance_gradient+2.*cfg['ridge']*energy)
        tint=values[:,1:]
        regular+=cfg['chroma']*(tint**2).sum()
        derivative[:,1:]+=2.*cfg['chroma']*tint
        curve=gamma-camera['gamma']
        regular+=cfg['gamma_penalty']*curve**2
        gamma_gradient+=2.*cfg['gamma_penalty']*curve
        scale=1.e4
        return scale*(primary+pressure*detail+regular),scale*np.r_[derivative.ravel(),gamma_gradient]
    result=minimize(cost,start,bounds=bounds,method='L-BFGS-B',jac=True,
                options=dict(maxiter=cfg['iterations'],ftol=1.e-12,gtol=1.e-7,maxcor=16))
    if not np.all(np.isfinite(result.x)):
        raise ValueError('Nonfinite lamp intensity')
    return dict(initial=cost(start)[0]/1.e4,final=result.fun/1.e4,iterations=result.nit,
          termination=str(result.message),converged=bool(result.success),pressure=pressure,
          gamma=result.x[-1],gains=spectrum(result.x[:-1].reshape(-1,4),limit)[0])


def profile_weights(view,base,opt):
    from .shadow_rays import traces
    weight=base.copy()
    count=0
    for j,data in enumerate(traces(view)):
        size=len(data['coords'])
        weight[count:count+size]*=opt['channel_weight'][min(j,len(opt['channel_weight'])-1)]
        count+=size
    return weight


def filtered(image,width,allow):
    weight=blur(allow,width)
    return blur(image*allow[:,:,None],width)/np.maximum(.001,weight[:,:,None])


def pack_data(data,view,opt,prior,camera,reference):
    from .feedback import load_rgb
    h,w=data['weight'].shape
    observed=load_rgb(reference,(w,h))
    actual=to_linear(observed,camera['gamma'],camera['exposure'])
    fixed,stack=rebase(data['fixed'],data['stack'],prior.astype('f'),actual)
    data['fixed'],data['stack']=fixed,stack
    ids=data['ids']
    region=data['xx']
    allow=(~data['held']).astype('f')
    # Reserve all four backing pixels of every withheld sub-pixel profile sample.
    xy=np.floor(region[data['hold_profile']]).astype('i').reshape(-1,2)
    for dx,dy in ((0,0),(0,1),(1,0),(1,1)):
        allow[(xy[:,1]+dy).clip(0,h-1),(xy[:,0]+dx).clip(0,w-1)]=0.
    valid=blur(allow,opt['scales'][0])
    def pick(image):
        im=filtered(image,opt['scales'][0],allow)
        return np.vstack([im.reshape(-1,3)[ids],scan(im,region).reshape(-1,3)])
    response=np.stack([pick(stack[:,:,:,j]) for j in range(stack.shape[3])],axis=2)
    # Do not mix held-out sample values into the loss. The same transfer
    # calibration and camera model are applied on both sides of the split.
    w0=(data['weight']+1.08*data['detail']+.84*data['focus']).ravel()[ids]
    w0=w0*allow.ravel()[ids]
    visible=data['weights'][3].reshape(region.shape[:2])*(scan(valid,region)>.32)
    return dict(response=response,fixed=pick(fixed),desired=pick(data['target']),
            pixel_weight=w0/w0.sum(),profile_weight=profile_weights(view,visible,opt),u=data['u'])


def predict(data,power,gamma,exposure):
    linear=data['fixed']+np.einsum('hwci,ic->hwc',data['stack'],np.asarray(power,'f'))
    return display(linear,gamma,exposure)[0]


def measure(data,estimated,opt):
    return objective(data['target'],estimated,*(data[k] for k in ['weight','focus','detail',
                   'held','xx','ww','u','hold_profile']),opt['scales'])


def fit(view,folder,opt,camera,prior,lamps,reference):
    from .practicals import gather_data
    from .generate_textures import png
    from .journal import signature
    import cv2 as cv
    cv.setNumThreads(5)
    data=gather_data(folder/'lights',lamps,view,opt)
    pack=pack_data(data,view,opt,prior,camera,reference)
    baseline=measure(data,predict(data,prior,camera['gamma'],camera['exposure']),opt)
    out=folder/'fits'
    out.mkdir(exist_ok=True)
    stamp=signature(digest(reference),[camera,opt],[ROOT/'scripts/irradiance.py',folder/'lights/layout.json'])
    results=[]
    for index,pressure in enumerate(opt['profiles']):
        path=out/('%02d.json'%index)
        item=read(path) if path.exists() else {}
        if item.get('stamp')!=stamp:
            proposal=solve(pack,prior,camera,pressure,opt)
            y=predict(data,proposal['gains'],proposal['gamma'],camera['exposure'])
            item=dict(**measure(data,y,opt),**proposal,stamp=stamp)
            png(out/('%02d.png'%index),y)
            write(path,item)
        print('pressure',pressure,'gamma',round(item['gamma'],4),'loss',item['loss'],
              'broad',item['broad'],'contrast',item['signed_contrast_mae'],flush=True)
        results.append(item)
    admissible=[r for r in results if r['broad']<=opt['broad_growth']*baseline['broad']]
    choose=min(admissible or results,key=lambda row:row['loss'])
    return dict(before=baseline,fit=choose,alternatives=results,options=opt,
                trained_pixels=len(data['ids']),held_bands=data['hold_profile'].sum(),
                direct='The same lens, albedo and camera. Fixed illumination includes eyes and HDR reflections.')


def proposal(parent,folder,cfg,view):
    """Trace occlusion on the actual eyewear. Re-measure the strongest directions in Cycles and solve positive lamp intensities, bounded spectra and tone response against masked shadow strips."""
    from .shadow_rays import proposals
    from .practicals import sweep
    survey=read(ROOT/'configs/shadow-rays.json')
    opt=read(ROOT/'configs/irradiance.json')
    opt['widths_m']=survey['diameters_m']
    cache=folder/'solution.json'
    if not cache.is_file():
        choices=proposals(parent,view,CP/'19_shadow_angles',survey)
        write(folder/'lights/prediction.json',dict(source=digest(parent/'portrait.blend'),pose=choices))
        directory,layout,prior=sweep(parent,folder,view,opt)
        data=fit(view,folder,opt,cfg['camera'],prior,layout,parent/'matched.png')
        data.update(parent=digest(parent/'portrait.blend'),angular=choices)
        write(cache,data)
    info=read(cache)
    if info['parent']!=digest(parent/'portrait.blend') or info['options']!=opt:
        raise ValueError('Radiometric calibration was computed from different parameters')
    layout=read(folder/'lights/layout.json')['lights']
    best=info['fit']
    cfg['camera']['gamma']=best['gamma']
    cfg['light']['calibrated']=active_lamps(np.array(best['gains']),layout)
    cfg['quality']=opt['samples']
    return dict(calibrated=cfg['light']['calibrated'],sweep=len(layout)+1,
                held_loss=[info['before']['loss'],best['loss']],gamma=best['gamma'],
                secant='Differential irradiance referenced to measured parent. Occlusion-only scores screen proposals, the renderer decides.')


def criterion(parent,folder,before,after):
    from .practicals import criterion as matched,sections,darkness
    from .analyze_photos import selected
    from .complexion import consistency
    from .feedback import load_rgb
    ok,data=matched(parent,folder,before,after)
    v=selected()[0]
    shape=v['rgb'].shape[1::-1]
    coords=[sections([s],1.) for s in v['ann']['cast_shadow_bands']]
    def contrast(rgb):
        img=blur(rgb@LUMA,2.)
        return np.array([darkness(scan(img,xy),u).mean()*255. for xy,_,u,_ in coords])
    target=contrast(v['rgb'].astype('f')/255.)
    a,b=[contrast(load_rgb(z/'matched.png',shape)) for z in [parent,folder]]
    regions=consistency(parent,folder,before,after,['periocular','skin','nose','forehead'])
    data.update(source_depth=target,prior_depth=a,depth=b,patches=regions)
    return ok and abs(b-target).mean()<abs(a-target).mean(),data
