"""Regularized local inversion of actual Cycles transport under two independent light rigs."""
import numpy as np
import cv2 as cv
from .common import read,write,digest,CP,ROOT
from .regions import smooth,blur,linear,srgb
from . import skin_transport as st
from .gloss import mean

WORK=CP/'feedback'
OPT=read(ROOT/'configs/soft-skin.json')
LUMA=np.array([.261,.656,.083],'f')


class Insufficient(ValueError):
    pass


def split(shape,px,opt=OPT):
    y,x=np.ogrid[:shape[0],:shape[1]]
    k=max(5,round(px*opt['block']))
    return ((x//k)+2*(y//k))%5==2


def prior(rgb,weight,px,opt=OPT):
    """Small, bounded prior for low-frequency pigment drift. Isolated marks are excluded by scale."""
    small,large=opt['surround']
    ratio=np.log(np.maximum(mean(rgb,weight,px*small),0.)+opt['epsilon'])
    ratio-=np.log(np.maximum(mean(rgb,weight,px*large),0.)+opt['epsilon'])
    level=(ratio@LUMA)[...,None]
    hue=ratio-level
    a,b=opt['intrinsic']
    return np.clip(-a*level-b*hue,-.066,.066)*(weight>0.)[...,None]


def solve(j1,j2,wanted,w,hold,intrinsic,px,opt=OPT):
    """Weighted ridge regression of low-frequency material responses on a grid of overlapping disks.

    Jacobians are in display units per unit relative input. We accumulate per-pixel normal
    equations before spatial filtering, so surfaces with opposite highlight slopes do not cancel.
    The photo term excludes entire held-out blocks, including the residual downweighting.
    """
    inputs=[j1,j2,wanted,w,intrinsic]
    if (j1.shape!=j2.shape or j1.shape[-2:]!=(3,8) or j1.shape[:-1]!=wanted.shape
            or w.shape!=hold.shape or w.shape!=j1.shape[:2] or intrinsic.shape!=wanted.shape
            or not all(np.all(np.isfinite(x)) for x in inputs)):
        raise ValueError('Invalid spatial calibration')
    step=max(1,round(px*opt['stride']))
    ny,nx=[max(1,round(k/step)) for k in w.shape]
    def collect(a):
        q=cv.resize(a.astype('f'),(nx,ny),interpolation=cv.INTER_AREA)
        return cv.GaussianBlur(q,(0,0),max(1.,px*opt['radius']/step))
    bound=np.asarray(opt['bound'],'f')
    g1,g2=j1*bound,j2*bound
    r=opt['clip']
    wf=w*(~hold)*r/np.hypot((wanted@LUMA),r)
    wp=w*opt['relighting']
    rhs=np.empty((ny,nx,8),'f')
    matrix=np.empty((ny,nx,8,8),'f')
    for i in range(8):
        for j in range(i+1):
            a=np.sum(g1[...,i]*g1[...,j],-1)
            b=np.sum(g2[...,i]*g2[...,j],-1)
            matrix[...,i,j]=matrix[...,j,i]=collect(a*wf+b*wp)
        rhs[...,i]=collect(np.sum(g1[...,i]*wanted,axis=2)*wf)
    reg=np.eye(8,dtype='f')*opt['ridge']
    reg[:3,:3]+=opt['chroma_ridge']*(np.eye(3)-1./3.)
    matrix+=reg
    tau=opt['prior_strength']
    mass=collect(w)*tau
    for i in range(3):
        matrix[...,i,i]+=mass
        rhs[...,i]+=collect(intrinsic[...,i]*w)*tau/bound[i]
    sol=np.linalg.solve(matrix,rhs[...,None])[...,0]
    vals=cv.resize(sol,w.shape[::-1],interpolation=cv.INTER_LINEAR).reshape((*w.shape,8))
    return (np.tanh(vals)*bound*smooth(w/.48)[...,None]).astype('f')


def amend(name,old,ids,delta):
    new=old.copy()
    if name=='albedo':
        new[ids]=srgb(linear(old[ids])*(1.+delta[:,:3]))
    elif name=='film':
        new[ids,:2]*=1.+delta[:,[6,7]]
    else:
        new[ids]*=1.+delta[:,{'roughness':3,'specular':4,'subsurface':5,'pores':6}[name]]
    return np.clip(new,0.,1.,out=new)


def gate(a,b,opt=OPT):
    return all(b[k]<=a[k]*opt['guard'][k]+1.e-10 for k in ('fit','held','detail','studio'))


def images(lab,rect,items=tuple(range(12))):
    from .incident_layers import pixels
    x,y,r,b=rect
    return np.array([pixels(lab/f'{k:02d}.exr')[y:b,x:r] for k in items])


def measure(lab,rect,camera,opt=OPT):
    from .irradiance import display
    stack=images(lab,rect)
    response,err=st.estimate(stack)
    albedo,confidence=st.recover(stack[11],stack[10],np.asarray(st.OPT['neutral'],'f'))
    rgb,grad=display(stack[0],**camera)
    jac=response*grad[...,None]
    predicted=stack[0]+np.einsum('hwck,k->hwc',response,np.asarray(st.OPT['test'],'f')-1.)
    residual=abs(display(predicted,**camera)[0]-display(stack[9],**camera)[0]).mean(-1)
    lo,hi=opt['reliability']
    trust=confidence*(1.-smooth((blur(residual,1.4)-lo)/(hi-lo)))
    return dict(linear=stack[0],neutral=stack[10],albedo=albedo,rgb=rgb,jacobian=jac,trust=trust,
                independent_mae=residual,linear_mae=err)


def compare(result,photo,studio,control,w,held,px,opt=OPT):
    """Score held pixels independently of fit pixels and monitor loss of skin microcontrast.

    The relighting check measures broad, locally anomalous colour in the illuminated-to-neutral
    ratio. It is an artifact diagnostic for single-view albedo, not a measured studio ground truth.
    """
    def agg(a,m):
        den=m.sum()
        if den<1.e-4:
            raise Insufficient('Insufficient disjoint image support')
        return float(np.sum(m*a)/den)
    deviation=abs(result-photo)
    loss=deviation@LUMA*.71+deviation.mean(-1)*.29
    check=w*held
    original=photo@LUMA
    diff=result@LUMA-original
    detail=abs(diff-mean(diff,check,1.64*px))
    pigment=np.log(np.maximum(studio,opt['epsilon'])/np.maximum(control,opt['epsilon']))
    small,large=opt['surround']
    v=mean(pigment,w,small*px)-mean(pigment,w,large*px)
    luminance=v@LUMA
    hue=np.mean(abs(v-luminance[...,None]),-1)
    return dict(fit=agg(loss,w*(~held)),held=agg(loss,check),detail=agg(detail,check),
                studio=agg(.43*abs(luminance)+.57*hue,w),chroma=agg(hue,w))


def compatible(a,b,settings,other):
    for k in ('settings','rig','steps','resolution'):
        if settings[k]!=other[k]:
            return False
    return all(a[k]==b[k] for k in ('device','camera','rig','number','crop'))


def sites(folder,view,rect):
    from .regions import masks,inflate
    from .reflectance import protected
    from .evaluate import sample_regions
    x,y,r,b=rect
    area=np.s_[y:b,x:r]
    px=view['row']['face_width_px']/st.OPT['width_px']
    zones=sample_regions(view)
    m=masks(view)
    exclude=np.maximum.reduce([m[k] for k in ('eyes','frame','brow','scalp','nostrils','lip')])
    eligible=zones['skin'].astype('f')*(1.-inflate(exclude,3.72*px))
    with np.load(folder/'rays/visibility.npz') as pack:
        eligible*=smooth(pack['surface']/.61)*smooth(pack['fibre']/.98)
    eligible*=1.-protected(view)
    eligible*=blur(eligible,3.05*px)
    eligible*=1.-smooth((np.arange(len(eligible))-b+32*px)/(24*px))[:,None]
    return eligible[area],view['rgb'][area].astype('f')/255.,px


def calibration(folder,view,rect,cam,opt=OPT):
    from .generate_textures import png
    w,photo,px=sites(folder,view,rect)
    p=folder/'measured'
    cap=measure(p/'capture',rect,cam,opt)
    relit=measure(p/'portrait',rect,dict(exposure=0.,gamma=1.),opt)
    probes={}
    for k,entry in [('capture',cap),('portrait',relit)]:
        probes[k]={j:np.percentile(entry[j][w>.31],[10,50,90,98],axis=0) for j in
                   ['independent_mae','linear_mae','trust','albedo']}
        png(folder/(k+'-diffuse.png'),srgb(entry['albedo']),16)
        png(folder/(k+'-mix-error.png'),entry['independent_mae']*24.)
    common=abs(np.log(cap['albedo']+opt['epsilon'])-np.log(relit['albedo']+opt['epsilon'])).mean(-1)
    stable=(1.-smooth((common-.044)/.185))*np.minimum(cap['trust'],relit['trust'])
    confidence=smooth(stable/opt['min_confidence'])*stable
    w*=confidence
    if (w>.25).sum()<opt['minimum']:
        raise Insufficient('Visible area with reliable diffuse transport too small')
    held=split(w.shape,px,opt)
    png(folder/'evidence.png',np.dstack([w*(~held),w*held,confidence]))
    pigment=.5*(cap['albedo']+relit['albedo'])
    bias=prior(pigment,w,px,opt)
    field=solve(cap['jacobian'],relit['jacobian'],photo-cap['rgb'],w,held,bias,px,opt)
    f1=np.einsum('hwck,hwk->hwc',cap['jacobian'],field)
    f2=np.einsum('hwck,hwk->hwc',relit['jacobian'],field)
    ctrl=srgb(relit['neutral'])
    prediction={}
    for gain in [0.]+opt['gain']:
        prediction[gain]=compare(np.clip(cap['rgb']+f1*gain,0.,1.),photo,
                       np.clip(relit['rgb']+f2*gain,0.,1.),ctrl,w,held,px,opt)
    # Use fit pixels and the independent physical rig only to choose the step size.
    best=min(prediction,key=lambda k:prediction[k]['fit']+opt['colour_lean']*prediction[k]['studio'])
    field=field*best
    values=field[w>.25]
    evidence=dict(probes=probes,gain=best,prediction=prediction,fit=float((w*(~held)).sum()),
               held=float((w*held).sum()),delta=np.percentile(values,[1,10,50,90,99],axis=0),
               agreement=np.percentile(common[w>.25],[5,50,95]),camera=cam,rect=rect,
               samples=int((w>.25).sum()),ratio=float(np.mean(abs(values))))
    write(folder/'estimate.json',evidence)
    png(folder/'corrections.png',np.vstack([np.hstack([.5+field[...,i]/(2.*opt['bound'][i])
                   for i in range(j,j+4)]) for j in (0,4)]))
    np.savez_compressed(folder/'response.npz',field=field,w=w,held=held)
    return evidence


def check_proof(src,folder,view,light,cpu=False):
    from .runtime import blender
    import os
    area=folder/light
    info=st.begin(src,area,view,light)
    done=st.entries(area,info)
    if 0 not in done or (cpu and done[0]['device']!='CPU'):
        preference=os.environ.get('PORTRAIT_DEVICE')
        try:
            if cpu:
                os.environ['PORTRAIT_DEVICE']='CPU'
            blender('Check '+src.name+' under '+light,'probe_skin_transport',area,0,
                    file=src/'portrait.blend',log=area/'confirm.log')
        finally:
            if preference is None:
                os.environ.pop('PORTRAIT_DEVICE',None)
            else:
                os.environ['PORTRAIT_DEVICE']=preference
    return st.entries(area,info)[0],info


def pair(parent,folder,view,light,source):
    path=folder/'measured' if source==parent else folder/'confirm/parent'
    after=folder/'confirm/new'
    a,x=check_proof(parent,path,view,light)
    b,y=check_proof(folder,after,view,light,a['device']=='CPU')
    if a['device']!=b['device']:
        path=folder/'confirm/parent'
        a,x=check_proof(parent,path,view,light,True)
        b,y=check_proof(folder,after,view,light,True)
    if not compatible(a,b,x,y):
        raise ValueError('Control and edited images are not comparable')
    return [images(k/light,x['crop'],[0])[0] for k in (path,after)],[a,b]


def identical(reference,cfg):
    for k in ('camera','material','light'):
        if reference.get(k)!=cfg.get(k):
            raise ValueError('Unexpected change during calibration of '+k)


def unchanged(a,b,ids):
    if a.shape!=b.shape or a.dtype!=b.dtype:
        return False
    return np.array_equal(a.reshape(-1,*a.shape[2:])[ids],b.reshape(-1,*b.shape[2:])[ids])


def transfer(parent,folder,source,cfg,rect,opt=OPT):
    from .generate_textures import png,load_level
    from .raster import sample
    from .release_maps import channels
    from .mesh_audit import seam_statistics
    x,y,r,b=rect
    with np.load(folder/'registered.npz') as pack:
        uv=pack['screen']
        ok=(uv[:,0]>x+1)&(uv[:,0]<r-2)&(uv[:,1]>y+1)&(uv[:,1]<b-2)
        coords=uv[ok]-np.asarray([x,y],'f')
        ids=pack['index'][ok]
        confidence=np.clip(pack['trust'][ok],0.,1.)
    with np.load(folder/'response.npz') as pack:
        delta=sample(pack['field'],coords)*confidence[:,None]
    ok=np.max(abs(delta),-1)>1.e-5
    delta,ids=delta[ok],ids[ok]
    if len(ids)<opt['minimum'] or len(np.unique(ids))!=len(ids) or not np.isfinite(delta).all():
        raise Insufficient('Missing or inconsistent photo-to-skin registration')
    ref=read(source/'params.json')
    identical(ref,cfg)
    targets=channels(parent,cfg['material'])
    inputs=channels(source,ref['material'])
    _,_,q,u=load_level(0,1)
    report={}
    for key in ('base_color','roughness','specular','subsurface','film','pores'):
        name='albedo' if key=='base_color' else key
        file=folder/(name+'.png')
        path=targets[key]
        raw=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        # A later beard proposal may edit other texels. Require bitwise equality at every site used here.
        if path!=inputs[key] and not unchanged(raw,cv.imread(str(inputs[key]),cv.IMREAD_UNCHANGED),ids):
            raise Insufficient('Material at calibrated sites changed '+key)
        if raw.ndim==3:
            raw=raw[:,:,::-1]
        a=raw.astype('f')/np.iinfo(raw.dtype).max
        old=a.reshape(-1,*a.shape[2:])
        new=amend(name,old,ids,delta)
        value=new.reshape(a.shape)
        seams=[seam_statistics(q,u,z) for z in (a,value)]
        if seams[1]['mean_abs_rgb_255']>seams[0]['mean_abs_rgb_255']+opt['guard']['seam']:
            raise Insufficient('An update changed a UV boundary '+key)
        png(file,value,16)
        report[name]=dict(source=digest(path),sha=digest(file),seams=seams,
                  change=np.mean(abs(new[ids]-old[ids]),0),max_difference=abs(new[ids]-old[ids]).max())
        print('Registered',name,report[name]['change'],flush=True)
        del new,raw,a,old,value
    cfg['material']['epidermis'].update(map=(folder/'film.png').relative_to(CP).as_posix(),sha=report['film']['sha'])
    return dict(active=len(ids),channels=report,registration=digest(folder/'registered.npz'))


def source_model():
    return WORK/read(WORK/'sightline.json')['best']


def setup(src,folder,view):
    from .ray_map import invert,capture,install
    p=folder/'rays'
    if not (p/'measurements.json').is_file():
        invert(src,p)
    capture(src,p)
    registration=install(src,folder,src=p)
    proof=st.capture(src,folder/'measured',view)
    cam={k:registration['camera'][k] for k in ('gamma','exposure')}
    return calibration(folder,view,proof['crop'],cam)


def proposal(parent,folder,cfg,view):
    """Constrain broad pigment and highlights with two measured lighting responses while protecting the lids, contour shadows, hair, and unobserved skin."""
    from .ray_map import install
    src=source_model()
    estimate=setup(src,folder,view)
    if estimate['gain']==0.:
        raise Insufficient('No predictive improvement under two lighting conditions')
    install(parent,folder,src=folder/'rays')
    spec=transfer(parent,folder,src,cfg,estimate['rect'])
    cfg.update(native=dict(surface_response=spec),quality=OPT['samples'])
    return dict(calibration=src.name,measured=digest(folder/'measured/captured.json'),
                estimates=estimate,transfer=spec)


def approve(a,b,first,last,perceptual,colour,opt=OPT):
    guard=opt['guard']
    d=perceptual['dino']
    s=perceptual['aligned']
    r=perceptual['regional']
    return bool(gate(a,b,opt) and b['chroma']<=a['chroma']*guard['chroma'] and
        last['held']<first['held'] and last['fit']<first['fit'] and last['detail']<=first['detail']*guard['detail']
        and d[1]<=d[0]*guard['dino'] and s[1]>=s[0]-guard['aligned'] and
        colour[1]<=colour[0]*guard['skin'] and np.all(r[1]<=r[0]*guard['regional']) and
        r[1,0]<=r[0,0]*guard['forehead'] and r[1,1]<=r[0,1]*guard['periocular'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .irradiance import display
    from .complexion import consistency
    from .feedback import load_rgb
    from .generate_textures import png
    view=selected()[0]
    src=source_model()
    evidence=read(folder/'estimate.json')
    rect=evidence['rect']
    cam=evidence['camera']
    x,y,r,b=rect
    _,photo,px=sites(folder,view,rect)
    with np.load(folder/'response.npz') as z:
        w,held=z['w'],z['held']
    cap,checks=pair(parent,folder,view,'capture',src)
    portrait,proof=pair(parent,folder,view,'portrait',src)
    studio=[srgb(scene) for scene in portrait]
    neutral=srgb(images(folder/'measured/portrait',rect,[10])[0])
    colour=[row['regions']['skin']['delta_e76'] for row in [before,after]]
    patches=[display(v,**cam)[0] for v in cap]
    full=[load_rgb(path/'matched.png')[y:b,x:r] for path in [parent,folder]]
    def summary(pair):
        return [compare(img,photo,rgb,neutral,w,held,px) for img,rgb in zip(pair,studio,strict=True)]
    measured=summary(patches)
    actual=summary(full)
    png(folder/'double-light.png',np.vstack([np.hstack(z) for z in (patches,studio)]),16)
    png(folder/'photo-error.png',np.hstack([np.mean(abs(v-photo),2)*w*9. for v in full]))
    metrics=consistency(parent,folder,before,after,['forehead','periocular','nose','cheek_left','cheek_right','skin'])
    good=approve(*measured,*actual,metrics,colour)
    return good,dict(paired=measured,full=actual,controls=[checks,proof],colour=colour,**metrics)


def main():
    from .analyze_photos import selected
    from .revision import search
    view=selected()[0]
    ready=all(k in view['ann'] for k in ['hairline','alar','outline']) and (
            (source_model()/'optics.npz').exists() and 'epidermis' in read(source_model()/'params.json')['material'])
    search('chin_return','soft_skin','p168_field',proposal,criterion,'front face skin bare_face left45 right45',
           '' if ready else 'No calibrated skin surface under the spectacles',errors=(Insufficient,))


if __name__=='__main__':
    main()
