"""Bounded adjustment of in-band skin contrast using a neural JPEG prior and real Cycles derivatives."""
from . import ray_map
from .common import CP,ROOT,read,write,digest
from .codec_prior import BASE
from .regions import smooth,blur
from .feedback import load_rgb
import numpy as np
import cv2 as cv

OPT=read(ROOT/'configs/deblocked.json')
LAB=CP/'25_material'
LUMA=np.array([.299,.587,.114],'f')


def albedo_response(jac,units):
    x=jac[:,:,:,:3]@np.reciprocal(np.array(units[:3],'f'))
    return np.maximum(.0,x@LUMA)


def change(photo,guide,current,weight,derivative,unit,strength,opt):
    """Use the local spectrum of the restored image. Avoid introducing its phase into the albedo."""
    scale=unit*opt['bandwidth_px']
    measure=unit*opt['measure_px']
    def high(u):
        return u-blur(u,scale)
    def rms(u):
        return np.sqrt(.000019+blur(u*u,measure))
    # The decoded JPEG and the restoration bracket the amount of useful fine contrast.
    hp,hg,hc=map(high,[photo,guide,current])
    target=rms(hg)*(1.-opt['photo_floor'])+rms(hp)*opt['photo_floor']
    present=rms(hc)
    ratio=target/np.maximum(.0001,present)
    # A strongly oriented, dark crease has structure at several scales.
    # Preserve its actual phase and the contrast in the coarser adjacent band.
    large=blur(photo,1.24*unit)-blur(photo,4.36*unit)
    reference_detail=blur(abs(large),1.41*unit)
    uncreased=1.-.71*smooth((reference_detail-.018)/.043)
    fraction=np.clip(1.-ratio,.0,opt['max_suppression'])*uncreased
    # Regularized inversion of the measured gain in luminance per unit log diffuse intensity.
    denom=np.maximum(.0,blur(derivative,2.06*unit))
    inverse=denom/(denom*denom+opt['damping']**2)
    wanted=-fraction*hc*inverse*strength*opt['boost']
    correction=wanted-blur(wanted,3.07*unit)
    result=weight*np.clip(correction,-opt['max_log'],opt['max_log'])
    # No drift in the average amount of light reflected by supported tissue.
    restricted=np.maximum(0.,weight)*(1.-np.clip(abs(result)/opt['max_log'],0.,1.))
    result-=restricted*float(result.sum()/max(1.,restricted.sum()))
    selected=weight>.06
    summary=dict(affected=int((abs(result)>.00017).sum()),
        signed_rms=np.sqrt(np.mean(result[selected]**2)),
        contrast_ratio=np.percentile(ratio[selected],[10,50,90]),saturation=np.mean(abs(result)>=opt['max_log']))
    return np.clip(result,-opt['max_log'],opt['max_log']).astype('f'),summary


def diagnostic(photo,guide,sample,mask,unit,opt=OPT):
    def avg(x):
        return np.average(x,weights=mask)
    def rms(x):
        return np.sqrt(avg(x*x)+1.e-9)
    def local(x):
        return np.sqrt(.00002+blur(x*x,opt['measure_px']*unit))
    def layers(img):
        a=blur(img,unit*.71)
        b=blur(img,unit*1.8)
        c=blur(img,unit*4.67)
        return img-a,a-b,b-c,c
    original,restored,cur=map(layers,[photo,guide,sample])
    target=[local(r)*(1.-opt['goal_fraction'])+local(o)*opt['goal_fraction']
               for r,o in zip(restored[:2],original[:2])]
    distances=[avg(abs(np.log(local(c)/d))) for c,d in zip(cur,target)]
    observed=rms(original[0]+original[1])
    retained=rms(cur[0]+cur[1])/observed
    # A JPEG boundary is not a measured wrinkle. Restrict the shape check to
    # coherent, strong undulations still present in the independent estimate.
    peaks=np.clip(abs(restored[2])/max(.001,np.percentile(abs(restored[2][mask>.1]),93)),.01,3.5)
    confidence=mask*(.009+peaks**2)
    def amplitude(a):
        return np.sqrt(np.average(a*a,weights=confidence)+1.e-9)
    crease=amplitude(cur[2])/amplitude(original[2])
    coarse=avg(abs(cur[3]-original[3]))
    return dict(texture=retained,crease=crease,coarse=coarse,
             loss=.49*distances[0]+.51*distances[1],errors=distances,
             observed_mae=avg(abs(photo-sample)),correlation=np.average(cur[2]*original[2],weights=confidence)/(amplitude(cur[2])*amplitude(original[2])))


def retain(start,end,opt):
    return bool(end['loss']<start['loss']*(1.-opt['minimum_gain']) and
        end['coarse']<=start['coarse']*(1.+opt['max_coarse_growth'])+.00014 and
        end['crease']>start['crease']*opt['min_crease_retention'] and
        end['texture']>=min(start['texture']*.98,opt['min_texture']) and
        end['texture']>start['texture']*.813 and end['correlation']>=start['correlation']-.028)


def load_study(view,prior=BASE,lab=LAB):
    from .membrane import settings,OPT as membrane
    from .evaluate import sample_regions
    metadata=read(prior/'prior.json')
    if (not metadata['active'] or metadata['photo']!=view['row']['sha256'] or
            digest(prior/'guidance.npz')!=metadata['sha']):
        raise ValueError('JPEG estimate unrelated to the selected photo')
    with np.load(prior/'guidance.npz') as f:
        photo,guide,sure=[f[k] for k in ['luma','guide','valid']]
    data=read(lab/'data.json')
    if not data['checks']['skin']['accepted'] or not all(digest(lab/k)==v for k,v in data['data'].items()):
        raise ValueError('Unverified material perturbations')
    jac=np.load(lab/'response.npy',mmap_mode='r')
    slope=albedo_response(jac,settings(membrane)['units'])
    h,w=photo.shape
    def resize(x):
        return cv.resize(x,(w,h),interpolation=cv.INTER_LINEAR)
    with np.load(lab/'support.npz') as f:
        confidence=smooth((resize(f['projection'])-.53)/.4)*smooth((resize(f['fibre'])-.82)/.15)
    px=view['row']['face_width_px']/710.
    gain=resize(slope)
    trust=blur(sure.astype('f')*confidence,3.52*px)*smooth((gain-.036)/.11)
    return photo,guide,trust,gain,px,sample_regions(view)


def attempt(view,parent,folder,lab=LAB,prior=BASE,opt=OPT):
    from .generate_textures import png
    cv.setNumThreads(4)
    photo,guide,weight,slope,px,m=load_study(view,prior,lab)
    size=photo.shape[::-1]
    observed=load_rgb(parent/'matched.png',size)@LUMA
    u,v=np.ogrid[:photo.shape[0],:photo.shape[1]]
    split=((u//opt['held_tile']+v//opt['held_tile'])%3)==0
    if min(weight[split].sum(),weight[~split].sum())<1000.:
        raise ValueError('Insufficient areas for local contrast calibration')
    train,held=weight*(~split),weight*split
    report=[]
    primary=diagnostic(photo,guide,observed,train,px)
    expected=diagnostic(photo,guide,observed,held,px)
    def propose(value):
        return change(photo,guide,observed,weight,slope,px,value,opt)
    for factor in opt['gain']:
        field,details=propose(factor)
        prediction=observed+slope*blur(field,.51*px)
        control=diagnostic(photo,guide,prediction,train,px)
        report.append(dict(scale=factor,training=control,prediction=details,
             score=control['loss']+.157*max(0.,1.-control['crease']/primary['crease'])))
    best=min(report,key=lambda q:q['score'])
    delta,explain=propose(best['scale'])
    prediction=observed+slope*blur(delta,.51*px)
    proposal=diagnostic(photo,guide,prediction,held,px)
    png(folder/'correction.png',.5+np.clip(delta,-opt['max_log'],opt['max_log'])*(.5/opt['max_log']))
    png(folder/'support.png',np.stack([train,held,weight],axis=2))
    np.savez_compressed(folder/'contrast.npz',scale=delta,training=train,held=held)
    data=dict(source=digest(parent/'matched.png'),fit=primary,proposals=report,selected=best,
              start=expected,expected=proposal,guidance=digest(prior/'guidance.npz'),
              weights=read(prior/'prior.json')['weights'],response=digest(lab/'data.json'),settings=opt,
              limitations='Use the spatial statistics of a restoration prior, never its pixels. Regions split for scalar selection, both use information from the same input.')
    write(folder/'chromatic.json',data)
    return data


def pigment(parent,folder,mapping):
    from .generate_textures import RAW,png
    from .regions import linear,srgb
    from .raster import sample
    from .mesh_audit import seam_statistics
    from .generate_textures import load_level
    with np.load(mapping/'registered.npz') as f:
        ids,xy,trust=[f[k] for k in ['index','screen','trust']]
    valid=np.load(RAW/'valid.npy')
    keep=valid.ravel()[ids]
    with np.load(folder/'contrast.npz') as f:
        field=f['scale']
    weight=smooth(trust/.85)*keep
    log_delta=sample(field,xy)*weight
    chosen=abs(log_delta)>.000143
    if chosen.sum()<500:
        raise ValueError('Insufficient active texels')
    # Retain exact old texels outside the reliability mask. A multiplicative
    # change in scene linear colour leaves the chromaticity of the skin intact.
    base=load_rgb(parent/'albedo.png')
    im=base.reshape(-1,3)
    sites=ids[chosen]
    prev=im[sites].copy()
    im[sites]=srgb(np.clip(linear(prev)*np.exp(log_delta[chosen,None]),.0,1.))
    _,_,q,uv=load_level(0,1)
    before=seam_statistics(q,uv,base)
    code=(im[sites]-prev)*255.
    png(folder/'albedo.png',base)
    stats=seam_statistics(q,uv,load_rgb(folder/'albedo.png'))
    write(folder/'seams.json',stats)
    return dict(pixels=int(chosen.sum()),rms=np.sqrt(np.mean(code**2)),mean_255=code.mean(axis=0),
                range_255=np.percentile(code,[.2,1,50,99,99.8]),encoded_seams=stats,unrounded_seams=before)


def proposal(parent,folder,cfg,view):
    """Use the photographic and bounded FBCNN contrast envelopes to suppress over-amplified diffuse microcontrast. Transfer local intensity changes to surface texels using measured UV paths and radiometric derivatives. Preserve chromaticity and all normals."""
    if not (folder/'chromatic.json').exists():
        attempt(view,parent,folder)
    study=read(folder/'chromatic.json')
    if study['source']!=digest(parent/'matched.png') or study['settings']!=OPT:
        raise RuntimeError('Changed source of photographic detail')
    mapping=folder/'visibility'
    if not (mapping/'measurements.json').exists():
        ray_map.invert(parent,mapping)
    control=read(mapping/'measurements.json')
    if (not control['pass'] or control['registered']!=digest(mapping/'registered.npz') or
        control['geometry']!=digest(parent/'delta.npy') or control['albedo']!=digest(parent/'albedo.png')):
        raise ValueError('Stale optical paths')
    record=pigment(parent,folder,mapping)
    cfg['quality']=OPT['samples']
    return dict(control=control['fitted_pixels'],selection=study,applied=record)


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .analyze_photos import selected
    view=selected()[0]
    photo,guide,weight,slope,px,m=load_study(view)
    with np.load(folder/'contrast.npz') as f:
        test=f['held']
    zones=['forehead','nose','cheek_left','cheek_right']
    def scores(path):
        gray=load_rgb(path/'matched.png',photo.shape[1::-1])@LUMA
        return dict(main=diagnostic(photo,guide,gray,test,px),
          regions={k:diagnostic(photo,guide,gray,test*m[k],px) for k in zones if np.sum(test*m[k])>304})
    a,b=map(scores,[parent,folder])
    index=consistency(parent,folder,before,after,zones)
    passes=retain(a['main'],b['main'],OPT)
    preserved=(after['identity_cosine']>before['identity_cosine']-OPT['max_identity_drop'] and
         index['aligned'][1]>index['aligned'][0]-OPT['max_registered_drop'] and
         index['dino'][1]<index['dino'][0]*OPT['perceptual_guard'] and
         after['regions']['skin']['delta_e76']<before['regions']['skin']['delta_e76']+OPT['skin_delta_guard'])
    return bool(passes and preserved),dict(start=a,finish=b,retained=passes,protected=preserved,**index)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    meta=read(BASE/'prior.json')
    reason='' if meta['active'] and (LAB/'response.npy').is_file() else 'No supported JPEG or skin derivative'
    search(sys.modules[__name__],'lower_lash','deblocked','p115_pigment','skin eye bare_face left45 front',reason)
