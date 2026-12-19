"""Reconcile perceptual evidence and RGB errors without projecting frames, eyes or deep shadows."""
import cv2 as cv
import numpy as np
from .common import ROOT,CP,TEX,read,write,digest
from .regions import masks,smooth,stroke,inflate,blur,linear,srgb
from .pigment import write_color,bound_delta
from .feedback import WORK,load_rgb
from .generate_textures import RAW,png
from .raster import sample
from .reflectance import protected
from .dermal_solver import shared_indices
from .local_fit import project

OPT=read(ROOT/'configs/complexion.json')


def priority(patch,current,earlier_de,now_de):
    # Both feature distance and the calibrated regional colour residual must
    # support a large change. Finite influence when one score is unstable.
    semantic=np.clip(np.log((current+.023)/(patch+.023)),0.,.62)
    color=np.clip(np.log((now_de+1.5)/(earlier_de+1.5)),0.,.65)
    return float(.61+.34*semantic+.34*color+.49*min(semantic,color))


def specularity(observed,current):
    peak=np.maximum(observed.max(2),current.max(2))
    floor=np.minimum(observed.mean(2),current.mean(2))
    return (1.-smooth((peak-.818)/.161))*smooth((floor-.033)/.116)


def correction(observed,render,trust,direct,gamma,px,gains):
    """Estimate a change in log diffuse reflectance. Correct each octave only when observed."""
    a,b=[linear(np.clip(x,0.,1.)**gamma) for x in [observed,render]]
    difference=.60*np.tanh(np.log((a+.018)/(b+.018))/.60).astype('f')
    valid=np.clip(np.asarray(trust,'f'),0,1)
    def band(sigma,previous):
        num=blur(difference*valid[:,:,None],sigma*px)
        weight=blur(valid,sigma*px)
        base=num/np.maximum(.0005,weight[:,:,None])
        if previous is not None:
            keep=smooth((weight-.08)/.48)
            base=base*keep[:,:,None]+previous*(1.-keep[:,:,None])
        return base
    slow=band(27.9,None)
    middle=band(9.4,slow)
    detail=band(2.77,middle)
    fine=band(.783,detail)
    finest=band(.45,fine)
    reach=np.clip(direct,0,1)[:,:,None]
    field=gains[0]*slow+gains[1]*(middle-slow)
    field+=(gains[2]*(detail-middle)+gains[3]*(fine-detail)+gains[4]*(finest-fine))*reach
    return field


def adapt(base,delta,lip,support,tone,tint):
    capped=bound_delta(delta,tone+.082*lip,tint+.067*lip)
    return np.clip(base*np.exp(capped*support[:,None]),.00055,.905)


def confidence(view,photo,render,parts,px):
    masks0=masks(view)
    optical=inflate(np.maximum.reduce([masks0[k] for k in ['frame','eyes','nostrils']]),6.*px)
    optical=np.maximum(optical,protected(view))
    opaque=np.maximum(masks0['brow'],masks0['scalp'])
    if 'lip_seam' in view['ann']:
        contact=stroke(opaque.shape,view['ann']['lip_seam'],OPT['contact_width_px']*px)
        optical=np.maximum(contact,optical)
    clear=(1.-optical)*(1.-opaque)*masks0['skin']
    direct=blur(clear,2.37*px)*clear
    reliability=specularity(photo,render)
    shadows=parts['beard'].astype('f')*(1.-masks0['lip'])
    # Isolated dark, thin ridges are more likely a shaft than diffuse pigmentation.
    lum=photo@np.array([.24,.66,.1],'f')
    dark=smooth((blur(lum,2.39*px)-lum-.018)/.077)
    direct*=1.-.97*dark*blur(shadows,2.37*px)
    return clear*(.19+.81*reliability)*direct, direct*reliability, clear


def references(parent,folder):
    from .appearance_metrics import compare_many
    history=[]
    for name in OPT['historical']:
        path=WORK/(name+'.json')
        if path.exists():
            candidate=read(path).get('best')
            if candidate and (WORK/candidate/'matched.png').exists():
                history.append(candidate)
    images={key:WORK/key/'matched.png' for key in dict.fromkeys([*history,parent.name])}
    where=folder/'historical'
    info=where/'scores.json'
    if info.exists():
        result=read(info)['runs']
        if list(result)!=list(images) or any(digest(p)!=result[k]['image_sha256'] for k,p in images.items()):
            raise ValueError('Visual evidence changed since the regional comparison')
    else:
        result=compare_many(images,where)['runs']
    measures={key:read(WORK/key/'metrics.json')['regions'] for key in images}
    profile={}
    for label,scale in OPT['zones'].items():
        known=[k for k in result if label in result[k]['distances'] and measures[k].get(label)]
        if not known or parent.name not in known:
            continue
        median=lambda k:measures[k][label]['delta_e76']
        semantic=lambda k:result[k]['distances'][label]
        loss=lambda k:np.log(semantic(k)+.016)+.54*np.log(median(k)+1.)
        best=min(known,key=loss)
        args=(semantic(best),semantic(parent.name),median(best),median(parent.name))
        profile[label]=dict(best=best,patch_and_deltaE=args,gain=scale*priority(*args))
    return profile


def split_color(data,tone,tint):
    lum=np.mean(data,axis=-1,keepdims=True)
    return tone*lum+tint*(data-lum)


def holdout(shape,side,fraction):
    y,x=np.ogrid[:shape[0],:shape[1]]
    return ((x//side)+3*(y//side))%round(1./fraction)==1


def exclusion(held,px):
    distance=cv.distanceTransform((1-held.astype('uint8')),cv.DIST_L2,5)
    return distance<=1.84*px


def calibration(view,parent,cfg,profile,folder):
    from .evaluate import sample_regions
    from .pigment import camera_update
    target=view['rgb'].astype('f')/255.
    h,w=target.shape[:2]
    fitted=load_rgb(parent/'matched.png',(w,h))
    px=view['row']['face_width_px']/710.
    parts=sample_regions(view)
    gain=np.full((h,w),.48,'f')
    norm=np.ones_like(gain)
    for name,entry in profile.items():
        zone=blur(parts[name].astype('f'),(6.3 if name=='lips' else 14.3)*px)
        k=1.4 if name=='skin' else 4.63
        gain+=zone*entry['gain']*k
        norm+=zone*k
    gain=gain/norm
    held=holdout((h,w),max(6,round(px*17.3)),OPT['holdout_fraction'])
    evidence,reach,uncovered=confidence(view,target,fitted,parts,px)
    train=evidence*(1.-exclusion(held,px))
    estimate,cam,optimal=camera_update(target,fitted,cfg['camera'],train,OPT['camera_gain'])
    cfg.update(camera=cam,quality=OPT['samples'])
    delta=correction(target,estimate,train,reach,cam['gamma'],px,OPT['bands'])
    field=split_color(delta,OPT['brightness'],OPT['tint'])
    # Under the rim only the slowly changing neighbourhood can propagate.
    extended=(.55+.45*blur(uncovered,8.86*px))*(1.-.69*protected(view))
    field*=((gain*extended)*OPT['gain'])[:,:,None]
    png(folder/'calibration.png',.5+1.04*field)
    png(folder/'observation.png',np.stack([evidence,train,held*evidence],axis=2))
    report=dict(used=int(np.count_nonzero(train>.3)),held=int(np.count_nonzero(held&(evidence>.3))),
        gain_percentiles=np.percentile(gain[evidence>.4],[5,50,95]),camera=cam,camera_optimum=optimal,
        caveat='Held blocks excluded from this diffuse residual step. Earlier fitting, regional priorities and identity scores use the same reference.')
    return field,report


def apply_field(parent,folder,field,limits,lip_override=None):
    valid=np.load(RAW/'valid.npy')
    # This mapping belongs to this exact geometry. Never alter the accepted parent.
    cached=folder/'registered.npz'
    if not cached.exists():
        project(folder)
    with np.load(cached) as mapping:
        use,ids=shared_indices(valid,mapping['index'])
        xy=mapping['screen'][use]
        trust=mapping['trust'][use]
    base=linear(load_rgb(parent/'albedo.png')[valid])
    lip=cv.imread(str(TEX/'lip.png'),0)[valid].astype('f')/255.
    data=sample(field,xy)
    previous=base[ids]
    moved=adapt(previous,data,lip[ids],trust,*limits)
    base[ids]=moved
    seams=write_color(folder,valid,base)
    return dict(projected=len(ids),seams=seams,mean_abs_srgb_change=np.mean(abs(srgb(moved)-srgb(previous))),
               change_percentiles=np.percentile(np.linalg.norm(moved-previous,axis=1),[50,90,99,100]))


def proposal(parent,folder,cfg,view):
    """Use independently aligned visual patches and colour to set regional update strengths. Recover calibrated chroma and log-reflectance bands without importing shadows or occluders."""
    cv.setNumThreads(6)
    prior=references(parent,folder)
    change,info=calibration(view,parent,cfg,prior,folder)
    applied=apply_field(parent,folder,change,OPT['limits'])
    return dict(prior=prior,correction=info,surface=applied,options=OPT)


def consistency(parent,folder,before,after,areas):
    from .analyze_photos import selected
    from .appearance_metrics import compare_many
    out=folder/'post'
    info=out/'scores.json'
    images={k.name:k/'matched.png' for k in (parent,folder)}
    if not info.is_file() or any(read(info)['runs'].get(k,{}).get('image_sha256')!=digest(v)
                                  for k,v in images.items()):
        compare_many(images,out)
    paired=read(info)['runs']
    dino=np.array([stat['weighted_distance'] for stat in paired.values()])
    shared=np.array([stat['sface_shared_landmarks'] for stat in paired.values()])
    detail=np.array([[val['distances'][k] for k in areas if k in val['distances']] for val in paired.values()])
    color=np.array([[stat['regions'][k]['delta_e76'] for k in areas if stat['regions'].get(k)]
                    for stat in [before,after]])
    return dict(dino=dino,aligned=shared,regional=detail,delta_e=color,
                zones=areas,feature_improved=bool(np.mean(detail[1])<np.mean(detail[0])),
                color_improved=bool(np.mean(color[1])<np.mean(color[0])))


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    data=consistency(parent,folder,before,after,list(OPT['zones']))
    view=selected()[0]
    mask=load_rgb(folder/'observation.png')[:,:,2]>.38
    photo=view['rgb'].astype('f')/255.
    diff=[np.mean(abs((load_rgb(place/'matched.png',photo.shape[1::-1])-photo)[mask]))
            for place in (parent,folder)]
    data.update(held_srgb_mae=diff)
    return diff[1]<diff[0] and (data['color_improved'] or data['feature_improved']),data
