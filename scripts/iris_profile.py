"""Match visible radial limbal contrast separately for the two traversed spectacle lenses."""
import numpy as np
import cv2 as cv
from .common import read,write,ROOT,CP,digest
from .feedback import WORK,load_rgb
from .transport import LUMA

OPT=read(ROOT/'configs/iris-profile.json')
BASE=CP/'32_limbus'


def current(settings):
    active=settings['detailed']['stroma']['active']
    pose=settings['axis_shift_rad']
    return {side:np.asarray(pose[side])+[0.,np.deg2rad(active['pitch_deg'][i])]
            for i,side in enumerate('RL')}


def apply(settings,rotations):
    for side,move in zip('RL',rotations,strict=True):
        axis=settings['axis_shift_rad']
        axis[side]=(np.array(axis[side])+np.deg2rad(move)).tolist()


def sample(a,xy):
    return cv.remap(a,xy,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)


def luminance(a,points,sigma):
    h,w=a.shape[:2]
    x,y=np.maximum(np.floor(points.min((0,1))).astype('i')-8,0)
    u,v=np.minimum(np.ceil(points.max((0,1))).astype('i')+9,[w,h])
    subset=cv.GaussianBlur(a[y:v,x:u]@LUMA,(0,0),sigma)
    return sample(subset,(points-[x,y]).astype('f'))


def profile(image,open_eye,circle,opt=OPT):
    """Sample ray sections of the image inside the lid aperture. Reserve whole angular sectors."""
    x,y,r=circle
    span=np.linspace(.645,1.278,25,dtype='f')
    phi=np.arange(167)*2.*np.pi/167.
    xy=(np.stack([np.cos(phi),np.sin(phi)],1)[:,None,:]*(span[None,:,None]*r)+[x,y]).astype('f')
    distance=cv.distanceTransform(open_eye.astype('uint8'),cv.DIST_L2,5)
    weight=np.clip((sample(distance,xy)-.79)/(.101*r),0.,1.)
    rows=(weight[:,10:17].sum(1)>4.78)&(weight.sum(1)>11.)
    ids=np.flatnonzero(rows)
    if len(ids)<opt['minimum_rows']:
        raise ValueError('Too few visible limbal sectors')
    held=(ids//5)%4==1
    if min(np.sum(held),np.sum(~held))<4:
        raise ValueError('Too few independent visible limbal sectors')
    sigma=max(.65,.031*r)
    target=luminance(image,xy[ids],sigma)
    weight=weight[ids]*np.exp(-.5*((span-.99)/.172)**2)
    # Limit the influence of narrow glints, particularly on the obscured superior border.
    weight=weight*np.clip((.46-target)/.183,.085,1.)
    return dict(target=target,xy=xy[ids],weight=weight,sigma=sigma,
                fit_rows=ids[~held],held_rows=ids[held],held=held)


def measure(image,profile):
    a=profile['target']
    b=luminance(image,profile['xy'],profile['sigma'])
    w=profile['weight']
    def objective(mask):
        da,db=a[mask],b[mask]
        m=w[mask]
        point=np.mean(np.sum(m*np.minimum(.21,abs(da-db)),1)/(m.sum(1)+1.e-8))
        log=np.log((da+.052)/(db+.052))
        offset=np.sum(log*m,1,keepdims=True)/np.maximum(.001,m.sum(1,keepdims=True))
        residual=np.minimum(1.2,np.abs(log-offset))
        mag=np.average(residual,weights=m)
        detail=np.mean(np.minimum(.34,np.abs(np.diff(log,axis=1)))*np.minimum(m[:,1:],m[:,:-1]))
        return float(.56*point+.21*mag+.134*detail)
    return {key:objective(mask) for key,mask in [('fit',~profile['held']),
        ('held',profile['held']),('complete',np.ones_like(profile['held']))]}


def pair(scores,directions,right,left,opt=OPT):
    """Pair different rotations only within the permitted differential pitch and vergence."""
    trials=[]
    for i,da in enumerate(directions):
        for j,db in enumerate(directions):
            a=np.array(right)+da
            b=np.array(left)+db
            difference=abs(a[1]-b[1])
            vergence=a[0]-b[0]
            if difference>opt['max_difference_deg'] or not opt['vergence_deg'][0]<=vergence<=opt['vergence_deg'][1]:
                continue
            values=[scores[i][0],scores[j][1]]
            trials.append(dict(indices=[i,j],objective=.83*np.mean(values)+.17*max(values)+
               .00049*difference**2,vergence_deg=vergence,difference_deg=difference,
               corrections=[da,db],axes=[a,b]))
    if not trials:
        raise ValueError('No compatible ocular axes')
    return min(trials,key=lambda s:s['objective'])


def capture(parent,base=BASE,opt=OPT):
    from .runtime import blender
    from .lens_attention import material_edges
    base.mkdir(parents=True,exist_ok=True)
    opt_scene=read(parent/'params.json')['optical_scene']
    fit=read(CP/'03_relief/fit.json')['cameras'][0]
    hints=[eye['observed'] for eye in read(CP/'06_features/fit.json')['eyes']]
    spec=dict(sha256=digest(parent/'portrait.blend'),prior={k:v.tolist() for k,v in current(opt_scene).items()},
              registered=hints,poses=np.deg2rad(opt['directions_deg']).tolist(),
              frame=[fit['width'],fit['height']],samples=opt['probe_samples'])
    request=base/'inputs.json'
    if request.exists() and read(request)!=spec:
        raise ValueError('Different iris or initial gaze')
    write(request,spec)
    status=base/'complete.json'
    if not status.exists():
        blender('Per-eye angular sections','probe_gaze',base,file=parent/'portrait.blend',log=base/'profile.log')
    data=read(status)
    if data['source']!=digest(request) or any(len(data[k])!=len(spec['poses']) for k in ['png','material']):
        raise ValueError('Incomplete iris radiometry')
    centers=[]
    for i in range(len(spec['poses'])):
        path=base/('%02d.png'%i)
        label=base/('id_%02d.png'%i)
        if digest(path)!=data['png'][path.name] or digest(label)!=data['material'][label.name]:
            raise ValueError('Missing controls for real iris sections')
        centers.append(material_edges(load_rgb(label),hints))
    return np.array(centers)


def observed(view):
    from .regions import masks
    from .lens_attention import Exposure
    model=Exposure(view)
    ref=model(view['rgb'])
    target=view['rgb'].astype('f')/255.
    open_eye=masks(view)['eyes']>.55
    profiles=[profile(target,open_eye,row['edge']) for row in ref]
    return model,ref,profiles


def metrics(rgb,obs):
    from .lens_attention import errors
    model,truth,profiles=obs
    aligned=model(rgb)
    residual=errors(truth,aligned)
    sections=[measure(rgb.astype('f')/255.,support) for support in profiles]
    return dict(rgb=aligned,disparity=residual,sections=sections)


def axes(settings):
    from .glare import iris_frame
    return np.asarray([np.rad2deg(np.arcsin(iris_frame(e,settings)[:2,2]))
                       for e in read(CP/'06_features/fit.json')['eyes']])


def survey(view,parent,base=BASE,opt=OPT):
    from .lens_attention import composite_control,rgb8
    cv.setNumThreads(4)
    centers=capture(parent,base,opt)
    calibrated=observed(view)
    model,truth,parts=calibrated
    geometry=read(parent/'params.json')['optical_scene']
    origin=axes(geometry)
    controls=opt['directions_deg']
    results=[]
    baseline=rgb8(parent/'matched.png',view)
    costs=[]
    for i,angles in enumerate(controls):
        img=composite_control(baseline,rgb8(base/('%02d.png'%i),view),model.pupils)
        record=metrics(img,calibrated)
        disp=record['disparity']
        gap=np.maximum(0.,disp['edge_px']*0.53+disp['tracker_px']*0.47-.56)
        err=np.array([x['fit'] for x in record['sections']])
        training=err+opt['tracker_weight']*gap+opt['angular_prior']*np.linalg.norm(angles)**1.65
        costs.append(training)
        results.append(dict(record,angles_deg=angles,pupil_fit=centers[i],training=training))
        print('Limbus',angles,np.round(training,4),flush=True)
    target=pair(costs,controls,*origin,opt)
    chosen=target['indices']
    check={}
    for key in ['fit','held','complete']:
        check[key]=[np.mean([record['sections'][j][key] for j,record in enumerate(pair_)])
            for pair_ in [[results[0]]*2,[results[k] for k in chosen]]]
    answer=dict(reference=truth,axes=origin,selected=target,measurements=results,checks=check,
         rays=[dict(fit=len(p['fit_rows']),held=len(p['held_rows'])) for p in parts],
         control='Independent angular sectors are evaluated after fitting. The detector and the initial contour use the original photograph.')
    write(base/'study.json',answer)
    return answer


def proposal(parent,folder,cfg,view):
    """Measure the signed profile of the dark annulus separately in each visible iris. Rotate the actual optical assemblies on their gaze pivots. Bound the vertical difference and vergence and verify the refracted result on reserved sectors."""
    result=survey(view,parent)
    adopt=result['selected']
    apply(cfg['optical_scene'],adopt['corrections'])
    cfg['quality']=OPT['samples']
    write(folder/'axes.json',dict(previous=result['axes'],proposed=axes(cfg['optical_scene'])))
    return dict(settings=OPT,trace=digest(BASE/'study.json'),proposed=adopt,checks=result['checks'],
                sectors=result['rays'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .periocular import extract
    from .stroma import inspect
    from .complexion import consistency
    from .lens_attention import rgb8
    view=selected()[0]
    obs=observed(view)
    current=read(BASE/'study.json')
    raw=read(folder/'axes.json')
    final=np.asarray(raw['proposed'])
    valid=(abs(final[0,1]-final[1,1])<OPT['max_difference_deg'] and
           OPT['vergence_deg'][0]<=final[0,0]-final[1,0]<=OPT['vergence_deg'][1])
    records=[metrics(rgb8(d/'matched.png',view),obs) for d in (parent,folder)]
    support=np.array([[x['held'] for x in r['sections']] for r in records])
    total=np.array([[x['complete'] for x in r['sections']] for r in records])
    shift=[r['disparity']['score'] for r in records]
    check=inspect(view)
    exposure=[check(p/'matched.png')['complete']['score'] for p in (parent,folder)]
    measured=[e[0] for e in extract(folder,view)]
    geometry=valid and all(m['arc']['rmse']<1.32 and .91<m['radius']/m['reference'][2]<1.09 for m in measured)
    f=consistency(parent,folder,before,after,['eyes','periocular'])
    guard=OPT['guard']
    safe=(f['dino'][1]<f['dino'][0]*guard['dino'] and f['aligned'][1]>f['aligned'][0]-guard['identity'] and
          exposure[1]<exposure[0]*guard['iris'])
    start,end=current['checks']['held']
    local=(end<start and support[1].mean()<support[0].mean()*.996 and total[1].mean()<total[0].mean()
           and max(total[1]/total[0])<1.064 and shift[1]<shift[0]*.987)
    return bool(geometry and safe and local),dict(record=records,reference=obs[1],held=support,
           overall=total,apparent_error=shift,exposure=exposure,refracted=measured,axes=raw,**f)


def main():
    from .analyze_photos import selected
    from .surface_pass import search
    import sys
    parent=WORK/read(WORK/'rim_key.json')['best']
    opts=read(parent/'params.json').get('optical_scene',{})
    reason=''
    if ('stroma' not in opts.get('detailed',{}) or 'eyelids' not in selected()[0]['ann'] or
            not all(key in opts.get('axis_shift_rad',{}) for key in 'RL')):
        reason='Independent limbal measurements unavailable'
        write(BASE/'skipped.json',dict(reason=reason))
    search(sys.modules[__name__],'rim_key','annulus','p124_annulus',
           'front bare_front left45 eye bare_face',reason)


if __name__=='__main__':
    main()
