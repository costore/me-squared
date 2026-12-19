"""Use bare and spectacle ray coverage to distinguish skin with missing evidence from visible landmarks."""
from . import ray_map
from .common import CP,ROOT,read,write,digest,TEX
from .regions import smooth
from .raster import sample
import numpy as np
import cv2 as cv

OPT=read(ROOT/'configs/uncovered.json')
WORK=CP/'feedback'


def plan(version,sha,opt=OPT):
    return dict(parent=version,sha=sha,without=opt['frame'],
                options=dict(ray_map.OPT,percent=100,samples=opt['samples'],seed=opt['seed']))


def occluded(uv,aperture,seen,observed):
    # A dark pixel is not evidence of an occlusion. The UV must have been
    # unavailable in the photo AND become visible to the Cycles camera.
    quality=sample(observed,uv).astype('f')
    return smooth((aperture-.51)/.36)*smooth((.69-seen)/.51)*smooth((.86-quality)/.39)


def support(frame,quality,valid,unit,opt=OPT):
    if frame.shape!=quality.shape or frame.shape!=valid.shape:
        raise ValueError('Mismatched coverage maps')
    dist=cv.distanceTransform((frame<.12).astype('u1'),cv.DIST_L2,5)/unit
    weight=smooth((opt['ring_px']-dist)/opt['falloff_px'])
    lo,hi=opt['confidence']
    core=weight*(1.-smooth((quality-lo)/(hi-lo)))*valid
    left=smooth((quality-opt['accept_confidence'])/(1.-opt['accept_confidence']))
    donors=smooth((opt['donor_px']-dist)/opt['falloff_px'])*left*valid*(core<.00001)
    return core,donors


def capture(src,lab,view,opt=OPT):
    from .runtime import blender
    from .feedback import load_rgb
    from .regions import linear
    from .generate_textures import png
    record=plan(src.name,digest(src/'portrait.blend'),opt)
    file=lab/'source.json'
    if file.exists() and read(file)!=record:
        raise ValueError('Different bare ray registration request')
    write(file,record)
    if not (lab/'valid.json').is_file() or 'hidden' not in read(lab/'valid.json'):
        blender('Second UV pass without eyewear','probe_uncovered',lab,file=src/'portrait.blend',log=lab/'map.log')
    check=read(lab/'valid.json')
    if (check['source']!=digest(file) or check['hidden']!=record['without'] or check['items']<2 or
         any(digest(lab/(k+'.exr'))!=v for k,v in check['files'].items())):
        raise ValueError('Missing or incomplete bare skin control')
    alb=linear(load_rgb(src/'albedo.png'))
    uv,w=ray_map.recover(ray_map.exposure(lab,'bare'),alb.shape[:2])
    observed=cv.imread(str(TEX/'observation.png'),cv.IMREAD_GRAYSCALE).astype('f')/255.
    direct=ray_map.exposure(lab,'control')
    fidelity=ray_map.audit(direct,uv,alb,w)
    through=WORK/'p168_field/rays'
    if read(through/'source.json')['sha']!=record['sha']:
        raise ValueError('The reference model changed between UV controls')
    with np.load(through/'visibility.npz') as z:
        hidden=occluded(uv,w,z['surface'],observed)
    rays=ray_map.exposure(lab,'visible')
    vis=np.clip(rays[:,:,2]/np.maximum(.008,ray_map.exposure(lab,'bare')[:,:,2]),0.,1.)
    regained=hidden*smooth(vis/opt['fibre_cutoff'])
    np.savez_compressed(lab/'lensless.npz',uv=uv,weight=w,hidden=regained,visible=vis)
    png(lab/'inference.png',np.dstack([regained,w*(1.-regained)*vis,1.-vis]))
    png(lab/'surface.png',np.clip(direct,0.,1.)**(1/2.2))
    info=dict(quality=fidelity,samples=int((regained>.68).sum()),
              footprint=digest(lab/'lensless.npz'),probe=digest(lab/'valid.json'),
              source=record,original=digest(through/'measurements.json'))
    info['pass']=bool(fidelity['l1']<opt['max_projection_error'] and info['samples']>=opt['min_hits'])
    write(lab/'test.json',info)
    return info


def harmonic(rgb,mask):
    """Multigrid initialization and local Laplace relaxation on unknown sites only."""
    if rgb.shape[:2]!=mask.shape or mask.all():
        raise ValueError('No valid Dirichlet boundary')
    data=np.asarray(rgb,'f')
    known=(~mask).astype('f')
    integral=data*known[...,None]
    levels=[]
    for i in range(7):
        levels.append((known,integral))
        if min(known.shape)<28:
            break
        known=cv.pyrDown(known)
        integral=cv.pyrDown(integral)
    mean=integral.sum((0,1))/max(1.e-6,known.sum())
    current=np.broadcast_to(mean,integral.shape).copy()
    neighbours=np.array([[0.,.25,0.],[.25,0.,.25],[0.,.25,0.]],'f')
    for strength,offset in reversed(levels):
        shape=strength.shape
        if current.shape[:2]!=shape:
            current=cv.pyrUp(current,dstsize=shape[::-1])
        dst=strength<1.-1.e-6
        current[~dst]=offset[~dst]
        for _ in range(51 if max(shape)<251 else 13):
            smoothened=cv.filter2D(current,-1,neighbours)
            current=smoothened*(1.-strength[...,None])+offset
    result=rgb.copy()
    result[mask]=current[mask]
    return result


def quilt(rgb,core,donor,opt=OPT):
    """Fill only the bandpass. Pool patches from nearby visible skin without mirroring anatomy."""
    from scipy.spatial import cKDTree
    from .gloss import mean
    import hashlib
    side=opt['patch']
    half=side//2
    if (side%2==0 or rgb.shape[:2]!=core.shape or core.shape!=donor.shape
            or np.any((core>.01)&(donor>.02)) or not np.isfinite(rgb).all()):
        raise ValueError('Invalid skin patch support')
    w=(donor>.33).astype('f')
    valid=cv.erode(w,np.ones((side,side),'u1'),borderType=cv.BORDER_CONSTANT,borderValue=0)
    yy,xx=np.where(valid>.5)
    stride=opt['donor_stride']
    keys=(yy%stride==0)&(xx%stride==0)
    coords=np.c_[yy[keys],xx[keys]]
    if len(coords)<8:
        raise ValueError('No visible texture patch dictionary')
    residual=(rgb-mean(rgb,w,opt['default_blur']))*w[...,None]
    value=(residual@np.array([.26,.66,.08],'f'))[...,None]
    high=value+opt['hue']*(residual-value)
    high=np.clip(high,-opt['clip'],opt['clip'])
    # Avoid transferring moles, hard crease edges and isolated bright dots.
    robust=cv.boxFilter(np.float32(abs(value[...,0])>opt['clip']),-1,(side,side))
    good=robust[tuple(coords.T)]<opt['extreme']
    if good.sum()>=8:
        coords=coords[good]
    tree=cKDTree(coords)
    rng=np.random.default_rng(opt['seed'])
    window=np.sin(np.pi*(np.arange(side,dtype='f')+.5)/side)**2
    window=(window[:,None]*window[None,:])[...,None]
    pad=np.pad(core,half)
    response=np.zeros((*pad.shape,3),'f')
    norm=np.zeros((*pad.shape,1),'f')
    centers=np.argwhere(cv.dilate(core,np.ones((side,side),'u1'))>.00001)
    centers=centers[(centers%opt['step']==0).all(axis=1)]
    count=min(len(coords),opt['candidates'])
    used=np.zeros(len(coords),int)
    distances,indices=tree.query(centers,k=count)
    chosen=[]
    for (y,x),d,ix in zip(centers,distances,indices,strict=True):
        row=np.s_[y:y+side,x:x+side]
        old=response[row]/np.maximum(norm[row],1.e-6)
        # Randomized shortlist with an overlap test to keep the local pore pattern continuous.
        preference=d/max(side,1)+used[ix]*1.41+rng.random(count)*.72
        candidates=ix[np.argsort(preference)[:4]]
        picked,match=None,np.inf
        weight=window*np.minimum(norm[row],1.)
        for k in candidates:
            u,v=coords[k]-half
            patch=high[u:u+side,v:v+side]
            diff=((patch-old)**2*weight).sum()/max(.02,weight.sum())
            if diff<match:
                match,picked=diff,k
        i,j=coords[picked]-half
        used[picked]+=1
        chosen.append([y,x,i,j])
        response[row]+=high[i:i+side,j:j+side]*window
        norm[row]+=window
    result=response[half:-half,half:-half]/np.maximum(norm[half:-half,half:-half],1.e-6)
    if not np.isfinite(result).all() or not chosen:
        raise ValueError('Empty patch transfer')
    xy=np.asarray(chosen,'i')
    info=dict(signature=hashlib.sha256(xy.tobytes()).hexdigest(),available=len(coords),
              unique=int(np.count_nonzero(used)),patches=len(chosen),max_reuse=int(np.max(used)),
              source_px=np.percentile(np.linalg.norm(xy[:,:2]-xy[:,2:]-half,axis=1),[10,50,95]))
    return (result*(core>0.)[...,None]*opt['scale']).astype('f'),info


def quality(value,region,donors,px,opt=OPT):
    from .regions import blur
    from .gloss import mean
    if region.sum()<32 or donors.sum()<32:
        raise ValueError('Insufficient optical support')
    bands=[]
    for sigma in opt['quality_bands']:
        energy=abs(value-blur(value,px*sigma))
        def avg(w):
            return float((energy*w).sum()/w.sum())
        reference=mean(energy,donors,px*opt['reference_sigma'])
        mass=blur(donors,px*opt['reference_sigma'])
        reference=np.where(mass<.015,avg(donors),reference)
        expected=(region*reference).sum()/region.sum()
        ratio=(avg(region)+opt['contrast_floor'])/(expected+opt['contrast_floor'])
        bands.append(dict(ratio=ratio,measured=avg(region),nearby=avg(donors),goal=expected))
    return dict(bands=bands,loss=float(np.mean([abs(np.log(row['ratio'])) for row in bands])))


def masks(ring,trust,valid,visible,unit,opt=OPT):
    from .regions import blur
    safe=np.clip(visible,0.,1.)*valid
    strength=smooth((blur(safe,max(1.,opt['inset_px']*.44*unit))-.12)/.87)
    return support(ring,trust,safe*strength,unit,opt)


def combine(rgb,core,filled,patch,shape,strength,opt=OPT):
    # Keep some underlying low-frequency signal, especially at asymmetric canthal folds.
    low=np.clip(filled-rgb,-opt['low_safety'],opt['low_safety'])
    change=(shape*low+strength*patch)*core[...,None]
    return np.clip(rgb+change,0.,1.)


def calibration(lab,view,src,opt=OPT):
    """Exclude chart boundaries, eyes and observed high-confidence features from the UV edit."""
    from .regions import masks as segmentation,inflate,blur
    from .generate_textures import png
    rays=lab/'bare'
    record=read(rays/'test.json')
    if not record['pass'] or record['footprint']!=digest(rays/'lensless.npz'):
        raise ValueError('Unverified bare surface')
    with np.load(rays/'lensless.npz') as data:
        uv,w,hidden,visible=(data[k] for k in ['uv','weight','hidden','visible'])
    valid=np.load(CP/'05_skin/valid.npy')
    unit=len(valid)/opt['atlas']
    px=view['row']['face_width_px']/710.
    def gray(path):
        raw=cv.imread(str(path),cv.IMREAD_GRAYSCALE)
        if raw.shape!=valid.shape:
            raise ValueError('Incompatible coverage map')
        return raw.astype('f')/255.
    frame=bridge(gray(TEX/'frame.png'))
    trust=gray(src/'trusted.png')
    xy=np.argwhere(frame>.12)
    lo,hi=xy.min(0),xy.max(0)+1
    pad=round(opt['pad_px']*unit)
    x,y=np.maximum(lo-pad,0)[::-1]
    r,b=np.minimum(hi+pad,valid.shape)[::-1]
    region=np.s_[y:b,x:r]
    local=uv-np.array([x,y],'f')
    screen,resolved=ray_map.reverse(local,w,(b-y,r-x),w.shape,ray_map.OPT['uv_edge_texel_limit'])
    tissue=segmentation(view)
    no_go=np.maximum.reduce([inflate(tissue[k],3.4*px) for k in ('eyes','nostrils','lip','scalp')])
    skin=(1.-no_go)*(1.-.91*tissue['brow'])*smooth((visible-.39)/.44)
    interior=cv.erode(valid.astype('u1'),np.ones((2*round(unit*14.)+1,)*2,'u1'))
    clearance=(smooth((resolved-.57)/.37)*sample(skin,screen)).astype('f')
    core,donor=masks(frame[region],trust[region],interior[region],clearance,unit,opt)
    if min((core>.43).sum(),(donor>.5).sum())<opt['min_extension']:
        raise ValueError('Insufficient UV support')
    regained=hidden*sample(core,local)
    carrier=sample(donor,local)
    claim=sample(core,local)
    direct=gray(TEX/'observation.png')[region]
    screen_w=(w*skin).astype('f')
    reliable=(core>.0001)&(trust[region]>=opt['confidence'][1])
    if np.any(reliable):
        raise ValueError('A high confidence texel was selected')
    measure=lab/'domain.npz'
    box=[int(q) for q in [x,y,r,b]]
    np.savez_compressed(measure,core=core,donor=donor,bounds=box,regained=regained,
          reference=carrier*screen_w,reveal=claim*screen_w,screen_w=screen_w)
    info=dict(uid=digest(rays/'test.json'),domain=digest(measure),source=src.name,
          atlas_box=box,support=int((core>.01).sum()),donors=int((donor>.25).sum()),
          high_trust_changed=int(reliable.sum()),hidden_uv=int(((core>.01)&(direct<.61)).sum()),
          transition_uv=int(((core>.01)&(direct>=.61)).sum()),visible_recovery=int((regained>.46).sum()))
    write(lab/'domain.json',info)
    png(lab/'source-atlas.png',np.dstack([core,donor,trust[region]*.41]))
    png(lab/'extension.png',np.dstack([regained,carrier*screen_w,claim*screen_w]))
    return info


def prepare(src,lab,view):
    capture(src,lab/'bare',view)
    return calibration(lab,view,src)


def bridge(frame):
    """Discard disconnected fragments of an arm over the ear or on a different UV chart."""
    count,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(frame>.12),connectivity=8)
    if count<2:
        raise ValueError('Missing UV coverage under the spectacles')
    area=stats[:,cv.CC_STAT_AREA]
    keep=area>area[1:].max()*.14
    keep[0]=False
    return frame*keep[labels]


def congruent(series,n):
    target={(i,k) for i in range(n) for k in ('capture','portrait')}
    if len(series)!=2*n or {(v['index'],v['light']) for v in series}!=target:
        return False
    return all(row[k]==series[0][k] for row in series for k in
               ('device','camera','settings','model','crop'))


def better(a,b,opt=OPT):
    return (b['loss']<=a['loss']*(1.-opt['deadline_gap']) and
            b['tail']<max(a['tail'],a.get('near_tail',0.))+opt['tail_limit'] and b['shift']<opt['max_tone_shift'])


def layers(src,lab,opt=OPT):
    """Prepare a screened diffuse extension with a deterministic local bandpass dictionary."""
    from .feedback import load_rgb
    from .generate_textures import png
    info=read(lab/'domain.json')
    if digest(lab/'domain.npz')!=info['domain']:
        raise ValueError('Changed UV inference footprint')
    x,y,r,b=info['atlas_box']
    old=load_rgb(src/'albedo.png')[y:b,x:r].copy()
    with np.load(lab/'domain.npz') as z:
        core,donor=z['core'],z['donor']
    low=harmonic(old,core>.036)
    grain,quilted=quilt(old,core,donor,opt)
    grain=dephase(grain,core,opt)
    data=lab/'pyramid.npz'
    np.savez_compressed(data,low=low,grain=grain)
    png(lab/'borrowed.png',np.clip(.5+grain*8.,0.,1.))
    proof=dict(source=src.name,albedo=digest(src/'albedo.png'),domain=info['domain'],
               signature=digest(data),patches=quilted,mask=int((core>.43).sum()))
    write(lab/'dictionary.json',proof)
    return proof


def synthesis(src,lab,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    if (lab/'dictionary.json').exists():
        info=read(lab/'dictionary.json')
        if (info['albedo']!=digest(src/'albedo.png') or info['signature']!=digest(lab/'pyramid.npz')
            or info['domain']!=digest(lab/'domain.npz')):
            raise ValueError('Changed albedo calibration')
    else:
        info=layers(src,lab,opt)
    with np.load(lab/'domain.npz') as z:
        core=z['core']
        x,y,r,b=z['bounds']
    uv=np.load(lab/'bare/lensless.npz')['uv']
    with np.load(lab/'pyramid.npz') as z:
        low,detail=z['low'],z['grain']
    xy=uv-[x,y]
    old=load_rgb(src/'albedo.png')[y:b,x:r].copy()
    for i,(a,k,_) in enumerate([[0.,0.,0.]]+opt['shades']):
        rgb=combine(old,core,low,detail,a,k,opt)
        png(lab/f'projection{i}.png',sample(rgb,xy))
    return info


def dephase(grain,core,opt=OPT):
    """Vary only the inferred pore phase, keeping the surrounding texture and base colour fixed."""
    h,w=core.shape
    rng=np.random.default_rng(opt['seed']+116)
    stride=opt['dephase_stride']
    source=rng.normal(size=(max(3,round(h/stride)),max(3,round(w/stride)),2)).astype('f')
    offset=cv.resize(source,(w,h),interpolation=cv.INTER_CUBIC)
    warp=offset*opt['jitter_texels']*smooth(core/.8)[...,None]
    y,x=np.mgrid[:h,:w].astype('f')
    warped=cv.remap(grain,x+warp[...,0],y+warp[...,1],cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
    return np.where((core>0.)[...,None],warped,grain)


def winner(results,opt=OPT):
    def evaluate(row):
        return sum(r['loss']+r['shift']*opt['shift_weight'] for r in row['fit'])
    def suitable(row):
        return all(better(a,b,opt) for a,b in zip(results[0]['fit'],row['fit'],strict=True))
    rows=[results[0]]+[row for row in results[1:] if suitable(row)]
    return min(rows,key=evaluate)['index']


def supported(a,b,opt=OPT):
    return all(better(v,u,opt) for split in ['fit','held'] for v,u in zip(a[split],b[split],strict=True))


def rectangle(roi,px,opt=OPT):
    x,y,w,h=cv.boundingRect(np.uint8(roi>.056))
    if min(w,h)<9:
        raise ValueError('Control covers too little skin')
    pad=round(px*opt['inspect_edge_px'])
    return [max(0,x-pad),max(0,y-pad),min(roi.shape[1],x+w+pad),min(roi.shape[0],y+h+pad)]


def partitions(roi,px,opt=OPT):
    y,x=np.ogrid[:roi.shape[0],:roi.shape[1]]
    k=max(11,round(39*px))
    valid=((x//k)+2*(y//k))%5==2
    width=max(2,round(px*opt['anchor_diameter']))
    key=np.ones((1+2*width,)*2,'u1')
    return [roi*cv.erode(np.uint8(g),key) for g in (~valid,valid)]


def relief(value,core,amount):
    out=value.copy()
    out[...,0]=np.clip(value[...,0]*(1.+core*amount),0.,1.)
    return out


def make_variations(src,lab,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    from .release_maps import channels
    if not (lab/'dictionary.json').exists():
        layers(src,lab,opt)
    proof=read(lab/'dictionary.json')
    if (proof['domain']!=digest(lab/'domain.npz') or proof['albedo']!=digest(src/'albedo.png')
            or proof['signature']!=digest(lab/'pyramid.npz')):
        raise ValueError('Different pigment calibration')
    inputs=channels(src,read(src/'params.json')['material'])
    with np.load(lab/'domain.npz') as z:
        x,y,r,b=z['bounds']
        core=z['core']
    place=np.s_[y:b,x:r]
    with np.load(lab/'pyramid.npz') as z:
        extend,grain=z['low'],z['grain']
    def variants(old,key):
        full=load_rgb(old)
        source=full[place].copy()
        rows=[]
        for i,(shape,strength,depth) in enumerate(opt['shades'],1):
            path=lab/'tests'/str(i)
            path.mkdir(exist_ok=True,parents=True)
            file=path/(key+'.png')
            settings=dict(shades=opt['shades'][i-1],channel=key,sha=digest(old),
                          patch=digest(lab/'dictionary.json'))
            if not file.is_file() or not file.with_suffix('.json').is_file():
                full[place]=(combine(source,core,extend,grain,shape,strength,opt) if key=='albedo'
                             else relief(source,core,depth))
                png(file,full,16)
                write(file.with_suffix('.json'),dict(settings=settings,sha=digest(file)))
            rec=read(file.with_suffix('.json'))
            if rec!={'settings':settings,'sha':digest(file)}:
                raise ValueError('Changed deocclusion variant')
            rows.append(dict(source=settings['sha'],sha=rec['sha']))
        return rows
    albedo=variants(src/'albedo.png','albedo')
    weight=variants(inputs['film'],'film')
    return [{}]+[dict(channels=dict(albedo=a,film=b)) for a,b in zip(albedo,weight,strict=True)]


def projection(src,lab,view,opt=OPT):
    from . import skin_transport
    from .waterline import border
    checks=make_variations(src,lab,view,opt)
    px=view['row']['face_width_px']/710.
    w,h=view['rgb'].shape[1::-1]
    with np.load(lab/'domain.npz') as d:
        crop=rectangle(np.maximum(d['reference'],d['reveal']),px,opt)
    size=[round(i*opt['proof_scale']) for i in [w,h]]
    request=dict(maps=checks,model=digest(src/'portrait.blend'),samples=opt['proof_samples'],
                 group=opt['frame'],crop=crop,border=border(crop,[w,h]),size=size,
                 seed=opt['inspection_seed'],rig=skin_transport.OPT)
    path=lab/'projection.json'
    if path.exists() and read(path)!=request:
        raise ValueError('Bare material study has changed')
    write(path,request)
    return request


def actual(src,lab,view,opt=OPT):
    from .runtime import blender
    from .production_batches import on
    import os
    request=projection(src,lab,view,opt)
    n=len(request['maps'])
    def batch(force_cpu):
        series=[]
        for light in ('capture','portrait'):
            needed=[]
            paths=[]
            for k in range(n):
                file=lab/'tests'/str(k)/(light+'.png')
                paths.append(file)
                if file.is_file():
                    row=read(file.with_suffix('.json'))
                    if (row['sha']!=digest(file) or row['settings']!=digest(lab/'projection.json')
                        or (k,light)!=(row['index'],row['light'])):
                        raise ValueError('Changed proof '+file.name)
                    if not force_cpu or row['device']=='CPU':
                        continue
                needed.append(k)
            for i in range(0,len(needed),3):
                block=needed[i:i+3]
                log=lab/f'{light}-{block[0]}-control.log'
                blender('Skin proof '+light,'probe_uncovered_material',lab,light,*block,
                        file=src/'portrait.blend',log=log)
            for file in paths:
                row=read(file.with_suffix('.json'))
                if row['sha']!=digest(file) or row['settings']!=digest(lab/'projection.json'):
                    raise ValueError('Unexpected display proof')
                series.append(row)
        return series
    records=batch(False)
    if not congruent(records,n):
        with on('CPU'):
            records=batch(True)
    if not congruent(records,n):
        raise ValueError('Physical illumination controls do not correspond')
    write(lab/'correspondence.json',records)
    return dict(device=records[0]['device'],count=len(records),crop=request['crop'],images=digest(lab/'correspondence.json'))


def judge(value,initial,weight,donors,px,opt=OPT):
    from .regions import blur
    record=quality(value,weight,donors,px,opt)
    active=weight>.16
    high=abs(value-blur(value,1.91*px))
    difference=abs(blur(value-initial,opt['surround_px']*px))
    return dict(record,tail=float(np.percentile(high[active],98)),
                near_tail=float(np.percentile(high[donors>.16],98)),
                shift=float(np.sum(difference*weight)/np.sum(weight)))


def safe(skin,eyes,data,opt=OPT):
    limits=opt['guard']
    d,s,m=data['dino'],data['aligned'],data['regional']
    return bool(skin[1]<skin[0]*limits['skin'] and eyes[1]<eyes[0]*limits['eyes'] and
                s[1]>s[0]-limits['sface'] and d[1]<d[0]*limits['dino'] and
                np.all(m[1]<=m[0]*limits['regional']))


def grade(lab,view,opt=OPT):
    from .feedback import load_rgb
    plan=read(lab/'projection.json')
    width,height=plan['size']
    px=width/view['rgb'].shape[1]*view['row']['face_width_px']/710.
    x,y,r,b=plan['crop']
    cut=np.s_[round(y*height/view['rgb'].shape[0])+4:round(b*height/view['rgb'].shape[0])-4,
               round(x*width/view['rgb'].shape[1])+4:round(r*width/view['rgb'].shape[1])-4]
    def mask(data,k):
        return cv.resize(data[k],(width,height),interpolation=cv.INTER_LINEAR)[cut].copy()
    with np.load(lab/'domain.npz') as data:
        ring=mask(data,'regained')
        blend=mask(data,'reveal')
        donor=mask(data,'reference')
    # Assess the hidden strip and its uncertain transition independently of the calibration camera.
    regions=partitions(.62*ring+.38*blend,px,opt)
    references=partitions(donor,px,opt)
    baseline=[]
    rows=[]
    for i in range(len(plan['maps'])):
        row=dict(index=i,fit=[],held=[])
        for side,light in enumerate(['capture','portrait']):
            path=lab/'tests'/str(i)/(light+'.png')
            rgb=load_rgb(path)
            if rgb.shape!=(height,width,3):
                raise ValueError('Missing calibrated view')
            value=rgb[cut]@np.array([.26,.66,.08],'f')
            if i==0:
                baseline.append(value)
            for key,roi,known in zip(['fit','held'],regions,references,strict=True):
                row[key].append(judge(value,baseline[side],roi,known,px,opt))
        rows.append(row)
        print('Uncovered',i,[[round(q['loss'],6) for q in row[k]] for k in ['fit','held']],flush=True)
    k=winner(rows,opt)
    good=k>0 and supported(rows[0],rows[k],opt)
    decisions=dict(trials=rows,selected=k,pass_both=good,actual=digest(lab/'correspondence.json'),
                 inferred=read(lab/'domain.json'),choices=opt['shades'],settings=digest(lab/'projection.json'))
    write(lab/'study.json',decisions)
    return decisions


def evaluate(src,lab,view,opt=OPT):
    actual(src,lab,view,opt)
    return grade(lab,view,opt)


class Weak(ValueError):
    pass


def ensure(src,lab,view):
    from .soft_skin import source_model
    from .gloss import common_capture,fingerprint
    chief=source_model()
    if not (lab/'domain.json').is_file():
        info=prepare(chief,lab,view)
    else:
        info=read(lab/'domain.json')
    if (read(lab/'bare/source.json')!=plan(chief.name,digest(chief/'portrait.blend')) or
        info['uid']!=digest(lab/'bare/test.json') or info['domain']!=digest(lab/'domain.npz')):
        raise ValueError('Changed bare-surface calibration')
    if (info['visible_recovery']<OPT['min_hits'] or info['high_trust_changed'] or
        digest(src/'trusted.png')!=digest(chief/'trusted.png')):
        raise Weak('No reliable separation between observations and occlusions')
    reference=fingerprint(chief)
    common_capture(reference,dict(fingerprint(src),albedo=reference['albedo']))


def proposal(parent,folder,cfg,view):
    """Reconstruct missing pigmentation under the fitted frame. Extend nearby measured bands over unseen sites with a distinct inference mask. Select from actual paired lensless Cycles proofs."""
    import shutil
    from .mesh_audit import seam_statistics
    from .release_maps import channels
    from .generate_textures import load_level
    from .feedback import load_rgb
    ensure(parent,folder,view)
    result=evaluate(parent,folder,view)
    if not result['pass_both']:
        raise Weak('No sustained improvement in the frame footprint under both lights')
    k=result['selected']
    sample=folder/'tests'/str(k)
    request=read(folder/'projection.json')
    approved=request['maps'][k]
    old=channels(parent,cfg['material'])
    _,_,q,u=load_level(0,1)
    report={}
    for name,item in approved['channels'].items():
        dest=folder/(name+'.png')
        src=old['base_color' if name=='albedo' else name]
        shutil.copyfile(sample/dest.name,dest)
        if digest(dest)!=item['sha'] or digest(src)!=item['source']:
            raise ValueError('Candidate response does not match accepted sample')
        seams=[seam_statistics(q,u,load_rgb(file)) for file in [src,dest]]
        if seams[1]['max_abs_rgb_255']>seams[0]['max_abs_rgb_255']+.001:
            raise Weak('Frame coverage changed a UV edge')
        report[name]=dict(item,seams=seams)
    cfg['material']['epidermis'].update(map=(folder/'film.png').relative_to(CP).as_posix(),
              sha=report['film']['sha'])
    cfg.update(native=dict(surface_response=dict(channels=report,choice=k)),quality=OPT['studio_samples'])
    return dict(shade=k,held=result['trials'][k]['held'],before=result['trials'][0]['held'],
        bare=read(folder/'bare/test.json'),coverage=read(folder/'domain.json'),origin=read(folder/'dictionary.json'),
        transfer=report,proof=digest(folder/'study.json'))


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    data=consistency(parent,folder,before,after,['periocular','eyes','forehead','nose','skin','head'])
    col=lambda part:[q['regions'][part]['delta_e76'] for q in [before,after]]
    skin,eyes=col('skin'),col('eyes')
    proof=read(folder/'study.json')
    row=proof['trials'][proof['selected']]
    ok=(safe(skin,eyes,data) and col('forehead')[1]<col('forehead')[0]*OPT['guard']['forehead']
        and supported(proof['trials'][0],row))
    return bool(ok),dict(**data,skin=skin,eyes=eyes,before=proof['trials'][0],after=row)


def main():
    from .revision import search
    from .analyze_photos import selected
    view=selected()[0]
    complete=(WORK/'p168_field/rays/measurements.json').is_file() and 'frames' in view['ann']
    search('pigment_balance','uncovered','p170_uncovered',proposal,criterion,
           'front bare_front bare_face face skin left45 right45 eye',
           '' if complete else 'No calibrated optical frame footprint',errors=(Weak,))


if __name__=='__main__':
    main()
