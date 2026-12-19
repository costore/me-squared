"""Recover a small number of off-axis specular sources from the lens and wet-eye highlights."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
import cv2 as cv
from scipy.optimize import lsq_linear
from .common import ROOT,CP,read,write,digest
from .feedback import WORK,load_rgb
from .regions import blur,smooth
from .transport import LUMA

OPT=read(ROOT/'configs/window-fit.json')


def axes(point,tilt,center=None):
    n=np.array(OPT['axis'] if center is None else center)-point
    n/=np.linalg.norm(n)
    a=np.cross(n,[0.,0.,1.])
    a/=np.linalg.norm(a)
    b=np.cross(a,n)
    c,s=np.cos(tilt),np.sin(tilt)
    return c*a+s*b,c*b-s*a


def project(origins,rays,card):
    p=np.asarray(card['location'])
    u,v=axes(p,card['tilt'])
    n=np.cross(u,v)
    d=rays@n
    ds=np.divide((p-origins)@n,d,out=np.full(len(d),np.nan),where=np.abs(d)>1.e-5)
    samples=origins+rays*ds[:,None]-p
    samples[ds<=0]=np.nan
    return np.column_stack((samples@u,samples@v))


def visible(uv,card):
    x=(uv/card['size']+.5)
    a=(x*card['panes'])%1.
    g=card['mullion']
    return ((x>0)&(x<1.)&(a>=g)&(a<=1.-g)).all(1)


def linear_fit(base,basis,target,weight,ridge,limit):
    """Robust bounded fit in linear RGB. Shared source geometry, independent spectral powers."""
    if np.sum(weight)<=0 or np.any(weight<0) or not np.isfinite(weight).all():
        raise ValueError('No reliable window rays')
    values=[]
    for c in range(3):
        J=basis[:,c,:].astype('d')
        delta=(target[:,c]-base[:,c]).astype('d')
        count=J.shape[1]
        mag=np.sqrt(weight/weight.sum())
        score=mag
        for _ in range(6):
            A=np.vstack([J*score[:,None],np.eye(count)*np.sqrt(ridge)])
            b=np.r_[delta*score,np.zeros(count)]
            result=lsq_linear(A,b,bounds=(0.,limit),method='bvls')
            if not result.success:
                raise ValueError(result.message)
            score=mag/np.power(1.+((J@result.x-delta)/.029)**2,.25)
        values.append(result.x)
    return np.stack(values,1)


def compare(a,b,w,px):
    w=np.asarray(w,'f')
    if np.sum(w)<=0.:
        raise ValueError('No visible iris points')
    w=w/w.sum()
    avg=lambda v:np.sum(w*v)
    def bands(x):
        y=x@LUMA
        z=y-blur(y,px*3.54)
        return np.maximum(blur(z,px*.69)-.007,0.),y-blur(y,1.38*px)
    ap,af=bands(a)
    bp,bf=bands(b)
    band=avg(np.abs(ap-bp))
    high=avg(np.abs(af-bf))
    tint=blur(b-a,px*1.18)
    chroma=avg(abs(tint-tint.mean(2,keepdims=True)).mean(2))
    broad=avg(abs(tint).mean(2))
    clipped=avg(np.maximum(0.,(b-a).max(2)-.224))
    tails=np.mean(abs(np.percentile(ap[w>0],[89,96,99,99.8])-np.percentile(bp[w>0],[89,96,99,99.8])))
    return dict(loss=2.24*band+.87*high+.93*broad+1.24*chroma+.327*tails+2.97*clipped,
         positive_edge=band,detail=high,chroma=chroma,broad=broad,glare=clipped,bright_distribution=tails)


def selection(view):
    from .regions import masks
    eyes=read(CP/'06_features/fit.json')['eyes']
    script=masks(view)
    h,w=view['rgb'].shape[:2]
    y,x=np.ogrid[:h,:w]
    weights=[]
    for form in eyes:
        u,v,r=form['observed']
        dist=((x-u)/(r*3.23))**2+((y-v)/(r*1.88))**2
        profile=smooth((1.3-dist)/.56)
        field=blur(script['eyes'],1.7)*.71+blur(script['eyes'],5.22)*.29
        weights.append((profile*(.054+field)*(1.-script['frame'])).astype('f'))
    region=np.maximum.reduce(weights)
    v,u=np.where(region>.001)
    box=[max(0,u.min()-8),max(0,v.min()-8),min(w,u.max()+9),min(h,v.max()+9)]
    rows=(x//3+3*(y//3))%7==2
    return weights,box,rows,view['row']['face_width_px']/710.


def aperture_candidates(dirs,p,coords,keys,delta,bright,weight,controls,opt):
    """Pursue a few regular off-axis slatted sources. Forbid a free angular texture."""
    from scipy.spatial import cKDTree
    axis=np.asarray(opt['axis'])
    distance=opt['distance_m']
    rel=p-axis
    # Project each ray onto a sphere enclosing the fitted glasses and head.
    dot=(rel*dirs).sum(1)
    span=-dot+np.sqrt(np.maximum(.0001,dot**2+distance**2-(rel**2).sum(1)))
    points=p+span[:,None]*dirs
    dist=points-axis
    weight=weight*controls
    valid=(dist[:,1]<-.25)&(weight>.012)
    query=np.flatnonzero(valid)
    if len(query)<60:
        raise ValueError('No visible reflecting surface')
    tree=cKDTree(points[query])
    anchors=bright*weight
    response=delta.copy()
    _,mapping=np.unique(coords,axis=0,return_inverse=True)
    results=[]
    # AR-coated polymer and tear film have very different reflectances.
    coeff=np.array([.00284,.00234,.0177],'f')[keys]
    power=coeff/coeff[0]
    for step in range(opt['count_per_eye']):
        gain=None
        merit=np.maximum(response,0.)*anchors**.41
        possible=valid&(response>.0012)
        seeds=[]
        for i in np.argsort(-merit):
            if not possible[i] or keys[i]!=(2 if step>=opt['count_per_eye']-opt['cornea'] else 0):
                continue
            if any((keys[i]==keys[j]) and np.linalg.norm(coords[i]-coords[j])<opt['distance_px']
                   for j in seeds):
                continue
            seeds.append(i)
            if len(seeds)==opt['seeds']:
                break
        if not seeds:
            break
        for i in seeds:
            pos=points[i]
            # Keep panels apart on the enclosing sphere to avoid coincident emitters.
            if any(np.linalg.norm(pos-row['location'])<max(.018,min(row['size'])*.52) for row in results):
                continue
            lookup=query[tree.query_ball_point(pos,.277)]
            if not len(lookup):
                continue
            card=dict(location=pos.tolist(),tilt=0.)
            uv=project(p[lookup],dirs[lookup],card)
            uv=np.nan_to_num(uv,nan=5.)
            # Cull illumination solutions which only recolor the invisible face,
            # and let the actual Cycles exposures decide signal strength.
            j=lookup
            for theta in np.deg2rad(opt['angles_deg']):
                c,s=np.cos(theta),np.sin(theta)
                coord=uv@np.array([[c,-s],[s,c]])
                for a,b,n,m,g in opt['templates']:
                    if (keys[i]==2 and b<.08) or (keys[i]!=2 and a>.18):
                        continue
                    visible=np.flatnonzero((np.abs(coord)<np.array([a,b])*.5).all(1))
                    if len(visible)<7:
                        continue
                    hit=((coord[visible]/[a,b]+.5)*[n,m])%1.
                    ids=j[visible[((hit>g)&(hit<1.-g)).all(1)]]
                    if len(ids)<5:
                        continue
                    val=power[ids]
                    e=weight[ids]*val
                    num=response[ids]@e
                    den=val@e+2.6
                    score=num/np.sqrt(den)
                    if gain is None or score>gain[0]:
                        gain=(score,ids,dict(location=pos.tolist(),tilt=theta,panes=[n,m],
                                   size=[a,b],mullion=g,interface=int(keys[i])),num/den)
        if gain is None or gain[0]<.007:
            continue
        q,ids,best,amplitude=gain
        results.append(dict(**best,energy_estimate=q,rays=len(ids)))
        # Several bounces can arrive at the same camera sample.
        bins=np.bincount(mapping[ids],weights=power[ids]*amplitude,minlength=int(mapping.max()+1))
        response-=bins[mapping]
    return results


def fit_sites(view,parent,rays,opt=OPT):
    weights,box,held,px=selection(view)
    source=view['rgb'].astype('f')/255.
    previous=load_rgb(parent/'matched.png',source.shape[1::-1])
    y=source@LUMA
    direction=cv.GaussianBlur(y,(0,0),.584*px)
    highlights=np.maximum(direction-blur(direction,4.07*px),0.)
    delta=blur((source-previous)@LUMA,.734*px)
    desired=delta-.31*blur(delta,6.9*px)+.319*highlights
    results=[]
    for i,plane in enumerate(weights):
        d=rays[rays[:,0]==i]
        xy=d[:,2:4].astype(int)
        p=d[:,4:7].astype('d')
        u=d[:,7:10].astype('d')
        k=d[:,1].astype(int)
        x,yy=xy.T
        keep=~held[yy,x]
        amplitude=desired[yy,x]
        bright=.019+highlights[yy,x]
        weight=plane[yy,x]
        choices=aperture_candidates(u,p,xy,k,amplitude,bright,weight,keep,opt)
        for j,row in enumerate(choices):
            results.append(dict(**row,eye=i,group=j))
    return results,box


class MissingHighlight(ValueError):
    pass


def bracket(view,parent,folder,opt):
    from .runtime import blender
    record=folder/'trace.json'
    if not record.exists():
        blender('glass-returns','probe_glass',folder,file=parent/'portrait.blend',log=folder/'trace.log')
    trace=read(record)
    file=folder/'specular.npy'
    if trace['hash']!=digest(file) or trace['scene']!=digest(parent/'portrait.blend'):
        raise ValueError('Different specular paths than registered')
    target=folder/'panels.json'
    if not target.exists():
        panels,box=fit_sites(view,parent,np.load(file),opt)
        if not panels:
            raise MissingHighlight('No supported window directions in the photograph')
        for pair in panels:
            pair.update(color=[1.,1.,1.],radiance=opt['luminance']*(.481 if pair['interface']==2 else 1.))
        form=dict(roughness=opt['roughness'],panels=panels)
        write(target,dict(form=form,scene=trace['scene'],box=box,wh=view['rgb'].shape[1::-1],
                          seed=opt['seed'],controls=opt,samples=opt['probe_samples']))
    schedule=read(target)
    if schedule['controls']!=opt or schedule['scene']!=trace['scene']:
        raise ValueError('Mismatched reflection test')
    n=len(schedule['form']['panels'])
    stat=folder/'measurements.json'
    if not stat.is_file() or any(not (folder/('%02d.exr'%i)).is_file() for i in range(n+1)):
        blender('window-basis','probe_panels',folder,file=parent/'portrait.blend',log=folder/'window.log')
    result=read(stat)
    if result['schedule']!=digest(target):
        raise ValueError('Measurements changed after tracing')
    return schedule,result


def reflectance(view,parent,folder,opt=OPT):
    from .practicals import to_linear,to_display
    from .generate_textures import png
    schedule,stat=bracket(view,parent,folder,opt)
    cam=read(parent/'params.json')['camera']
    w,h=schedule['wh']
    a,b,c,d=schedule['box']
    box=np.s_[b:d,a:c]
    weights,_,hold,px=selection(view)
    active=np.maximum.reduce(weights)[box]
    photo=view['rgb'][box].astype('f')/255.
    target=to_linear(photo,cam['gamma'],cam['exposure'])
    def read_image(i):
        path=folder/('%02d.exr'%i)
        if digest(path)!=stat['hashes'][i]:
            raise ValueError('Exposure changed after the measurements')
        rgb=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if rgb.shape[:2]!=(h,w) or not np.isfinite(rgb).all():
            raise ValueError('Window experiment outside plate bounds')
        return rgb[box][:,:,2::-1].copy()
    rows=schedule['form']['panels']
    base=read_image(0)
    # Uncorrelated low-level noise from different denoising solutions can be negative.
    raw=np.stack([read_image(i+1)-base for i in range(len(rows))],axis=3)
    response=blur(raw.reshape(d-b,c-a,-1),.71*px).reshape(raw.shape)
    K=np.maximum(response-.00038,0.)
    K*=smooth((blur(K.max((2,)),1.88*px)[:,:,None,:]-.00077)/.00376)
    training=active*(~hold[box])
    # Put more emphasis on the concentrated, bright part of the returned apertures.
    band=np.maximum((photo-blur(photo,2.26*px))@LUMA-.008,0.)
    training*=1.+1.84*smooth(band/.097)
    radiance=linear_fit(base.reshape(-1,3),K.reshape(-1,3,len(rows)),target.reshape(-1,3),
                training.flatten(),opt['ridge'],opt['gain_limit'])
    to_img=lambda rgb:to_display(rgb,cam['gamma'],cam['exposure'])
    def assess(x):
        return compare(photo,x,active*hold[box],px)
    initial=assess(to_img(base))
    choices=[]
    for factor in [.42,.74,.93,1.06]:
        coeff=np.minimum(radiance*factor,opt['gain_limit'])
        test=to_img(base+np.einsum('hwci,ic->hwc',raw,coeff))
        score=assess(test)
        choices.append(dict(factor=factor,gains=coeff,stats=score))
    best=min(choices,key=lambda a:a['stats']['loss'])
    output=[]
    for value,panel in zip(best['gains'],rows):
        high=value.max()
        result=dict(panel,radiance=float(high*panel['radiance']),
                    color=(value/max(.0001,high)).tolist())
        # Panels with little support still attenuate the studio background.
        # Exclude them unless they return measurable energy.
        if high>.024:
            output.append(result)
    if not output:
        raise MissingHighlight('No positive light power on the fitted sources')
    actual=to_img(base+np.einsum('hwci,ic->hwc',raw,best['gains']))
    png(folder/'prediction.png',np.vstack([photo,to_img(base),actual]))
    settings=dict(roughness=opt['roughness'],panels=output)
    summary=dict(initial=initial,fits=choices,selected=best,settings=settings,probe_peak=K.max((0,1)),
         rays=read(folder/'trace.json')['counts'],held=int(((active>.3)&hold[box]).sum()))
    write(folder/'spectrum.json',summary)
    return summary


def proposal(parent,folder,cfg,view):
    """Return narrow-angle off-camera illumination by reverse tracing both surfaces of the glasses and the cornea. Fit panel positions and tilt from physically reflected directions. Measure each panel in Cycles before estimating its bounded RGB power."""
    record=reflectance(view,parent,folder)
    cfg['optical_scene'].setdefault('detailed',{})['window']=record['settings']
    cfg['quality']=OPT['samples']
    return dict(settings=record['settings'],initial=record['initial'],predicted=record['selected']['stats'],
             rays=record['rays'],options=OPT,interpretation='Independent rectangular radiance panels, restricted to the reference studio and specular paths. No measured camera-space texture.')


def assessment(view,path):
    source=view['rgb'].astype('f')/255.
    test=load_rgb(path,source.shape[1::-1])
    masks,(a,b,c,d),held,px=selection(view)
    box=np.s_[b:d,a:c]
    def stats(m):
        return compare(source[box],test[box],m[box],px)
    active=np.maximum.reduce(masks)
    return dict(total=stats(active),check=stats(active*held),eyes=[stats(m) for m in masks])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    a,b=[assessment(view,d/'matched.png') for d in (parent,folder)]
    match=consistency(parent,folder,before,after,['eyes','periocular'])
    ok=(b['total']['loss']<a['total']['loss'] and b['check']['loss']<a['check']['loss'] and
        all(n['loss']<o['loss']*1.07 for o,n in zip(a['eyes'],b['eyes'])) and
        match['dino'][1]<match['dino'][0]*OPT['dino_factor'] and
        match['aligned'][1]>match['aligned'][0]-OPT['aligned_difference'])
    return bool(ok),dict(before=a,after=b,**match)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .analyze_photos import selected
    reason='' if ('frames' in selected()[0]['ann'] and read(CP/'06_features/fit.json')['glasses']) else 'No observed glazing'
    search(sys.modules[__name__],'rebalance','glazing','p93_panels','eye face front left45 right45',
           reason,errors=(MissingHighlight,))
