"""Recover low-frequency colour under cropped hair from actual surface derivatives."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import numpy as np
from .common import ROOT,CP,read,write,digest
from .regions import smooth

WORK=CP/'feedback'
OPT=read(ROOT/'configs/scalp-colour.json')


class Unmeasured(ValueError):
    pass


def schedule(opt=OPT):
    h=np.array([[0,0,0],[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])
    return np.c_[1.+h*np.asarray(opt['strength']),np.ones((5,5))].tolist()


def slopes(stack,opt=OPT):
    a=np.array(schedule(opt),'f')[:,:3]-1.
    if len(stack)!=len(a) or stack.shape[-1]!=3 or not np.isfinite(stack).all():
        raise ValueError('Incomplete underlying tissue exposure')
    return np.einsum('kc,c...d->...dk',np.linalg.pinv(a),stack-stack[0],optimize=True)


def response(photo,base,jac,mask,held,px,opt=OPT):
    """Local ridge regression in linear reflectance factors with spatially disjoint checks."""
    import cv2 as cv
    sx,sy=np.array(opt['ellipsoid'])*px
    def filter2(l):
        return cv.GaussianBlur(l.astype('f'),(0,0),sx,sigmaY=sy,borderType=cv.BORDER_CONSTANT)
    w=mask*(~held)
    diff=photo-base
    # Downweight mismatches of single hairs, retaining colour shifts within the scalp.
    weight=w/np.maximum(1.,np.linalg.norm(diff,axis=-1)/opt['loss_cap'])
    den=filter2(weight)
    f=filter2((weight[...,None,None]*jac).reshape(*w.shape,9)).reshape(jac.shape)
    f/=np.maximum(.0001,den[...,None,None])
    y=filter2(weight[...,None]*diff)/np.maximum(.0001,den[...,None])
    transpose=f.swapaxes(-2,-1)
    b=transpose@f+opt['Tikhonov']*np.eye(3,dtype='f')
    x=np.linalg.solve(b,transpose@y[...,None])[...,0]
    power=np.sqrt((f*f).sum(axis=(-1,-2))/3.)
    gate=smooth(den/.23)*smooth((power-.026)/opt['confidence'])*mask
    limit=np.array(opt['max_delta'],'f')
    return np.clip(x,-limit,limit)*gate[...,None]


def change(flat,ids,delta,factor):
    from .regions import linear,srgb
    if (len(np.unique(ids))!=len(ids) or delta.shape!=(len(ids),3) or np.any(ids<0) or
           np.any(ids>=len(flat)) or not np.isfinite(delta).all() or not 0.<=factor<=1.52):
        raise ValueError('Invalid scalp adjustment')
    out=flat.copy()
    out[ids]=srgb(np.clip(linear(flat[ids])*(1.+factor*delta),0.,1.))
    return out


def support(view,opt=OPT):
    from .whisker_field import boundaries
    line=np.asarray(view['ann']['hairline'])
    mid=line[[0,-1],0].mean()
    px=view['row']['face_width_px']/710.
    width,up,down=np.asarray(opt['support'])*px
    high=line[:,1].min()
    x,y=np.maximum(0,np.floor([mid-width,high-up]).astype(int))
    r,b=np.minimum(view['rgb'].shape[1::-1],np.ceil([mid+width,high+down]).astype(int))
    xx,yy=np.meshgrid(np.arange(x,r),np.arange(y,b))
    dx=(xx-mid)/px
    dy=(boundaries(line,xx)-yy)/px
    cap=smooth((dy+16.)/15.)*smooth((104.-dy)/33.)
    cap*=smooth((width/px-abs(dx))/41.)*smooth(np.minimum(yy-y,b-yy-1)/(19.*px))
    block=max(4,round(opt['block']*px))
    test=(xx//block+2*(yy//block))%5==1
    if cap.sum()<opt['minimum']*.25:
        raise Unmeasured('Too little observed hairline')
    return dict(photo=view['rgb'][y:b,x:r].astype('f')/255.,weight=cap.astype('f'),
                held=test,px=px,box=[int(t) for t in (x,y,r,b)],area=np.s_[y:b,x:r])


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    from .labial_light import OPT as spec
    from .feedback import load_rgb
    target=support(view,opt)
    result=series(src,lab,view,'labial_light',dict(names=spec['channels']),schedule(opt),
                  target['box'],opt['seed'],opt['samples'])
    plates=np.stack([load_rgb(result/f'{i:03d}.png')[target['area']] for i in range(len(schedule(opt)))])
    response_matrix=slopes(plates,opt)
    field=response(target['photo'],plates[0],response_matrix,target['weight'],target['held'],target['px'],opt)
    np.savez(lab/'field.npz',gain=field)
    active=target['weight']>.61
    report=dict(source=src.name,model=digest(src/'portrait.blend'),options=opt,rect=target['box'],
                paths=result.relative_to(CP).as_posix(),matrix=digest(lab/'field.npz'),observations=digest(result/'series.json'),
                median=np.median(response_matrix[active],0),estimates=np.percentile(field[active],[5,25,75,95],axis=0))
    write(lab/'measurement.json',report)
    print('Scalp factors',report['estimates'],flush=True)
    return report


def score(target,image,opt=OPT):
    from .transport import LUMA
    from .regions import blur
    w=target['weight']
    held=target['held']
    if (w[held].sum()<100 or w[~held].sum()<100 or image.shape!=target['photo'].shape or not np.isfinite(image).all()):
        raise Unmeasured('Invalid holdout')
    actual=target['photo']
    out={}
    for sel in [False,True]:
        weights=w*(held==sel)
        def low(a,scale):
            f=blur(weights,target['px']*scale)
            t=blur(a*weights[...,None],target['px']*scale)
            return t/np.maximum(.0001,f[...,None])
        def mean(a):
            return float(np.average(a,weights=weights))
        v=low(image-actual,6.1)
        light=v@LUMA
        hue=mean(np.linalg.norm(v-light[...,None],axis=2))
        luma=mean(abs(light))
        def detail(img):
            d=img@LUMA
            return np.sqrt(np.maximum(0.,low(((d-blur(d,.91*target['px']))**2)[...,None].repeat(3,2),6.1)[...,0]))
        structure=mean(abs(detail(image)-detail(actual)))
        out['held' if sel else 'fit']=.36*luma+.46*hue+.18*structure
        if sel:
            out.update(luma=luma,hue=hue,structure=structure,red_clip=mean(image[:,:,0]>=.998))
    return out


def approve(a,b,opt=OPT):
    g=opt['limits']
    return (all(b[k]<=a[k]*g[k]+1.e-8 for k in ('fit','held','luma','hue','structure')) and
           b['red_clip']<=a['red_clip']+g['red_clip'] and b['held']<a['held'])


def bind(parent,lab,view,opt=OPT):
    """Use displaced UV rays without the hair mask, then limit by measured radiometric leverage."""
    import cv2 as cv
    from . import ray_map as rays
    from .generate_textures import load_level
    from .lid_continuity import keep,divisions
    from .raster import sample
    guide=WORK/'p168_field/rays'
    if not (guide/'measurements.json').exists():
        guide=lab/'rays'
        if not (guide/'measurements.json').exists():
            rays.invert(parent,guide)
    info=read(guide/'measurements.json')
    if (not info['pass'] or info['geometry']!=digest(parent/'delta.npy') or
             info['lens']!=digest(parent/'optics.npz') or info['sculpt']!=read(parent/'params.json')['material']['bake_dir']):
        raise Unmeasured('Changed surface displacement')
    target=support(view,opt)
    meta=read(lab/'measurement.json')
    source=lab/'field.npz'
    if meta['matrix']!=digest(source) or meta['source']!=parent.name:
        raise ValueError('Changed optical field')
    with np.load(source) as field:
        gain=field['gain']
    uv_shape=cv.imread(str(parent/'albedo.png'),cv.IMREAD_UNCHANGED).shape[:2]
    unmasked=rays.exposure(guide,'bare')
    if unmasked.shape[:2]!=view['rgb'].shape[:2]:
        raise Unmeasured('Unknown UV scale')
    coords,confidence=rays.recover(unmasked[target['area']],uv_shape)
    xy,weight=rays.reverse(coords,confidence,uv_shape,gain.shape[:2],rays.OPT['uv_edge_texel_limit'])
    valid=(weight>.73)&(xy[:,:,0]>.5)&(xy[:,:,1]>.5)&(xy[:,:,0]<gain.shape[1]-1.5)&(xy[:,:,1]<gain.shape[0]-1.5)
    y,x=np.nonzero(valid)
    values=sample(gain,xy[y,x])
    distance=cv.distanceTransform(valid.astype('u1'),cv.DIST_L2,5)
    active=smooth((distance[y,x]-1.1)/opt['mask_edge'])*weight[y,x]
    _,_,q,u=load_level(0,1)
    active*=keep(np.c_[x,y],divisions(q,u,uv_shape))
    offset=values*active[:,None]
    selected=np.max(abs(offset),-1)>1.e-4
    ids=np.ravel_multi_index((y[selected],x[selected]),uv_shape)
    if len(ids)<opt['minimum']:
        raise Unmeasured('Too little skin visible through the crop')
    save=lab/'reflectance.npz'
    np.savez(save,index=ids,delta=offset[selected])
    record=dict(sha=digest(save),calibration=digest(lab/'measurement.json'),lens=digest(guide/'bare.exr'),
                support=int(len(y)),selected=len(ids),average=np.mean(abs(offset[selected]),0))
    write(lab/'field.json',record)
    print('Supported scalp',record['selected'],record['average'],flush=True)
    return ids,offset[selected]


def trials(src,lab,view,ids,delta,opt=OPT):
    import cv2 as cv
    from .runtime import blender
    from .feedback import load_rgb
    from .generate_textures import png
    from .waterline import border
    area=support(view,opt)
    rect=area['box']
    folder=lab/'tests'
    raw=load_rgb(src/'albedo.png')
    plans=[dict()]
    for i,strength in enumerate(opt['bars'],1):
        dst=folder/f'shader_{i:02d}'/'albedo.png'
        dst.parent.mkdir(parents=True,exist_ok=True)
        img=change(raw.reshape(-1,3),ids,delta,strength).reshape(raw.shape)
        png(dst,img,16)
        plans.append(dict(channels=dict(albedo=dict(sha=digest(dst)))))
    size=list(view['rgb'].shape[1::-1])
    job=dict(sha=digest(src/'portrait.blend'),version=src.name,study='registered',size=size,box=rect,
             limits=border(rect,size),options=dict(seed=opt['seed']+381,samples=opt['verify_samples'],steps=plans))
    file=folder/'plan.json'
    if file.exists() and read(file)!=job:
        raise ValueError('Changed hairline simulation')
    write(file,job)
    doc=folder/'results.json'
    if not doc.exists():
        blender('Scalp chromatic validation','probe_palpebral',folder,file=src/'portrait.blend',log=folder/'cycles.log')
    photos=read(doc)
    if len(photos)!=len(plans) or len(set(x['device'] for x in photos))!=1:
        raise Unmeasured('Incomplete common-device control')
    rows=[]
    for i,item in enumerate(photos):
        path=folder/f'{i:02d}.png'
        if item['index']!=i or item['source']!=digest(file) or item['sha']!=digest(path):
            raise ValueError('Stale hairline control')
        rows.append(score(area,load_rgb(path)[area['area']],opt))
        print('Scalp',i,rows[-1],flush=True)
    return rows


def study(src,lab,view,opt=OPT):
    info=capture(src,lab,view,opt)
    ids,delta=bind(src,lab,view,opt)
    rows=trials(src,lab,view,ids,delta,opt)
    pick=min(range(1,len(rows)),key=lambda i:rows[i]['fit'])
    report=dict(version=src.name,measurement=info,results=rows,pick=pick,verified=approve(rows[0],rows[pick],opt))
    write(lab/'study.json',report)
    return report


def proposal(parent,folder,cfg,view):
    """Fit the colour of exposed skin between short hairs from four orthogonal Cycles RGB perturbations. Use only the estimated low frequency colour factor, preserve UV boundaries and the actual strand occlusion, then re-render four strengths with independent sampling."""
    import cv2 as cv
    from .hidden_skin import splice
    from .lid_continuity import valid
    from .mesh_audit import seam_statistics
    from .generate_textures import load_level
    from .palpebral import map_data
    src=WORK/read(WORK/'temple_density.json')['best']
    if (digest(src/'delta.npy')!=digest(parent/'delta.npy') or
            cfg['hair_variant']!=read(src/'params.json')['hair_variant']):
        raise Unmeasured('Underlying surface or hair changed')
    lab=folder/'calibration'
    info=study(src,lab,view)
    if not info['verified']:
        raise Unmeasured('Scalp held-out colour did not improve')
    fitted=lab/'tests'/('shader_%02d'%info['pick'])/'albedo.png'
    path=parent/'albedo.png'
    def raw(f):
        return cv.imread(str(f),cv.IMREAD_UNCHANGED)
    result=splice(raw(src/'albedo.png'),raw(fitted),raw(path))
    target=folder/'albedo.png'
    tmp=folder/'albedo.partial.png'
    if not cv.imwrite(str(tmp),result,[cv.IMWRITE_PNG_COMPRESSION,2]):
        raise IOError('Cannot install scalp colour')
    tmp.replace(target)
    _,_,q,uv=load_level(0,1)
    seams=[seam_statistics(q,uv,map_data(a)) for a in (path,target)]
    if not valid(*seams):
        raise Unmeasured('Scalp chart edge changed')
    signal=read(lab/'field.json')
    update=dict(source=digest(path),sha=digest(target),seams=seams)
    cfg['native']=dict(surface_response=dict(channels=dict(albedo=update),active=signal['selected']))
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(details=info,location=signal,material=update,limitation='Single-view reflected colour estimate under short hair.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    from .analyze_photos import selected
    view=selected()[0]
    target=support(view)
    a,b=[score(target,load_rgb(place/'matched.png',view['rgb'].shape[1::-1])[target['area']])
         for place in (parent,folder)]
    details=consistency(parent,folder,before,after,['hair','forehead','head'])
    g=OPT['limits']
    ok=approve(a,b) and details['dino'][1]<details['dino'][0]*g['dino']
    ok=ok and details['regional'][1,0]<details['regional'][0,0]*g['scalp']
    ok=ok and details['aligned'][1]>details['aligned'][0]-g['id']
    ok=ok and after['regions']['skin']['delta_e76']<before['regions']['skin']['delta_e76']+g['skin']
    return bool(ok),dict(before=a,after=b,**details)


def main():
    from .revision import search
    from .analyze_photos import selected
    src=WORK/read(WORK/'lid_continuity.json')['best']
    ok='hairline' in selected()[0]['ann'] and (src/'optics.npz').exists()
    search('lid_continuity','scalp_colour','p176_roots',proposal,criterion,
           'front face left45 right45 left90 right90','' if ok else 'No registered scalp pixels',errors=(Unmeasured,))


if __name__=='__main__':
    main()
