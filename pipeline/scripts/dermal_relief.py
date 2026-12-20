"""Synthesize human-scale pores, raised shoulders and broken microfurrows in two physical charts."""
import numpy as np
from .common import ROOT,read,write,digest
from .journal import signature
from . import nasal_chart as nose

OPT=read(ROOT/'configs/dermal-relief.json')
PAGE=nose.a.PAGE


def project(surface,alar,gate,weight,opt=OPT):
    if (surface.shape!=alar.shape or surface.shape!=(len(gate),2) or weight.shape!=gate.shape or
        not np.isfinite([surface,alar]).all() or not np.isfinite([gate,weight]).all() or
          min(gate.min(),weight.min())<0. or max(gate.max(),weight.max())>1.):
        raise ValueError('Unknown skin surface')
    a=(surface+opt['face_origin'])/opt['mm']
    b=(alar*opt['nose_scale']+opt['nose_origin'])/opt['mm']
    upper=(gate*(1.-weight))>0.
    lower=weight>0.
    if (not lower.any() or not upper.any() or np.min(a[upper,1])<=opt['separation']
         or np.max(b[lower,1])>=opt['separation'] or min(a[upper].min(),b[lower].min())<.001
         or max(a[upper].max(),b[lower].max())>.999):
        raise ValueError('Chart overlap')
    return a.clip(0.,1.).astype('f'),b.clip(0.,1.).astype('f')


def pattern(rng,opt):
    from scipy.spatial import cKDTree
    n=round(opt['density']*opt['mm']**2)
    raw=rng.uniform(0.,opt['mm'],(n,2))
    if n<64 or opt['inhibit_mm']<=0. or not 1.<=opt['max_aspect']<=2.:
        raise ValueError('Unexpected density')
    close=cKDTree(raw).query_pairs(opt['inhibit_mm'],output_type='ndarray')
    mask=np.ones(n,bool)
    mask[close[:,1]]=False
    raw=raw[mask]
    n=len(raw)
    distance=cKDTree(raw).query(raw,2)[0][:,1]
    r=rng.lognormal(np.log(opt['sigma_mm']),opt['log_sigma'],n).clip(*opt['radius_range_mm'])
    aspect=1.+rng.beta(1.5,2.2,n)*(opt['max_aspect']-1.)
    heading=rng.uniform(-np.pi,np.pi,n)
    depth=np.clip((r/opt['sigma_mm'])**.46*rng.uniform(.38,1.17,n),.27,1.57)
    report=dict(count=n,mean_per_mm2=n/opt['mm']**2,min_distance_mm=float(distance.min()),
           gap=np.percentile(distance,[10.,50.,90.]).tolist(),radius=np.percentile(r,[10.,50.,90.]).tolist())
    return raw,r,aspect,heading,depth,report


def marks(rng,opt):
    import cv2 as cv
    w=opt['width']
    ppm=w/opt['mm']
    if not 17.<=ppm<=49. or not 0.<opt['stamp_mm']<1.:
        raise ValueError('Unexpected scale')
    centers,r,aspect,theta,amps,rec=pattern(rng,opt)
    depth=np.zeros(w*w,'f')
    rim=np.zeros(w*w,'f')
    radius=int(np.ceil(opt['stamp_mm']*ppm))
    o=np.arange(-radius,radius+1,dtype='i')
    du,dv=np.meshgrid(o,o)
    dx,dy=du.ravel(),dv.ravel()
    coords=(centers*ppm).astype('f')
    pixels=np.rint(coords).astype('i')
    frac=(coords-pixels).astype('f')
    amp,angle,major,minor=[a[:,None].astype('f') for a in (amps,theta,r*np.sqrt(aspect)*ppm,r/np.sqrt(aspect)*ppm)]
    for s in range(0,len(r),2600):
        sl=slice(s,s+2600)
        x=dx.astype('f')-frac[sl,0,None]
        y=dy.astype('f')-frac[sl,1,None]
        idx=(pixels[sl,1,None]+dy)*w+pixels[sl,0,None]+dx
        idx=idx.clip(0,w*w-1)
        c=np.cos(angle[sl])
        sn=np.sin(angle[sl])
        u=(x*c+y*sn)/major[sl]
        v=(-x*sn+y*c)/minor[sl]
        # A slightly irregular aperture and a partial, non-concentric rim.
        h=u+.085*v*np.sin(v*1.74+angle[sl])
        d=np.maximum(0.,h*h+v*v)
        hole=np.exp(-.78*d)*amp[sl]
        arch=(np.exp(-((np.sqrt(d)-1.64)/.53)**2)*np.sqrt(amp[sl])
              *(.64+.31*np.tanh(.8*(u+v))))
        np.maximum.at(depth,idx,hole)
        np.maximum.at(rim,idx,arch)
    radius_blur=max(.45,.019*ppm)
    def smooth(im):
        a=im.reshape(w,w)
        # Entries within 1 mm of the image boundary are never used.
        a[:radius]=0.
        a[-radius:]=0.
        a[:,:radius]=a[:,-radius:]=0.
        return cv.GaussianBlur(a,(0,0),radius_blur)
    return smooth(depth),smooth(rim),rec


def fabricate(opt=OPT):
    import cv2 as cv
    rng=np.random.default_rng(opt['seed'])
    w=opt['width']
    height,rim,rec=marks(rng,opt)
    def smooth(mm,ratio=1.):
        ny=max(4,round(opt['mm']/mm))
        nx=max(4,round(ny*ratio))
        a=rng.standard_normal((ny,nx),dtype='f')
        return cv.resize(a,(w,w),interpolation=cv.INTER_CUBIC)
    variation=(1.+.265*smooth(opt['bed_mm'])).clip(.41,1.44)
    grain=smooth(opt['grain_mm'],.85)
    a,b=opt['cell_mm']
    cells=smooth(a,.85)
    shift=smooth(b,1.24)
    # Irregular furrows whose slope and width change from one cell to another.
    line=np.exp(-(cells/.133)**2)*(.55+.27*shift).clip(.05,1.)
    line+=.68*np.exp(-(shift/.16)**2)*(.56+.24*cells).clip(.05,1.)
    pore=height*variation
    ridge=rim*variation
    pigment=(pore*.83-.143*ridge+.113*line+.011*grain)
    relief=(-pore+.351*ridge-.238*line+.036*grain)
    gloss=(-.45*pore+.136*ridge+.34*line+.16*grain+.075*shift)
    out=np.empty((w,w,3),np.uint8)
    for i,(src,gain) in enumerate([(relief,111.),(pigment,119.),(gloss,121.)]):
        mid=src.mean(dtype='d')
        for j in range(0,w,opt['step']):
            r=slice(j,j+opt['step'])
            out[r,:,i]=np.rint(128.+(src[r]-mid)*gain).clip(0,255)
    return out,rec


def bake():
    import cv2 as cv
    cv.setNumThreads(4)
    mesh,status=nose.solve()
    plan=dict(sheet=status['sha'],config=OPT,solver=digest(__file__))
    root=mesh/('detail-'+signature(None,plan,[])[:13])
    root.mkdir(parents=True,exist_ok=True)
    source=mesh/'fields.npz'
    cache=root/'stamps.npz'
    out=root/'Furrows.png'
    receipt=root/'bake.json'
    if not receipt.is_file():
        with np.load(source) as q:
            upper,lower=project(q['global_uv'],q['nasal_uv'],q['gate'],q['crossfade'])
            np.savez_compressed(cache,uv=upper,nasal=lower,weight=q['gate'],blend=q['crossfade'],
                                posed=q['photo'],faces=q['mesh'])
        field,details=fabricate()
        code=field[::5,::5].astype(float)
        central=np.mean(code,axis=(0,1))
        clip=((code==0)|(code==255)).mean(axis=(0,1))
        corr=np.corrcoef(code.reshape(-1,3).T)
        if np.max(abs(central-128.))>1. or np.max(clip)>.005 or corr[0,1]>-.5:
            raise ValueError('Implausible correlated height and absorption')
        pending=out.with_suffix('.pending.png')
        if not cv.imwrite(str(pending),field[:,:,::-1],[cv.IMWRITE_PNG_COMPRESSION,3]):
            raise IOError('Texture was not saved')
        if not np.array_equal(cv.imread(str(pending),-1)[:,:,::-1],field):
            raise ValueError('Changed channel or contrast')
        pending.replace(out)
        write(receipt,dict(recipe=plan,encoding=OPT['encoding'],asset=digest(out),samples=details,
            central=central.tolist(),limits=clip.tolist(),correlation=corr.tolist(),chart=digest(cache)))
    result=read(receipt)
    if (result['recipe']!=plan or digest(cache)!=result['chart'] or digest(out)!=result['asset']):
        raise ValueError('Pore map changed')
    write(PAGE/'map.json',dict(folder=root.relative_to(ROOT),receipt=digest(receipt),data=result))
    return root,result


def reference():
    root,record=bake()
    return dict(uv=(root/'stamps.npz').relative_to(ROOT).as_posix(),image=(root/'Furrows.png').relative_to(ROOT).as_posix(),
            geometry=record['chart'],pattern=record['asset'],primary=nose.a.OPT['title'],nose=nose.OPT['title'],
            weights=nose.OPT['weight'])


if __name__=='__main__':
    folder,data=bake()
    print('Synthetic surface',folder,data['samples'],flush=True)
