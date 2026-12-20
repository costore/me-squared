"""Re-seat short temporal hair using side-specific density profiles and visible light transmission."""
import numpy as np
from .common import CP,ROOT,digest,read,write

WORK=CP/'feedback'
OPT=read(ROOT/'configs/temporal-crop.json')


class Weak(ValueError):
    pass


def regularize(y,z,width):
    """Local regression in physical space, including slope at either end."""
    if width<=0 or len(y)<4 or len(y)!=len(z) or np.any(np.diff(y)<=0):
        raise ValueError('Insufficient ascending support for a temporal profile')
    d=y[None,:]-y[:,None]
    w=np.exp(-.5*(d/width)**2)
    w/=w.sum(1)[:,None]
    mean=(w*d).sum(1)
    residual=d-mean[:,None]
    slope=(w*residual*z[None,:]).sum(1)/np.maximum(1.e-6,(w*residual**2).sum(1))
    return w@z-slope*mean


def edge_x(trace,y,sign):
    mid=.5*(trace[0,0]+trace[-1,0])
    branch=trace[sign*(trace[:,0]-mid)>0]
    if len(branch)<3:
        raise Weak('No lateral guide for this side of the head')
    x,h=branch[np.argsort(branch[:,1])].T
    return np.interp(y,h,x)


def support(xyz,offset):
    from .regions import smooth
    x,y,z=xyz.T
    return smooth((y-33.)/15.)*smooth((103.-y)/11.)*smooth((abs(x)-40.)/15.)*smooth((offset+38.)/14.)


def response(photo,image,w,px,opt=OPT):
    """A positive response asks for more visible hair. Withheld blocks never guide fibres."""
    from .gloss import mean
    a=mean(image-photo,w,opt['smooth_px']*px)
    return np.tanh(a/.077)


def shift(offset,prior,deviation,noise,mode,opt=OPT):
    from .regions import smooth
    if len(mode)!=4 or not np.isfinite(mode).all() or np.any((np.asarray(mode)<0)|(np.asarray(mode)>1.)):
        raise ValueError('Unsafe temporal motion')
    shape,scatter,transport,power=mode
    extent=smooth((offset+22.)/18.)
    tail=np.maximum(offset-3.,0.)
    taper=tail-2.6*np.tanh(tail/2.6)
    depth=shape*(prior-taper)+scatter*opt['scatter_mm']*np.clip(noise,-2.3,2.3)
    depth+=transport*opt['push_mm']*np.clip(deviation,-1.,1.)
    return np.clip(extent*depth,-opt['maximum_mm'],opt['maximum_mm'])


def safe(a,b,opt=OPT):
    return all(b[k]<a[k]*opt['guard'][k] for k in ('fit','held','coverage','texture','orientation','left','right'))


def targets(view,opt=OPT):
    from .regions import smooth
    from .transport import LUMA
    raw=view['rgb']
    h,w=raw.shape[:2]
    trace=np.asarray(view['ann']['hairline'])
    px=view['row']['face_width_px']/710.
    output=[]
    for sign,endpoint in [(-1,trace[0]),(1,trace[-1])]:
        a=max(0,int(trace[:,1].min()+opt['top_px']*px))
        b=min(h,int(endpoint[1]-opt['cut_px']*px))
        edges=edge_x(trace,np.arange(a,b),sign)
        if len(edges)<opt['min_rows']:
            raise Weak('The two temporal profiles are too short')
        inner,outer=px*np.float32(opt['margin_px'])
        l=max(0,int(np.floor(edges.min()-max(inner,outer)-1)))
        r=min(w,int(np.ceil(edges.max()+max(inner,outer)+1)))
        y,x=np.mgrid[a:b,l:r]
        d=sign*(x-edges[:,None])
        weight=smooth((d+inner)/(18.*px))*smooth((outer-d)/(21.*px))
        weight*=smooth(np.minimum(y-a,b-1-y)/(19.*px))
        tile=max(4,round(opt['tile']*px))
        split=(x//tile+3*(y//tile))%5==2
        area=np.s_[a:b,l:r]
        output.append(dict(photo=raw[area].astype('f')@LUMA/255.,w=weight.astype('f'),test=split,
                           px=px,area=area,box=[l,a,r,b],sign=sign))
    return output


def measurement(frame,items):
    from .shaft_flow import score
    rows=[score(d['photo'],frame[d['area']],d['w'],d['test'],d['px']) for d in items]
    result={key:np.mean([q[key] for q in rows]) for key in rows[0]}
    for side,row in zip(('left','right'),rows,strict=True):
        result[side]=.67*row['fit']+.33*row['held']
    return result


def tail(delta,r,w):
    """Width weighted excess in front of the broad lateral margin, measured in mm²."""
    return np.sum(w*np.maximum(0.,delta-7.6)*r*2.)


def geometry(p,view,items,gray,opt=OPT):
    from .sideburn import hair_edge
    from .camera import Camera
    from .raster import sample
    root=p[:,0]
    x,y,z=root.T
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    emission=cam.project(p).mean(1)-.5
    source=np.zeros(len(root),'f')
    prior=np.zeros_like(source)
    haze=np.zeros_like(source)
    steps=np.arange(30.25,105.86,.28)
    for item in items:
        branch=item['sign']
        ids=np.flatnonzero(branch*x>0)
        measured=hair_edge(root,branch)
        cleaned=regularize(steps,measured(steps),opt['regular_mm'])
        source[ids]=measured(y[ids])
        prior[ids]=np.interp(y[ids],steps,cleaned)
        local=emission[ids]-np.asarray(item['box'][:2])
        edge=item['w']
        guide=response(item['photo'],gray[item['area']],edge*(~item['test']),item['px'],opt)
        visible=((local>.5)&(local<np.asarray(edge.shape[::-1])-1.5)).all(1)
        haze[ids[visible]]=sample(guide*edge,local[visible])
    # Only affect the temples. Shape constraints are fit independently on each side.
    depth=z-source
    weight=support(root,depth)
    ids=np.flatnonzero(weight>.0001)
    if len(ids)<opt['min_points']:
        raise Weak('No reliable distribution of lateral scalp roots')
    return dict(ids=ids,active=weight[ids],error=haze[ids],prior=prior[ids],depth=depth[ids],
                smooth=(prior-source)[ids],random=np.random.default_rng(opt['seed']).standard_normal(len(ids)))


def groom(p,r,d,shape,contact,mode,opt=OPT):
    from .regions import smooth
    from .anchor import seat,stats
    from .groom import unit
    root=p[:,0].copy()
    power=mode[-1]
    w=d['active']
    shift_mm=shift(d['depth'],d['smooth'],d['error'],d['random'],mode,opt)*w
    root[:,2]+=shift_mm
    # Keep root height fixed. Solve the intersection along the lateral axis.
    for _ in range(5):
        gap,n=contact.distance(root)
        step=-(gap+.049)/np.maximum(.54,np.abs(n[:,0]))
        root[:,0]+=np.sign(root[:,0])*np.clip(step,-4.,4.)
    gap,n=contact.distance(root)
    bad=(abs(gap)>.112)|(abs(n[:,0])<.54)
    root[bad]=p[bad,0]
    w=w*(~bad)
    contrast=w*d['error']*power
    delta=p-p[:,0:1]
    change=np.maximum(0.,-contrast)*opt['trim']
    extra=np.maximum(0.,contrast)
    # A flat edge is more apparent in profile when every hair has exactly the same tilt.
    u=np.linspace(0.,1.,p.shape[1],dtype='f')[None,:,None]
    swing=opt['tilt']*mode[1]*np.tanh(d['random'])*w
    side=unit(np.cross(delta[:,-1],n))
    extended=delta*(1.-change+extra*.14)[:,None,None]+(side*swing[:,None])[:,None,:]*u**1.36
    moved=root[:,None,:]+extended
    diff=np.clip(w*mode[0]*smooth((d['depth']-4.)/7.),0.,1.)
    extra_fill=contrast*opt['fill']-.21*diff
    gauge=np.clip(r*(1.+extra_fill[:,None]*(1.-.11*u[0,:,0])),
                  np.minimum(r,opt['bounds_radius_mm'][0]),np.maximum(r,opt['bounds_radius_mm'][1]))
    trial,proof=seat(moved.astype('f'),contact,*shape['scalp'],shape['repeat']+5)
    trial[bad]=p[bad]
    gauge[bad]=r[bad]
    after=stats(contact.distance(trial[:,[0,-1]])[0])
    change=np.linalg.norm(trial[:,0]-p[:,0],axis=1)
    if after['unattached'] or after['submerged_tips'] or change.max()>opt['maximum_mm']*1.74:
        raise Weak('Cannot maintain safe temporal root contact')
    proof.update(after=after,protected=bad.sum(),moved=(change>.021).sum(),
          distribution_mm=np.percentile(change,[10,50,90,99,100]),
          ahead_mm2=tail(trial[:,0,2]-d['prior'],gauge[:,0],d['active']))
    return trial,gauge.astype('f'),proof


def create(src,lab,view,opt=OPT):
    from .anchor import Contact,stats
    from .coverage import read_hair
    from .feedback import load_rgb
    from .transport import LUMA
    from .generate_textures import png
    items=targets(view,opt)
    base=load_rgb(src/'matched.png',view['rgb'].shape[1::-1])@LUMA
    cfg=read(src/'params.json')
    p,r=read_hair(src,'scalp')
    body=Contact.surface(CP/cfg['material']['bake_dir'])
    d=geometry(p,view,items,base,opt)
    ids=d['ids']
    shape=read(ROOT/'configs/anchor.json')
    orig=p[ids]
    status=stats(body.distance(orig[:,[0,-1]])[0])
    record=dict(after=status,ahead_mm2=tail(orig[:,0,2]-d['prior'],r[ids,0],d['active']))
    points=[orig]
    gauges=[r[ids]]
    stats_table=[record]
    for k,mode in enumerate(opt['options'][1:],1):
        a,b,c=groom(orig,r[ids],d,shape,body,mode,opt)
        print('Temple proposal',k,c['moved'],c['distribution_mm'].round(3),float(c['ahead_mm2']),flush=True)
        points.append(a)
        gauges.append(b)
        stats_table.append(c)
    lab.mkdir(parents=True,exist_ok=True)
    for item in items:
        area=item['area']
        field=response(item['photo'],base[area],item['w']*(~item['test']),item['px'],opt)
        png(lab/('light_%s.png'%item['sign']),np.hstack([item['photo'],base[area],.5+.5*field*item['w']]))
    path=lab/'motion.npz'
    np.savez_compressed(path,ids=ids,points=np.stack(points),radii=np.stack(gauges))
    doc=dict(file=path.relative_to(CP).as_posix(),digest=digest(path),initial=len(p),active=len(ids),
             options=opt,contact=stats_table,scene=digest(src/'portrait.blend'),source=src.name,
             guide=measurement(base,items))
    write(lab/'motion.json',doc)
    return doc


def expose(src,lab,view,doc,modes,seed,samples,opt=OPT):
    from .optical_series import series
    from .transport import LUMA
    from .feedback import load_rgb
    images=[]
    for side,d in enumerate(targets(view,opt)):
        proof=series(src,lab/f'side_{side}',view,'shaft_flow',doc,modes,d['box'],seed,samples)
        images.append(proof)
    rows=[]
    for k,mode in enumerate(modes):
        frame=np.zeros(view['rgb'].shape[:2],'f')
        items=targets(view,opt)
        for item,path in zip(items,images,strict=True):
            area=item['area']
            frame[area]=load_rgb(path/f'{k:03d}.png')[area]@LUMA
        rows.append(dict(index=mode,**measurement(frame,items)))
    write(lab/'measures.json',rows)
    return rows


def capture(src,lab,view,opt=OPT):
    meta=lab/'motion.json'
    if not meta.is_file():
        create(src,lab,view,opt)
    doc=read(meta)
    if doc['options']!=opt or doc['scene']!=digest(src/'portrait.blend') or doc['digest']!=digest(CP/doc['file']):
        raise ValueError('Changed scalp study source')
    return expose(src,lab/'train',view,doc,list(range(len(opt['options']))),opt['seed'],opt['samples'],opt)


def select(rows,doc,opt=OPT):
    tail=[r['ahead_mm2'] for r in doc['contact']]
    eligible=[row for row in rows if row['index']>0 and tail[row['index']]<opt['guard']['tail']*tail[0]]
    if not eligible:
        raise Weak('No profile reduced protrusions with the same scalp coverage')
    return min(eligible,key=lambda row:row['fit'])['index']


def proposal(parent,folder,cfg,view):
    """Regularize only the two lateral scalp edges independently. Transport excess roots along the surface and adjust exposed length and diameter with local light transmission. Recheck both side crops against withheld pixels."""
    from .shaft_flow import variant
    from .lash_fit import revise
    source=WORK/read(WORK/'soft_skin.json')['best']
    for key in ('delta.npy','bindings.npz'):
        if digest(source/key)!=digest(parent/key):
            raise ValueError('Head changed after temporal calibration')
    if read(source/'params.json')['hair_variant']!=cfg['hair_variant']:
        raise ValueError('Different scalp after measurement')
    lab=folder/'study'
    rows=capture(source,lab,view)
    doc=read(lab/'motion.json')
    mode=select(rows,doc)
    confirm=expose(parent,lab/'confirm',view,doc,[0,mode],OPT['seed']+7919,OPT['confirm_samples'])
    write(lab/'selection.json',dict(selected=mode,source=source.name,check=parent.name,fit=rows,independent=confirm))
    if not safe(*confirm):
        raise Weak('Paired temple exposures showed no reproducible improvement')
    def move(key,p,r):
        if key!='scalp':
            return p,r,None
        with np.load(CP/doc['file']) as data:
            q,t=variant(p,r,data,mode)
        return q,t,doc['contact'][mode]
    result=revise(parent,folder,cfg,move)
    cfg['native']=dict(shaft_flow=dict(source=doc,mode=mode,expected=cfg['hair_variant']))
    return dict(sweep=rows,proof=confirm,mode=mode,active=doc['active'],contact=result['diagnostics'],
         ahead_mm2=[doc['contact'][i]['ahead_mm2'] for i in (0,mode)],settings=OPT,
         limitations='Only the frontal hair boundary has a reference. Side density and tilt are inferred.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .transport import LUMA
    from .complexion import consistency
    view=selected()[0]
    crops=targets(view)
    a,b=[measurement(load_rgb(src/'matched.png',view['rgb'].shape[1::-1])@LUMA,crops) for src in (parent,folder)]
    details=consistency(parent,folder,before,after,['hair','forehead','head'])
    g=OPT['guard']
    ok=(safe(a,b) and details['dino'][1]<details['dino'][0]*g['dino']
        and details['regional'][1,0]<details['regional'][0,0]*g['regional']
        and details['aligned'][1]>details['aligned'][0]-g['identity']
        and details['delta_e'][1,0]<details['delta_e'][0,0]+g['colour'])
    return bool(ok),dict(before=a,after=b,installed=read(folder/'hairstyle.json'),**details)


def main():
    from .revision import search
    from .analyze_photos import selected
    seen='hairline' in selected()[0]['ann']
    search('uncovered','temporal_crop','p171_feather',proposal,criterion,
           'front face left45 right45 left90 right90','' if seen else 'No measured scalp line',errors=(Weak,))


if __name__=='__main__':
    main()
