"""Audit the perceived lower-lid transition on actual displaced lens paths."""
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/palpebral.json')
WORK=CP/'feedback'


def support(clear,mask):
    from .regions import smooth
    if clear.shape!=mask.shape or clear.ndim!=3 or clear.shape[-1]!=3:
        raise ValueError('Incompatible lid masks')
    head,eye,film=clear.transpose(2,0,1)
    lash=smooth((np.sum(clear-mask,axis=2)-.16)/.49)
    return dict(skin=head,globe=eye,film=film,lash=lash)


def improves(a,b,opt=OPT):
    return all(b[k]<a[k]*opt['guard'][k] for k in ('fit','held','excess','inner','edge','L','R'))


def probe(src,lab,view,key,control):
    from .runtime import blender
    from .waterline import border,window
    size=list(view['rgb'].shape[1::-1])
    rect=window(view['ann']['eyelids'],view['row']['face_width_px']/710.,size,OPT['probe'])
    req=dict(sha=digest(src/'portrait.blend'),version=src.name,options=control,
             size=size,box=rect,limits=border(rect,size),study=key)
    path=lab/'plan.json'
    results=lab/'results.json'
    if path.exists() and read(path)!=req:
        raise ValueError('Changed lid source')
    write(path,req)
    if not results.is_file():
        blender('Lids '+key,'probe_palpebral',lab,file=src/'portrait.blend',log=lab/'cycles.log')
    log=read(results)
    if (len(log)!=len(control.get('steps',[0,1])) or any(
        row['source']!=digest(path) or row['sha']!=digest(lab/f'{i:02d}.png') or row['index']!=i
            for i,row in enumerate(log))):
        raise ValueError('Missing or stale lid proof')
    return log


def capture(src,lab,view,opt=OPT):
    from .waterline import lines,LUMA,load_rgb,sample
    clear=probe(src,lab/'masks',view,'masks',opt['probe'])
    other=probe(src,lab/'illumination',view,'light',opt['light'])
    rgb=view['rgb']
    coords=[lines(v,view['row']['face_width_px']/710.) for v in view['ann']['eyelids']]
    by_side={}
    for side,band in zip('RL',coords,strict=True):
        def fetch(path):
            return sample(load_rgb(path),band['coords'])
        bits=support(*[fetch(lab/f'masks/{i:02d}.png') for i in range(2)])
        frames=np.stack([fetch(lab/f'illumination/{i:02d}.png')@LUMA for i in range(len(other))])
        y=sample(rgb.astype('f')/255.,band['coords'])@LUMA
        w=band['w']*(~band['held'][:,None])*(band['d']>0.)*(band['d']<5.)
        def calc(img):
            return np.average(img,weights=w)
        by_side[side]=dict(support={k:calc(a) for k,a in bits.items()},reference=calc(y),
            study=[dict(gray=calc(a),mae=calc(abs(a-y)),step=c) for c,a in zip(opt['light']['steps'],frames,strict=True)])
    write(lab/'light.json',by_side)
    return by_side


KEYS=('albedo','subsurface','specular','roughness')


def ridge(t,d,side,opt=OPT['curve']):
    from .regions import smooth
    width=np.asarray(opt['spread_mm'])[side]
    peak=np.asarray(opt['peak_mm'])[side]
    taper=smooth(np.minimum(t,1.-t)/opt['fade'])
    return np.exp(-((d-peak)/width)**2)*taper


def basis(t,side,opt=OPT['curve']):
    if not np.isin(side,[0,1]).all() or not np.isfinite(t).all():
        raise ValueError('Unrecognized side or lid abscissa')
    x=np.linspace(0.,1.,opt['knots'])
    q=np.exp(-.5*((t[:,None]-x[None,:])/opt['sigma'])**2)
    q/=q.sum(1,keepdims=True)
    return np.hstack([q*(side==s)[:,None] for s in range(2)])


def solve(J,W,y,w,opt=OPT['curve']):
    """Estimate independent anatomical controls on two continuous arcs under a spacing and energy prior."""
    from scipy.optimize import lsq_linear
    from .lid_margin import design
    A=design(J,W).astype(float)
    goal=y.ravel()
    n=A.shape[1]
    scale=max(1.,w.sum()/(2.*opt['knots']))
    damp=scale*np.asarray(opt['penalty'])
    D=np.diff(np.eye(n).reshape(2,opt['knots'],len(KEYS),n),axis=1).reshape(-1,n)
    P=np.diag(np.tile(damp,len(W.T)))+opt['smooth']*(D.T@(D*np.tile(damp,len(W.T)-2)[:,None]))
    low=np.tile(opt['low'],len(W.T))
    x=np.zeros(n)
    for _ in range(opt['steps']):
        err=(A@x-goal).reshape(len(w),-1)
        weight=w/np.sqrt(1.+(err**2).mean(1)/opt['scale']**2)
        l=A.T*np.repeat(weight,3)
        R=np.linalg.cholesky(l@A+P)
        b=np.linalg.solve(R,l@goal)
        x=lsq_linear(R.T,b,bounds=(low,np.ones_like(low)),method='bvls',tol=1.e-10).x
    return x.reshape(-1,len(KEYS))


def apply(key,values,w,coeff,opt=OPT['curve']):
    from .regions import linear,srgb
    k=KEYS.index(key)
    step=w*coeff[:,k]*opt['units'][k]
    out=values.copy()
    active=abs(step)>.00001
    z=values[active]
    if key=='albedo':
        out[active]=srgb(np.clip(linear(z)*(1.+step[active,None]),0.,1.))
    else:
        out[active]=np.clip(z*(1.+step[active]),np.minimum(z,.052),np.maximum(z,.82))
    return out


def pick(rows):
    if len(rows)<2:
        raise ValueError('Missing lid material proof')
    return int(np.argmin([r['fit'] for r in rows[1:]]))+1


def coordinates(xyz,arcs):
    from scipy.spatial import cKDTree
    dist=np.zeros(len(xyz))
    local=np.zeros_like(dist)
    side=(xyz[:,0]>=0.).astype('i')
    for s,line in enumerate(arcs):
        arc=np.r_[.0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        sel=side==s
        d,j=cKDTree(line).query(xyz[sel])
        dist[sel]=d
        local[sel]=arc[j]/arc[-1]
    return local,dist,side


def anatomical(src):
    from .generate_textures import load_level
    from .regions import curve
    v=load_level(0,1)[0]+np.load(src/'delta.npy')
    return [curve(v[k:k+21],2048,False) for k in (1507,3721)]


def skin(src,lab,view):
    from .surface_atlas import chart,spread
    from .lid_margin import locality
    from .waterline import footprint
    from .ray_map import recover,exposure
    from .raster import sample
    from .generate_textures import png
    marker=lab/'anatomy.json'
    path=lab/'anatomy.npz'
    high=CP/read(src/'params.json')['material']['bake_dir']
    req=dict(geom=digest(high/'topology.json'),source=digest(src/'delta.npy'),curve=OPT['curve'])
    if marker.exists():
        if read(marker)['input']!=req or read(marker)['sha']!=digest(path):
            raise ValueError('Different lower eyelids')
        return dict(np.load(path))
    mapper=footprint(src,lab,view)
    valid=np.load(CP/'05_skin/valid.npy')
    size=len(valid)
    a=anatomical(src)
    with np.load(high/'registered.npz') as m:
        v=np.load(high/'portrait_sculpt.npy')
        y,x,xyz=chart(v,m['q'],m['uv'],locality(v),size)
    t,d,side=coordinates(xyz,a)
    w=ridge(t,d,side)*locality(xyz)
    keep=w>.001
    if keep.sum()<=OPT['curve']['pixels']:
        raise ValueError('No skin at margin')
    ids=y[keep]*size+x[keep]
    table=np.flatnonzero(keep)
    painted=np.zeros(size*size,dtype='i')
    painted[ids]=1+table
    mask=painted.reshape(size,size)>0
    dst,orig=spread(valid|mask,mask,19)
    painted[dst]=painted[orig]
    all_ids=np.flatnonzero(painted)
    j=painted[all_ids]-1
    if not np.array_equal(painted[ids],1+table):
        raise ValueError('Attempt to overwrite a different chart')
    uv,trust=recover(exposure(mapper,'bare'),(size,size))
    r,c=np.where(trust>.38)
    q=uv[r,c]
    # Reproject the actual arc coordinates through the fitted spectacle surfaces.
    buf=np.zeros((size,size),'f')
    total=[]
    for field in [w,w*t,w*side]:
        buf.flat[all_ids]=field[j]
        total.append(sample(buf,q))
    alpha,u,l=total
    good=alpha>.107
    area=np.c_[c[good],r[good]]
    xy=(area+.5)*np.asarray(view['rgb'].shape[1::-1])/np.asarray(uv.shape[1::-1])-.5
    visible=exposure(mapper,'visible')[r[good],c[good],2]
    out=dict(ids=all_ids,t=t[j],s=side[j],w=w[j],xy=xy,
             axis=u[good]/alpha[good],side=(l[good]>.5*alpha[good]).astype('i'),
             trust=trust[r[good],c[good]]*(.29+.71*visible)*alpha[good])
    np.savez_compressed(path,**out)
    buf.flat[all_ids]=w[j]
    png(lab/'tarsus.png',buf,16)
    write(marker,dict(input=req,source=src.name,sha=digest(path),mapping=digest(mapper/'valid.json'),
                      active=len(table),padding=len(dst),hits=len(xy)))
    return out


def export(src,lab,table,coeff):
    import cv2 as cv
    mapping=lab/'shader.json'
    request=dict(source=digest(src/'portrait.blend'),controls=np.asarray(coeff).tolist(),curve=OPT['curve'])
    if mapping.exists():
        doc=read(mapping)
        if doc['request']!=request or any(digest(lab/(k+'.png'))!=r['sha'] for k,r in doc['channels'].items()):
            raise ValueError('Material changed between proof runs')
        return doc
    lab.mkdir(parents=True,exist_ok=True)
    change=basis(table['t'],table['s'])@coeff
    report={}
    for key in KEYS:
        p=src/(key+'.png')
        values=cv.imread(str(p),cv.IMREAD_UNCHANGED)
        if values.dtype!=np.uint16:
            raise ValueError('Expected full-precision skin texture '+key)
        a=values.reshape(-1,*values.shape[2:])
        ids=table['ids']
        original=a[ids].astype('f')/65535.
        revised=apply(key,original,table['w'],change)
        a[ids]=np.rint(65535.*revised).astype('u2')
        file=lab/(key+'.png')
        if not cv.imwrite(str(file),values,[cv.IMWRITE_PNG_COMPRESSION,2]):
            raise IOError('Cannot save '+key)
        report[key]=dict(sha=digest(file),source=digest(p),rms=np.sqrt(np.mean((revised-original)**2)))
    write(mapping,dict(request=request,channels=report))
    return read(mapping)


def trial_matrices(opt=OPT):
    n=opt['curve']['knots']*2
    return [np.zeros((n,4))]+[np.tile(e,(n,1)) for e in np.eye(4)]


def prepare(src,lab,view,matrices,seed,samples,chart):
    maps=[{}]
    for i,m in enumerate(matrices[1:],1):
        doc=export(src,lab/f'shader_{i:02d}',chart,m)
        maps.append(dict(channels=doc['channels']))
        print('Lid material prepared',i,{k:round(v['rms'],5) for k,v in doc['channels'].items()},flush=True)
    return dict(steps=maps,seed=seed,samples=samples)


def exposure(src,lab,view,matrices,seed,samples,chart):
    from .production_batches import on
    spec=prepare(src,lab,view,matrices,seed,samples,chart)
    folder=lab
    records=probe(src,lab,view,'registered',spec)
    if len({r['device'] for r in records})>1:
        from shutil import copytree
        folder=lab/'cpu'
        for group in lab.glob('shader_*'):
            copytree(group,folder/group.name,dirs_exist_ok=True)
        with on('CPU'):
            records=probe(src,folder,view,'registered',spec)
        if any(r['device']!='CPU' for r in records):
            raise ValueError('No paired lid exposure on a common backend')
    return folder


def responses(src,lab,view,opt=OPT):
    from .raster import sample
    from .feedback import load_rgb
    from .waterline import lines,weights
    from scipy.spatial import cKDTree
    optx=opt['exposures']
    chart=skin(src,lab,view)
    path=exposure(src,lab/'impulse',view,trial_matrices(opt),optx['seed'],optx['samples'],chart)
    xy=chart['xy']
    px=view['row']['face_width_px']/710.
    arcs=[lines(v,px) for v in view['ann']['eyelids']]
    pts=np.vstack([a['coords'][:,30] for a in arcs])
    delta,nearest=cKDTree(pts).query(xy)
    d=delta*np.sign(xy[:,1]-pts[nearest,1])/px
    held=np.concatenate([a['held'] for a in arcs])[nearest]
    w=chart['trust']*weights(d)*np.exp(-(np.maximum(0.,-d)/opt['curve']['radius'])**2)
    if min(w[held].sum(),w[~held].sum())<opt['curve']['pixels']:
        raise ValueError('Not enough physical coverage at the lash margin')
    view_pixels=sample(view['rgb'].astype('f')/255.,xy)
    light=np.stack([sample(load_rgb(path/f'{k:02d}.png'),xy) for k in range(len(KEYS)+1)])
    design=basis(chart['axis'],chart['side'])
    derivative=(light[1:]-light[0]).transpose(1,2,0)
    theta=solve(derivative,design,view_pixels-light[0],w*(~held))
    difference=np.einsum('ijk,ik->ij',derivative,design@theta)
    def estimate(scale):
        dev=np.abs(light[0]+scale*difference-view_pixels).mean(1)
        return dict(fit=np.average(dev,weights=w*(~held)),held=np.average(dev,weights=w*held))
    result=dict(coefficients=theta,initial=estimate(0.),estimate=estimate(1.),responses=digest(path/'results.json'),
                support=[w[~held].sum(),w[held].sum()],inputs=read(lab/'anatomy.json'))
    write(lab/'estimate.json',result)
    print('Lid response',result['initial'],result['estimate'],flush=True)
    return result


def grade(path,view):
    from .waterline import read_lids
    result=read_lids(view)(path)
    values={k:result[k]['loss'] for k in ('fit','held','L','R')}
    values.update({k:result['held'][k] for k in ('excess','inner','edge')})
    return values


class Unconfirmed(ValueError):
    pass


def confirm(parent,lab,view,opt=OPT):
    source=WORK/read(WORK/'soft_skin.json')['best']
    if digest(parent/'delta.npy')!=digest(source/'delta.npy'):
        raise Unconfirmed('The eyelid positions have changed since mapping')
    measured=capture(source,lab,view,opt)
    result=responses(source,lab,view,opt)
    record=opt['exposures']
    chart=skin(source,lab,view)
    amounts=[0.,*record['weights']]
    matrices=[val*np.asarray(result['coefficients']) for val in amounts]
    proofs=exposure(parent,lab/'confirm',view,matrices,record['confirm_seed'],record['confirm_samples'],chart)
    trials=[grade(proofs/f'{i:02d}.png',view) for i in range(len(matrices))]
    selected=pick(trials)
    evidence=dict(initial=source.name,control=parent.name,differentials=measured,estimate=result,tests=trials,
                  selected=selected,coefficient=amounts[selected],proof=digest(proofs/'results.json'),
                  qualified=improves(trials[0],trials[selected]),device=read(proofs/'results.json')[0]['device'])
    write(lab/'choice.json',evidence)
    return evidence


def map_data(p):
    import cv2 as cv
    raw=cv.imread(str(p),cv.IMREAD_UNCHANGED)
    if raw is None or raw.dtype!=np.uint16 or raw.ndim not in (2,3):
        raise ValueError('Expected a 16-bit material channel')
    return (raw[:,:,::-1] if raw.ndim==3 else raw).astype('f')/65535.


def proposal(parent,folder,cfg,view):
    """Trace the lower eyelid through the lenses and isolate skin, meniscus and lash effects. Apply smooth independent tissue responses measured on the physical UV atlas. Check both eyes on a second exposure."""
    import shutil
    from .mesh_audit import seam_statistics
    from .generate_textures import load_level
    lab=folder/'arc'
    evidence=confirm(parent,lab,view)
    if not evidence['qualified']:
        raise Unconfirmed('The independent measured lid response did not transfer')
    path=lab/'confirm'/('shader_%02d'%evidence['selected'])
    channels=read(path/'shader.json')['channels']
    _,_,q,uv=load_level(0,1)
    for name,r in channels.items():
        p=path/(name+'.png')
        dest=folder/p.name
        if digest(p)!=r['sha'] or digest(parent/p.name)!=r['source']:
            raise ValueError('The source texture differs from the eye calibration')
        # A candidate can inherit links to maps from a previous version.
        tmp=dest.with_suffix('.partial.png')
        shutil.copy2(p,tmp)
        tmp.replace(dest)
        if digest(dest)!=r['sha']:
            raise ValueError('Changed chosen eyelid map')
        checks=[seam_statistics(q,uv,map_data(x/p.name)) for x in (parent,folder)]
        if checks[1]['mean_abs_rgb_255']>checks[0]['mean_abs_rgb_255']+.019:
            raise Unconfirmed('Excessive seam on '+name)
        r['seams']=checks
    spec=dict(channels=channels,active=evidence['estimate']['inputs']['active'])
    cfg['native']=dict(surface_response=spec)
    return dict(measured=evidence,revision=spec,settings=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    view=selected()[0]
    data=consistency(parent,folder,before,after,['eyes','periocular','skin','head'])
    a,b=[grade(loc/'matched.png',view) for loc in (parent,folder)]
    g=OPT['guard']
    ok=(improves(a,b) and data['dino'][1]<g['dino']*data['dino'][0]
        and np.all(data['regional'][1,:2]<g['regional']*data['regional'][0,:2])
        and data['aligned'][1]>data['aligned'][0]-g['identity']
        and np.all(data['delta_e'][1,:2]<data['delta_e'][0,:2]+g['colour']))
    return bool(ok),dict(**data,before=a,after=b)


def main():
    from .analyze_photos import selected
    from .revision import search
    available='eyelids' in selected()[0]['ann']
    search('temporal_crop','palpebral','p172_tarsus',proposal,criterion,'front eye face bare_face left45 right45',
          '' if available else 'Missing eyelid annotations',errors=(Unconfirmed,))


if __name__=='__main__':
    main()
