"""Recover a tangent field along 3D eyebrow fibres using measured local optical derivatives."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import facial_fibres as ff

OPT=read(ROOT/'configs/brow-vectors.json')


def estimate(response,diff,w,sigma,regularizer):
    """One local ridge regression per measured camera pixel. Coordinates are in probe units."""
    import cv2 as cv
    if (w.shape!=diff.shape or response.shape!=(*w.shape,4)
         or not np.isfinite(diff+w).all() or not np.isfinite(response).all()
         or np.min(w)<0. or regularizer<=0. or sigma<=0.):
        raise ValueError('Invalid optical derivatives')
    def filt(m):
        return cv.GaussianBlur(w*m,(0,0),sigma,borderType=cv.BORDER_CONSTANT)
    rows=np.zeros((*diff.shape,4,4))
    rhs=np.empty_like(rows[...,0])
    fields=np.moveaxis(response,-1,0)
    for j,channel in enumerate(fields):
        rhs[...,j]=filt(channel*diff)
        for i in range(j+1):
            rows[...,i,j]=rows[...,j,i]=filt(channel*fields[i])
    ridge=regularizer*np.maximum(1.e-6,np.trace(rows,axis1=2,axis2=3)/4.)+1.e-7
    rows+=ridge[...,None,None]*np.eye(4)
    solved=np.linalg.solve(rows,rhs[...,None])[...,0]
    trust=np.clip(filt(np.ones_like(w))/.38,0.,1.)
    return np.clip(solved,-1.,1.)*trust[...,None]


def pull(field,xy):
    import cv2 as cv
    return cv.remap(field,np.ascontiguousarray(xy,'f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)


def treat(ctx,settings,opt=OPT):
    """Slide guides along the measured surface and maintain their signed distance to the skin."""
    from .regions import smooth
    ids=ctx['ids']
    p,r,c=(ctx[k].copy() for k in ('p','r','c'))
    cam=ctx['cam']
    surf=ctx['surface']
    base=p[ids].astype('d')
    if (settings.shape!=(*base.shape[:2],4) or not np.isfinite(settings).all()
         or np.any(np.abs(settings)>np.asarray(opt['span'])*opt['max_step']+1.e-8)):
        raise ValueError('Brow response exceeds fitted range')
    # A follicle cannot translate. Ramp continuously from a fixed root to a flexible free end.
    t=np.linspace(0.,1.,base.shape[1])
    mobility=smooth(t/.61)
    offset=settings[:,:,:2]*mobility[None,:,None]*ctx['px']
    if np.any(offset):
        z=cam.depth(base)
        height,normal=surf.distance(base)
        v=cam.unproject(cam.project(base)+offset,z)-base
        ray=base-cam.origin
        dot=np.sum(normal*ray,-1)
        valid=np.abs(dot)>.32*np.linalg.norm(ray,axis=-1)
        shift=np.sum(normal*v,-1)/np.where(valid,dot,1.)
        dr=(v-ray*shift[...,None])*valid[...,None]
        dist=np.max(np.linalg.norm(dr,axis=-1),axis=1)
        dr*=np.minimum(1.,opt['maximum_displacement_mm']/np.maximum(1.e-7,dist))[:,None,None]
        q=base+dr
        for _ in range(2):
            gap,n=surf.distance(q)
            q+=n*(height-gap)[...,None]
        q[:,0]=base[:,0]
        p[ids]=q
    # Keep the original tapered radius profile. Pigmentation is a property of the entire shaft.
    influence=r[ids].astype('d')
    gain,tint=(np.sum(influence[:,:,None]*settings[:,:,2:],axis=1)/influence.sum(1)[:,None]).T
    amp=np.maximum(1.,opt['cap_radius_mm']/np.max(r[ids],axis=1))
    r[ids]*=np.minimum(1.+gain,amp)[:,None]
    c[ids]=np.clip(c[ids]+tint,0.,1.)
    return p,r,c


def store(ctx,lab,i,params,settings,run):
    p,r,t=treat(ctx,settings)
    if not run and not (lab/'guides'/f'{i:03d}.npz').exists():
        raise ValueError('Missing three-dimensional guide record')
    spec=ff.store(lab/'guides',i,'brows',p,r,t,ctx['roots'],dict(controls=params))
    return dict(params=params,groom=spec)


def trials(ctx,folder,run,opt=OPT):
    rows=[]
    span=opt['span']
    for i in [0,1,-1,2,-2,3,-3,4]:
        params=np.zeros(4,'d')
        if i:
            params[abs(i)-1]=np.sign(i)*span[abs(i)-1]
        rate=np.broadcast_to(params,(*ctx['xy'].shape[:2],4))
        rows.append(store(ctx,folder,len(rows),params.tolist(),rate,run))
    return rows


def capture(src,lab,ctx,rows,stage,run,opt=OPT,script='probe_brow_vectors'):
    from .runtime import blender
    from .pigment_delta import resized
    from .waterline import border
    from .production_batches import on
    from .optical_series import check
    cam=ctx['cam']
    base=[cam.w,cam.h]
    setting=opt[stage]
    edge=setting.get('edge',max(base))
    target=[round(n*edge/max(base)) for n in base]
    rect=ctx['rect']
    box=resized(rect,base,target)
    model=src/'portrait.blend'
    names=['probe_brow_vectors.py','probe_facial_fibres.py','probe_relay.py']
    if script!='probe_brow_vectors':
        names.extend([script+'.py','fibre_optics.py'])
    plan=dict(model=digest(model),method=[digest(ROOT/'scripts'/k) for k in names],
           trials=rows,rect=rect,original=base,resolution=target,box=box,border=border(box,target),
           samples=setting['samples'],seed=setting['seed'])
    folder=lab/stage
    doc=folder/'plan.json'
    if run and not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Moved light, frame or guide')
    if run and not (folder/'series.json').exists():
        with on('CPU'):
            blender(script+' '+stage,script,'study',folder,
                   file=model,log=folder/'cycles.log')
    actual=read(folder/'series.json')
    if not check(folder,actual):
        raise ValueError('Ambiguous processor for light series')
    for row,ent in zip(rows,actual,strict=True):
        info=ent['geometry']
        test=info['audit']
        if (info['settings']!=row['params'] or test['sha']!=row['groom']['sha']
             or test['key']!='brows' or test['root_error_mm']>.0002 or test['n']!=len(ctx['p'])):
            raise ValueError('Applied controls disagree with physical measurements')
    return folder


def calibrate(src,lab,view,run=True,opt=OPT):
    ctx=ff.geometry(src,view,'brows')
    probes=trials(ctx,lab/'basis',run,opt)
    path=capture(src,lab,ctx,probes,'probe',run,opt)
    return ctx,path


def images(ctx,folder):
    from .feedback import load_rgb
    from .transport import LUMA
    plan=read(folder/'plan.json')
    return np.stack([load_rgb(folder/f'{i:03d}.png',plan['original'])[ctx['crop']].astype('d')@LUMA
                     for i in range(len(plan['trials']))])


def fields(ctx,frames,opt=OPT):
    from .goatee import lowpass
    if frames.shape!=(8,*ctx['held'].shape) or not np.isfinite(frames).all():
        raise ValueError('Bad set of differential eyebrow exposures')
    w=ctx['primary']*(~ctx['held'])
    ref=ctx['photo']
    px=ctx['px']
    raw=ref-frames[0]
    def detail(x):
        return x-lowpass(x,w,2.15*px)
    # Two-sided tangent and calibre probes. Only increasing tint is physically feasible at 0.
    changes=[(frames[i]-frames[i+1])*.5 for i in (1,3,5)]+[frames[7]-frames[0]]
    stack=np.stack(changes,axis=-1)
    high=np.stack(list(map(detail,changes)),axis=-1)
    target=detail(raw)
    rows=[]
    for sigma,regularizer,boost in opt['fits']:
        flow=estimate(stack+boost*high,raw+boost*target,w,px*sigma,regularizer)
        constrained=pull(flow,ctx['xy'])*np.asarray(opt['span'])
        constrained[:,:,3]=np.maximum(constrained[:,:,3],0.)
        # A control point represents a short arc, not a single camera sample.
        pad=np.pad(constrained,((0,0),(1,1),(0,0)),mode='edge')
        rows.append(.25*pad[:,:-2]+.5*pad[:,1:-1]+.25*pad[:,2:])
    return np.stack(rows)


def recipes(ctx,lab,probe,run,opt=OPT):
    solved=fields(ctx,images(ctx,probe),opt)
    rows=[]
    for i,params in enumerate(opt['choices']):
        model,xy,scale,pigment=params
        settings=solved[model-1]*np.array([xy,xy,scale,pigment])
        rows.append(store(ctx,lab/'fit',i,params,settings,run))
    return rows


def tensor(img,w,px):
    """Double angle representation for undirected lines, using normalized masked blur."""
    from .goatee import lowpass
    g=lowpass(img,w,.76*px)
    gy,gx=np.gradient(g)
    # Differentiate only where a measured neighbourhood remains.
    def filt(z):
        return lowpass(z,w,2.25*px)
    x=filt(gx**2-gy**2)
    y=filt(2*gx*gy)
    scale=filt(gx**2+gy**2)+(.018/px)**2
    return np.stack([x/scale,y/scale],axis=-1)


def scores(ctx,image):
    from .brow_albedo import measure
    px=ctx['px']
    ref=ctx['photo']
    entry={}
    for part,mask in [('fit',~ctx['held']),('held',ctx['held'])]:
        w=ctx['primary']*mask
        m=measure(ref,image,ctx['primary'],mask,px)
        delta=tensor(ref,w,px)-tensor(image,w,px)
        angular=float(np.average(np.linalg.norm(delta,axis=-1),weights=w))
        sides={k:measure(ref,image,weight,mask,px)['cost'] for k,weight in ctx['parts'].items()}
        entry[part]=dict(total=m['cost']+.13*angular,structure=angular,power=m['power'],
            sides=sides,tone=m['low'],detail=m['local'],raw=m['raw'],
            line=m['line'],bright=m['bright'])
    return entry


def sound(a,b,opt=OPT):
    protect=opt['protect']
    return bool(b['total']<a['total']*protect['total'] and all(
        b['sides'][k]<=v*protect['both']+1.e-9 for k,v in a['sides'].items()) and all(
        b[k]<=a[k]*protect[k]+1.e-9 for k in ('structure','power','tone','detail')))


def passes(a,b,opt=OPT):
    return all(sound(a[k],b[k],opt) for k in ('fit','held'))


def choose(rows):
    return min(range(len(rows)),key=lambda j:rows[j]['fit']['total'])


def study(src,lab,view,run=True,opt=OPT):
    ctx,probe=calibrate(src,lab,view,run,opt)
    trials=recipes(ctx,lab,probe,run,opt)
    def stamp(folder):
        return dict(plan=digest(folder/'plan.json'),series=digest(folder/'series.json'))
    proofs=dict(probe=stamp(probe))
    series={}
    def frame(stage,items):
        folder=capture(src,lab,ctx,items,stage,run,opt)
        proofs[stage]=stamp(folder)
        series[stage]=[scores(ctx,x) for x in images(ctx,folder)]
        if run:
            print(stage,[[round(q[k]['total'],6) for k in ('fit','held')] for q in series[stage]],flush=True)
    frame('screen',trials)
    index=choose(series['screen'])
    ok=False
    if index:
        for stage in ('verification','large'):
            frame(stage,[trials[0],trials[index]])
        ok=bool(passes(series['screen'][0],series['screen'][index],opt)
             and passes(*series['verification'],opt) and passes(*series['large'],opt))
    result=dict(source=digest(src/'portrait.blend'),choice=index,control=trials[index],
             scores=series,proofs=proofs,qualified=ok)
    doc=lab/'decision.json'
    if run and not doc.exists():
        write(doc,result)
    if read(doc)!=result:
        raise ValueError('Inconsistent brow shaft measurement')
    return result


def physics(ctx,p,r,c,opt=OPT):
    base=ctx['p']
    att=ctx['surface']
    gap0,_=att.distance(base)
    gap1,_=att.distance(p)
    motion=np.linalg.norm(base-p,axis=-1)
    def length(x):
        return np.linalg.norm(np.diff(x,axis=1),axis=-1).sum(1)
    ratio=length(p)/length(base)
    outside=np.ones(len(base),bool)
    outside[ctx['ids']]=False
    if (not np.array_equal(base[:,0],p[:,0]) or not np.isfinite(ratio).all()
         or np.max(motion)>opt['maximum_displacement_mm']+.005 or np.max(abs(gap0-gap1))>.01
         or ratio.min()<.86 or ratio.max()>1.14 or np.min(r)<=0. or r.max()>opt['cap_radius_mm']+1.e-6
         or np.min(c)<0. or np.max(c)>1. or not np.isfinite(c).all()
         or not all(np.array_equal(before[outside],after[outside])
             for before,after in zip((base,ctx['r'],ctx['c']),(p,r,c),strict=True))):
        raise ValueError('Brow roots, clearance, topology or bend exceeded anatomical limits')
    return dict(roots=len(base),moved=int((motion.max(1)>1.e-6).sum()),
         peak_mm=float(np.max(motion)),clearance_error_mm=float(np.max(abs(gap1-gap0))),
         min_length_ratio=float(ratio.min()),max_length_ratio=float(ratio.max()),
         width_edits=int((np.max(abs(r-ctx['r']),axis=1)>1.e-6).sum()),
         color_edits=int((abs(c-ctx['c'])>1.e-6).sum()))


def recipe(lab,info):
    return dict(control=info['control'],decision=digest(lab/'decision.json'))


def unpack(info):
    ref=info['control']['groom']
    path=CP/ref['file']
    if digest(path)!=ref['sha']:
        raise ValueError('Changed physical eyebrow guides')
    with np.load(path) as record:
        return record['p'],record['r'],record['c']


def proposal(parent,folder,cfg,view):
    """Use actual two-sided light transport differences to fit small tangent bends, shaft calibre and pigmentation. Keep rooted positions fixed and preserve measured clearance along every point."""
    from .brow_scatter import persist,finish
    lab=folder/'bench'
    info=study(parent,lab,view,run=not (lab/'decision.json').exists())
    if not info['choice']:
        raise ff.Weak('No improvement in the brow line response')
    ctx=ff.geometry(parent,view,'brows')
    values=unpack(info)
    changes=physics(ctx,*values)
    persist(folder,cfg,*values,finish(cfg,0.))
    edit=recipe(lab,info)
    cfg['native']=dict(brow_vectors=edit)
    return dict(edit=edit,geometry=changes,screened=info['qualified'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .transport import LUMA
    from .root_pigment import global_guard
    ctx=ff.region(selected()[0],'brows')
    shots=[scores(ctx,load_rgb(src/'matched.png')[ctx['crop']].astype('d')@LUMA)
           for src in (parent,folder)]
    info=read(folder/'bench/decision.json')
    gate=OPT['protect']
    safe=bool(global_guard(before,after) and all(
        after['regions'][k]['delta_e76']<before['regions'][k]['delta_e76']+gate[k]
        for k in ('brows','skin')) and after['identity_cosine']>=before['identity_cosine']-gate['identity']
        and after['render_landmarks']['mean_px']<=before['render_landmarks']['mean_px']+gate['landmark'])
    local=passes(*shots)
    return bool(safe and local and info['qualified']),dict(frames=shots,qualified=info['qualified'],
         local=local,face=safe)


def audit(parent,folder):
    from .analyze_photos import selected
    from .coverage import read_hair
    view=selected()[0]
    lab=folder/'bench'
    info=study(parent,lab,view,run=False)
    ctx=ff.geometry(parent,view,'brows')
    values=unpack(info)
    expected=physics(ctx,*values)
    cfg=read(folder/'params.json')
    state=cfg['optical_scene']['filament']['brows']
    actual=(*read_hair(folder,'brows'),np.load(CP/state['file']))
    proof=read(folder/'prepared.json')['statistics']
    entry=read(folder/'changes.json')['updates']
    edit=recipe(lab,info)
    if (cfg['native']['brow_vectors']!=edit or entry!=dict(edit=edit,geometry=expected,screened=info['qualified'])
         or not all(np.array_equal(a,b) for a,b in zip(values,actual,strict=True))
         or state['sha']!=digest(CP/state['file']) or proof['settings']!=info['control']['params']
         or proof['audit']['sha']!=info['control']['groom']['sha']
         or proof['audit']['n']!=expected['roots'] or proof['audit']['root_error_mm']>.0002):
        raise ValueError('Published groom and measured brow movement differ')
    return dict(choice=info['choice'],geometry=expected,qualified=info['qualified'],
        held=[r['held']['total'] for r in info['scores']['large']])


def stage():
    from .native_selection import build
    return build('chin_bands','brow_vectors',229,'vectors',
           'brow_scatter brow_albedo probe_relay optical_series root_pigment facial_fibres '
           'probe_facial_fibres strand_balance coded_fibres goatee coverage raster anchor camera pigment_delta',
           ['brow-vectors','brow-scatter','brow-albedo','root-pigment','goatee','strand-balance',
            'strand-codes','anchor'],criterion,audit)


def main():
    from .native_pass import perform
    return perform('chin_bands','brow_vectors','p229_vectors',proposal,criterion,
                   'front face left45 right45 left90 right90 eye',ff.Weak)


if __name__=='__main__':
    main()
