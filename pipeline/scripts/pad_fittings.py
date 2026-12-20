"""Use paired camera profiles to fit the visible fasteners of the articulated nose rests."""
import numpy as np
from .common import ROOT,CP,read,write,digest
WORK=CP/'feedback'
OPT=read(ROOT/'configs/pad-fittings.json')


class Unsupported(ValueError):
    pass


def smoothstep(t,a,b):
    x=np.clip((t-a)/(b-a),0.,1.)
    return x*x*(3.-2.*x)


def reshape(base,params,opt=OPT):
    p=np.asarray(params,'d')
    lo,hi=np.asarray(opt['bounds'])
    if p.shape!=lo.shape or not np.all((lo<=p)&(p<=hi)):
        raise ValueError('Outside the range of the nose-rest hardware')
    size,screw,rise,head,diameter,shoulder,_,_=p
    raw=base['Pad arm']
    if (raw.shape[0]<92*20 or raw.shape[0]%20 or
        base['Pad socket'].shape!=(392,3) or base['Pad screw'].shape!=(336,3)):
        raise ValueError('Unexpected nose-rest mesh')
    barrel=base['Pad socket'].reshape(7,56,3)
    pin=base['Pad screw'].reshape(6,56,3)
    wire=raw.reshape(-1,20,3)
    c=barrel.mean(1,keepdims=True)
    v=pin.mean(1,keepdims=True)
    w=wire.mean(1,keepdims=True)
    axis=c[-1]-c[0]
    norm=np.linalg.norm(axis)
    if norm<.31 or np.sum((v[-1]-v[0])*axis)<=0:
        raise ValueError('Invalid barrel orientation')
    axis=axis/norm
    # Preserve the first seating ring against the moulded pad.
    height=np.sum((c-c[0])*axis,axis=2,keepdims=True)/norm
    ramp=smoothstep(height,.0,.62)
    outer=c+axis*rise*height+(barrel-c)*(1.+(size-1.)*ramp)
    piston=v+rise*axis+(pin-v)*screw+(head-1.)*(v-v[0])
    t=np.linspace(0.,1.,len(wire))[:,None,None]
    weld=smoothstep(t,.125,.25)
    corner=1.-smoothstep(t,.43,.67)
    gauge=1.+weld*((diameter-1.)+(shoulder-diameter)*corner)
    shift=axis*rise*.75*smoothstep(t,.57,1.)
    return {'Pad socket':outer.reshape(-1,3),'Pad screw':piston.reshape(-1,3),
            'Pad arm':(w+shift+(wire-w)*gauge).reshape(-1,3)}


def physical(item):
    return (len(item['joins'])==4 and min(item['joins'])>0 and
          all(len(item[k])==n and all(x==0 for x in item[k]) for k,n in
             [('lens',3),('bevel',3),('rim',2)]))


def inspect(src,lab,view,opt=OPT):
    from .assembly import headless
    from .saddle import target
    if not target(view) or not (src/'optics.npz').is_file():
        raise Unsupported('No known nose-rest targets')
    doc=lab/'request.json'
    spec=dict(model=digest(src/'portrait.blend'),options=opt,code=digest(ROOT/'scripts/probe_pad_fittings.py'))
    if not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('A different frame owns this clearance check')
    info=lab/'contacts.json'
    if not info.exists():
        headless('Inspect barrel contacts',src/'portrait.blend',['scripts/probe_pad_fittings.py'],
                lab/'check.log',args=('verify',lab))
    data=read(info)
    if data['request']!=digest(doc) or [it['settings'] for it in data['rows']]!=opt['trials']:
        raise ValueError('Stale mechanical contacts')
    approved=[dict(index=i,params=row['settings'],sides=row['sides'])
         for i,row in enumerate(data['rows']) if row['valid']]
    if len(approved)<2 or approved[0]['index']!=0:
        raise Unsupported('An intact baseline and one safe fitting are required')
    print('Safe pad profiles',[t['index'] for t in approved],flush=True)
    return approved


def box(view,opt=OPT):
    from .saddle import target
    points=np.vstack([[k['screw_px'],*k['wire_px']] for k in target(view)])
    margin=opt['margin_px']*view['row']['face_width_px']/710.
    return np.clip(np.r_[np.floor(points.min(0)-margin),np.ceil(points.max(0)+margin)],
            0,list(view['rgb'].shape[1::-1])*2).astype(int).tolist()


def expose(src,lab,view,trials,samples,seed,opt=OPT,cpu=False):
    from .waterline import border
    from .production_batches import on
    from .runtime import blender
    from .optical_series import check
    from .exposure_cache import retain_cpu
    rect=box(view,opt)
    wh=list(view['rgb'].shape[1::-1])
    spec=dict(model=digest(src/'portrait.blend'),trials=trials,resolution=wh,samples=samples,
               seed=seed,box=rect,border=border(rect,wh))
    doc=lab/'plan.json'
    if not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Unregistered fastener trial')
    report=lab/'series.json'
    if not report.is_file():
        blender('Pad fastener controls','probe_pad_fittings','study',lab,file=src/'portrait.blend',
                   log=lab/'cycles.log')
    rows=read(report)
    if check(lab,rows):
        if any(not item['geometry']['valid'] or item['geometry']['sides']!=trial['sides'] for item,trial in
                 zip(rows,trials,strict=True)):
            raise ValueError('Different contacts in the Cycles exposure')
        return lab
    if cpu:
        raise ValueError('Unpaired pad fastener images')
    retain_cpu(lab)
    with on('CPU'):
        return expose(src,lab/'cpu',view,trials,samples,seed,opt,True)


def shoot(src,lab,view,opt=OPT):
    return expose(src,lab/'search',view,inspect(src,lab,view,opt),opt['samples'],opt['seed'],opt)


def context(view,opt=OPT):
    from .saddle import target
    from .transport import LUMA
    import cv2 as cv
    rect=box(view,opt)
    x,y,r,t=rect
    ref=view['rgb'][y:t,x:r].astype('f')/255.
    yy,xx=np.mgrid[y:t,x:r]
    unit=view['row']['face_width_px']/710.
    sides=[]
    for obs in target(view):
        cx,cy=obs['screw_px']
        head=np.exp(-.5*(((xx-cx)/(6.*unit))**2+((yy-cy)/(7.2*unit))**2))
        trace=np.zeros_like(head,dtype='u1')
        pts=(np.asarray(obs['wire_px'])-[x,y])*16.
        cv.polylines(trace,[np.rint(pts).astype('i')],False,255,max(1,round(2*unit)),cv.LINE_AA,4)
        d=cv.distanceTransform((trace<84).astype('u1'),cv.DIST_L2,5)/unit
        stem=np.exp(-.5*(d/3.66)**2)*(1.-.78*head)
        sides.append(dict(head=head.astype('f'),stem=stem,combined=(.89*head+stem)))
    held=((xx//max(1,round(unit*4.2)))+2*(yy//max(1,round(unit*3.)))+1)%5<2
    return dict(sides=sides,held=held,box=rect,unit=unit,ref=ref,gray=ref@LUMA)


def compare(ctx,render):
    from .transport import LUMA
    from .regions import blur
    import cv2 as cv
    unit=ctx['unit']
    orig=ctx['gray']
    obs=render@LUMA
    change=obs-orig
    dx,dy=cv.Sobel(change,cv.CV_32F,1,0),cv.Sobel(change,cv.CV_32F,0,1)
    magnitude=abs(blur(change,.72*unit))
    hue=np.mean(abs(ctx['ref']-render),2)
    loss=.41*hue+.24*magnitude+.14*unit*np.hypot(dx,dy)/8.+.21*abs(change-blur(change,2.73*unit))
    def score(mask):
        def evaluate(zones):
            return [float(np.average(loss,weights=mask*v)) for v in zones]
        head,stem,sides=[evaluate([q[k] for q in ctx['sides']]) for k in ['head','stem','combined']]
        return dict(cost=np.mean(sides),sides=sides,head=np.mean(head),stem=np.mean(stem))
    return dict(fit=score(~ctx['held']),held=score(ctx['held']))


def improves(a,b,opt=OPT):
    g=opt['guard']
    return bool(b['cost']<a['cost']*g['joint'] and b['head']<a['head']*g['head'] and
          b['stem']<a['stem']*g['stem'] and np.all(np.array(b['sides'])<np.array(a['sides'])*g['per_side']))


def choose(data,opt=OPT):
    ids=[i for i,v in enumerate(data) if i and improves(data[0]['fit'],v['fit'],opt)]
    i=min(ids,key=lambda j:data[j]['fit']['cost'],default=0)
    return i if i and improves(data[0]['held'],data[i]['held'],opt) else 0


def ratings(path,ctx):
    from .feedback import load_rgb
    from .generate_textures import png
    a,b,c,d=ctx['box']
    rows=read(path/'plan.json')['trials']
    frames=[load_rgb(path/f'{i:03d}.png')[b:d,a:c] for i in range(len(rows))]
    data=[compare(ctx,u) for u in frames]
    for i,k in enumerate(data):
        print('Fastener',i,np.round([[k[z][s] for s in ('cost','head','stem')] for z in ('fit','held')],5).ravel(),flush=True)
    png(path/'comparison-set.png',np.vstack([ctx['ref'],*frames]))
    return data


def study(src,lab,view,opt=OPT):
    path=shoot(src,lab,view,opt)
    trials=read(path/'plan.json')['trials']
    ctx=context(view,opt)
    scores=ratings(path,ctx)
    i=choose(scores,opt)
    result=dict(initial=scores,first=digest(path/'series.json'),selected=i,trial=trials[i],verified=False)
    if i:
        test=expose(src,lab/'check',view,[trials[0],trials[i]],opt['confirmation'],opt['seed']+1,opt)
        check=ratings(test,ctx)
        result.update(confirmation=check,second=digest(test/'series.json'),verified=choose(check,opt)==1)
    write(lab/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Fit the existing socket, screw cap and return wire to the original exposure. Keep the silicone contact patches and both welds fixed. Require the mechanical contacts and two paired optical comparisons."""
    if not (parent/'optics.npz').is_file():
        raise Unsupported('No fitted spectacles')
    lab=folder/'fit'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise Unsupported('No safe fastener improved both sides on the optical recheck')
    t=result['trial']
    cfg['native']=dict(pad_fittings=dict(trial=t,sides=t['sides']))
    return dict(settings=dict(zip(OPT['parameters'],t['params'],strict=True)),contacts=t['sides'],
            confirmation=digest(lab/'solution.json'),note='Part sizes are fitted estimates from a single pose.')


def criterion(parent,folder,before,after):
    from .mount import inspect as mounted
    from .wire_profile import physical as frame
    from .feedback import load_rgb
    from .analyze_photos import selected
    from .complexion import consistency
    ctx=context(selected()[0])
    x,y,r,t=ctx['box']
    pairs=[compare(ctx,load_rgb(p/'matched.png')[y:t,x:r]) for p in (parent,folder)]
    actual=read(folder/'prepared.json')['statistics']
    if not actual['valid'] or any(not physical(row['counts']) for row in actual['sides'].values()):
        raise ValueError('Unlinked nose-rest hardware')
    surface=mounted(folder,folder/'mount')
    gaps={k:r['min_gap_mm'] for k,r in surface['surfaces'].items() if k.startswith(('Nose rest','Pad '))}
    safe=bool(frame(surface) and len(gaps)==8 and len(surface['surfaces'])==23)
    d=consistency(parent,folder,before,after,['glasses','eyes','nose','skin','head'])
    g=OPT['guard']
    ok=(safe and choose(pairs)==1 and d['dino'][1]<d['dino'][0]*g['dino'] and
         d['regional'][1,0]<d['regional'][0,0]*g['local'] and d['aligned'][1]>=d['aligned'][0]-g['alignment']
         and d['delta_e'][1,1]<d['delta_e'][0,1]+g['eyes'] and d['delta_e'][1,2]<d['delta_e'][0,2]+g['nose'])
    return bool(ok),dict(scores=pairs,mount=safe,clearance=gaps,**d)


def main():
    from .native_pass import perform
    return perform('response_field','pad_fittings','p193_fittings',proposal,criterion,
                'front face eye bare_face left45 right45 left90 right90',Unsupported)


if __name__=='__main__':
    main()
