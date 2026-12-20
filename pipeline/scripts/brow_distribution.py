"""Fit visible stroke polarity while conserving projected strand area in each brow sector."""
import numpy as np
from . import brow_vectors as b,facial_fibres as ff
from .common import CP,ROOT,digest,write,read
OPT=read(ROOT/'configs/brow-distribution.json')


def balance(mass,radius,label,score,cap):
    if (mass.ndim!=1 or not mass.size or not mass.shape==radius.shape==label.shape==score.shape
          or not np.isfinite(mass+radius+score).all() or radius.min()<=0. or radius.max()>cap
          or mass.min()<0. or label.dtype.kind not in 'ui' or label.min()<0):
        raise ValueError('Unsupported local area correction')
    _,groups=np.unique(label,return_inverse=True)
    total=np.bincount(groups,mass)
    lo=np.full_like(total,-14.)
    hi=-lo
    maximum=np.minimum(2.75,cap/radius)
    def solve(x):
        return np.clip(np.exp(np.clip(score,-7.,7.)+x[groups]),.32,maximum)
    for _ in range(43):
        mid=(lo+hi)*.5
        amp=solve(mid)
        limited=np.bincount(groups,mass*amp)<total
        lo=np.where(limited,mid,lo)
        hi=np.where(limited,hi,mid)
    out=solve(.5*(lo+hi))
    out[(total[groups]<=1.e-12)|(mass==0.)]=1.
    if not np.allclose(np.bincount(groups,mass*out),total,atol=1.e-8,rtol=1.e-8):
        raise ValueError('Inconsistent projected area')
    return out


def stroke(A,image,w,px):
    from .goatee import lowpass
    if w.shape!=image.shape or A.shape[0]!=w.size or np.min(w)<0.:
        raise ValueError('Image and geometry disagree')
    high=lowpass(image,w,1.42*px)-image
    den=A.T@w.ravel()
    signal=A.T@(w*high).ravel()
    return np.tanh(signal/(.039*(den+.08)))*np.minimum(1.,den/.45)


def features(ctx,opt=OPT):
    from .chin_scatter import basis
    xy=ctx['xy']
    d=ctx['d']
    primary=ctx['primary']
    w=primary*(~ctx['held'])
    radius=ctx['r'][ctx['ids']].max(axis=1).astype('d')
    A=basis(xy,d,w.shape,opt['span_px']*ctx['px'],2)
    trace=stroke(A,ctx['photo'],w,ctx['px'])
    measure=np.linalg.norm(np.diff(xy,axis=1),axis=-1)*.5*(d[:,1:]+d[:,:-1])
    weight=measure.sum(axis=1)
    size=np.tanh(np.log(radius/.031)/.69)
    cx=xy[...,0].mean(axis=1)
    side=(cx>w.shape[1]/2).astype(int)
    sector=np.zeros(len(side),int)
    for k in (0,1):
        active=side==k
        x=cx[active]
        lo,hi=np.quantile(x,[.02,.98])
        unit=np.clip((x-lo)/max(1.,hi-lo),0.,.999999)
        sector[active]=(unit*opt['sectors']).astype(int)+opt['sectors']*k
    return weight,radius,sector,size,trace


def recipes(src,lab,ctx,run,opt=OPT):
    from .brow_scatter import finish
    rows=[]
    mass,radius,labels,size,trace=features(ctx,opt)
    initial=finish(read(src/'params.json'),0.)
    before=np.bincount(labels,mass)
    for i,params in enumerate(opt['trials']):
        hold,signal,style=params
        gain=balance(mass,radius,labels,hold*size+signal*trace,opt['cap'])
        r=ctx['r'].copy()
        r[ctx['ids']]*=gain[:,None]
        actual=r[ctx['ids']].max(axis=1)/radius
        after=np.bincount(labels,mass*actual)
        difference=float(np.max(abs(before-after)/np.maximum(1.e-6,before)))
        if difference>1.e-6:
            raise ValueError('Shaft volume in brow profile has changed')
        if not run and not (lab/'guides'/f'{i:03d}.npz').is_file():
            raise ValueError('Missing fitted calibre record')
        spec=ff.store(lab/'guides',i,'brows',ctx['p'],r,ctx['c'],ctx['roots'],dict(controls=params))
        rows.append(dict(params=params,groom=spec,finish=dict(initial,**opt['styles'][style]),
                         sectors=len(before),area_error=difference))
    return rows


def series(src,folder,ctx,rows,stage,run,opt=OPT):
    place=b.capture(src,folder,ctx,rows,stage,run,opt,'probe_brow_distribution')
    for element,item in zip(read(place/'series.json'),rows,strict=True):
        if element['geometry']['finish']!=item['finish']:
            raise ValueError('Unconfirmed microfacet values')
    return place


def study(src,lab,view,run=True,opt=OPT):
    ctx=ff.geometry(src,view,'brows')
    trials=recipes(src,lab,ctx,run,opt)
    proofs={}
    values={}
    def shoot(stage,items):
        place=series(src,lab,ctx,items,stage,run,opt)
        proofs[stage]=dict(series=digest(place/'series.json'),plan=digest(place/'plan.json'))
        values[stage]=[b.scores(ctx,x) for x in b.images(ctx,place)]
        if run:
            print(stage,[[round(row[k]['total'],6) for k in ('fit','held')] for row in values[stage]],flush=True)
    shoot('screen',trials)
    i=b.choose(values['screen'])
    ok=False
    if i:
        for stage in ('verification','large'):
            shoot(stage,[trials[0],trials[i]])
        ok=bool(b.passes(values['screen'][0],values['screen'][i])
              and b.passes(*values['verification']) and b.passes(*values['large']))
    result=dict(source=digest(src/'portrait.blend'),control=trials[i],choice=i,
             scores=values,proofs=proofs,qualified=ok)
    doc=lab/'decision.json'
    if run and not doc.exists():
        write(doc,result)
    if read(doc)!=result:
        raise ValueError('Mismatched brow response')
    return result


def proposal(parent,folder,cfg,view):
    """Conserve the measured projected area of the brow in each sector. Vary individual diameters according to observed dark strokes, and bracket microfacet roughness with fixed guide trajectories."""
    from .brow_scatter import persist
    lab=folder/'bench'
    info=study(parent,lab,view,run=not (lab/'decision.json').exists())
    if not info['choice']:
        raise ff.Weak('No measurable reduction of eyebrow loss')
    ctx=ff.geometry(parent,view,'brows')
    values=b.unpack(info)
    proof=b.physics(ctx,*values)
    if proof['moved'] or proof['color_edits']:
        raise ValueError('Unexpected change to the eyebrow trajectory or colour')
    persist(folder,cfg,*values,info['control']['finish'])
    edit=b.recipe(lab,info)
    cfg['native']=dict(brow_distribution=edit)
    return dict(edit=edit,geometry=proof,screened=info['qualified'])


def audit(parent,folder):
    from .analyze_photos import selected
    from .coverage import read_hair
    view=selected()[0]
    lab=folder/'bench'
    info=study(parent,lab,view,run=False)
    ctx=ff.geometry(parent,view,'brows')
    values=b.unpack(info)
    expected=b.physics(ctx,*values)
    cfg=read(folder/'params.json')
    paint=cfg['optical_scene']['filament']['brows']
    final=(*read_hair(folder,'brows'),np.load(CP/paint['file']))
    prepared=read(folder/'prepared.json')['statistics']
    edit=b.recipe(lab,info)
    control=info['control']
    if (cfg['native']['brow_distribution']!=edit or expected['moved'] or expected['color_edits']
         or not all(np.array_equal(a,f) for a,f in zip(values,final,strict=True))
         or read(folder/'changes.json')['updates']!=dict(edit=edit,geometry=expected,screened=info['qualified'])
         or digest(CP/paint['file'])!=paint['sha'] or prepared['settings']!=control['params']
         or prepared['finish']!=control['finish'] or prepared['audit']['sha']!=control['groom']['sha']
         or prepared['audit']['root_error_mm']>.0002 or prepared['audit']['n']!=expected['roots']
         or cfg['optical_scene']['detailed']['optics']['shafts']['parts']['brows']!=control['finish']):
        raise ValueError('Different physical scattering model or stored shaft data')
    return dict(geometry=expected,qualified=info['qualified'],sectors=control['sectors'],
          area_error=control['area_error'],held=[q['held']['total'] for q in info['scores']['large']])


def stage():
    from .native_selection import build
    return build('brow_vectors','brow_distribution',230,'mass',
           'brow_vectors probe_brow_vectors brow_scatter brow_albedo probe_relay optical_series '
           'root_pigment facial_fibres probe_facial_fibres strand_balance coded_fibres goatee '
           'coverage raster anchor camera pigment_delta chin_scatter strand_bundle fibre_optics',
           ['brow-distribution','brow-vectors','brow-scatter','brow-albedo','root-pigment','goatee',
            'strand-balance','strand-codes','anchor','chin-scatter'],b.criterion,audit)


def main():
    from .native_pass import perform
    return perform('brow_vectors','brow_distribution','p230_mass',proposal,b.criterion,
                   'front face left45 right45 left90 right90 eye',ff.Weak)


if __name__=='__main__':
    main()
