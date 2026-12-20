"""Pair a measured change in the profile of the tear lake with matched reference exposures."""
import numpy as np
from . import canthus_profile as c
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/medial-margin.json')


def tint(colors,amount):
    if (colors.shape!=(336,4) or not np.all((colors>=0.)&(colors<=1.))
          or not 0.<=amount<=.64):
        raise ValueError('Invalid vascular transition')
    u,v=np.meshgrid(np.linspace(0.,1.,24),np.linspace(-1.,1.,14),indexing='ij')
    rim=(.38+.62*v*v)*c.duct.fade((u-.36)/.33)
    balance=c.duct.fade((u-.145)/.24)*(.67+.33*rim)
    out=colors.copy()
    # Retain the measured per-vertex vascular gradients and the existing scleral junction.
    gain=1.+amount*balance[...,None]*(np.array([.51,.87,.81])+rim[...,None]*[.43,.64,.54])
    out[:,:3]*=gain.reshape(-1,3)
    if not np.all(out<=1.):
        raise ValueError('Clipped conjunctival material')
    return out


def accept(before,after,pinch,opt=OPT):
    limits=opt['gate']
    if len(before)!=len(after) or len(before)!=2 or not 0.<=pinch<limits['max_pinch']:
        return False
    if sum(x['cost'] for x in after)>limits['cost']*sum(x['cost'] for x in before):
        return False
    return all(v['cost']<u['cost']*limits['worst'] and v['error']<u['error']+limits['error']
             and v['seam']<u['seam']+limits['seam'] for u,v in zip(before,after,strict=True))


def choose(values,ratios,opt=OPT):
    if not values or len(values)!=len(ratios) or ratios[0]!=1.:
        raise ValueError('Missing original tissue profile')
    def loss(j):
        return (sum(r['cost'] for r in values[j])/sum(r['cost'] for r in values[0])+
                opt['gate']['contribution']*ratios[j])
    eligible=[0]+[i for i in range(1,len(values)) if accept(values[0],values[i],ratios[i],opt)]
    return min(eligible,key=loss)


class Uncertain(ValueError):
    pass


def physical(src,lab,run=True,opt=OPT):
    from .runtime import blender
    from .production_batches import on
    folder=lab/'shape'
    doc=folder/'profile.json'
    if run and not doc.exists():
        with on('CPU'):
            blender('Medial profiles','probe_canthus_profile','observe',folder,
                file=src/'portrait.blend',log=lab/'trace.log')
    info=read(doc)
    if (info['source']!=digest(src/'portrait.blend') or info['version']!=src.name or
         info['settings']!=c.OPT or set(info['sides'])!={'L','R'}):
        raise ValueError('Different source of geometric observations')
    scale=c.OPT['px_per_mm']
    values={}
    for side,side_data in info['sides'].items():
        path=folder/(side+'.npz')
        if digest(path)!=side_data['array']:
            raise ValueError('Changed tissue mask')
        vals=[]
        with np.load(path) as z:
            base=z['initial']
            for j,(row,masks) in enumerate(zip(side_data['probes'],z['mask'],strict=True)):
                profile=c.OPT['profiles'][j]
                views=[c.reading(mask,scale) for mask in masks]
                cosine=c.duct.orientation(base,c.shape(base,profile))
                ok=bool(j and c.permitted(vals[0]['views'],views)
                    and cosine>c.OPT['checks']['max_angle_cos'] and row['edge']['open_fraction']==0.)
                if (row['params']!=profile or row['views']!=views or len(views)!=len(c.OPT['poses'])
                     or row['permitted']!=ok or abs(cosine-row['alignment'])>1.e-7):
                    raise ValueError('Unexpected physical measurements')
                vals.append(row)
        values[side]=vals
    def ratio(k):
        return np.mean([v['pinch'] for group in values.values() for v in group[k]['views']])
    baseline=ratio(0)
    if baseline<.08:
        raise Uncertain('No narrow isthmus is visible in the measured camera views')
    controls=[dict(params=params,ratio=float(ratio(params[0])/baseline))
            for params in opt['trials'] if not params[0] or all(q[params[0]]['permitted'] for q in values.values())]
    if len(controls)<2:
        raise Uncertain('No credible softer connection at the medial corner')
    return controls


def expose(src,lab,view,key,trials,run=True,opt=OPT,side=None,probe='probe_medial_margin'):
    from .lacrimal import bounds
    from .runtime import blender
    from .pigment_delta import resized
    from .optical_series import check
    from .production_batches import on
    setup=opt[key]
    base=list(view['rgb'].shape[1::-1])
    edge=setup.get('edge',max(base))
    rect=bounds(view['pts'][[133,362],:2],view['row']['face_width_px']/710.).astype(int).tolist()
    size=([edge,round(edge*.65)] if side else [round(a*edge/max(base)) for a in base])
    folder=lab/key if not side else lab/key/side
    source=src/'portrait.blend'
    spec=dict(model=digest(source),trials=trials,original=base,resolution=size,
        rect=rect,box=None if side else resized(rect,base,size),samples=setup['samples'],
        seed=setup['seed'],patch_mm=opt['patch_mm'],eye=side,method=digest(ROOT/'scripts'/(probe+'.py')))
    doc=folder/'plan.json'
    if run and not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Unverified canthal illumination model')
    if run and not (folder/'series.json').exists():
        with on('CPU'):
            blender('Tear lake '+key,probe,'study',folder,
                     file=source,log=folder/'cycles.log')
    shots=read(folder/'series.json')
    if not check(folder,shots):
        raise ValueError('Inconsistent processor')
    for trial,row in zip(trials,shots,strict=True):
        if (row['geometry']['settings']!=trial['params'] or set(row['geometry']['states'])!={'R','L'}
             or row['view']!=('Portrait • eye' if side else 'Camera • reference')
             or any(row[k]!=shots[0][k] for k in ['box','gamma','exposure'])
             or any(x['edge']['open_fraction'] or x['peak_mm']>.251 for x in row['geometry']['states'].values())):
            raise ValueError('Changed wet insertion in trial')
    return folder


def measures(view,paths):
    from .feedback import load_rgb
    from .lacrimal import regions,measure
    sites=view['pts'][[133,362],:2]
    scale=view['row']['face_width_px']/710.
    src=view['rgb'].astype('f')/255.
    truth=regions(src,sites,scale)
    def calc(path):
        img=load_rgb(path,src.shape[1::-1])
        return [measure(x,y) for x,y in zip(truth,regions(img,sites,scale),strict=True)]
    return [calc(path) for path in paths]


def screen(src,lab,view,run=True,opt=OPT):
    controls=physical(src,lab,run,opt)
    folder=expose(src,lab,view,'screen',controls,run,opt)
    scores=measures(view,[folder/f'{i:03d}.png' for i in range(len(controls))])
    k=choose(scores,[x['ratio'] for x in controls],opt)
    return controls,scores,k
