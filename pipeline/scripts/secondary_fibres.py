"""Publish a measured additional lobe only on independently verified beard regions."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import shaft_sheen as sh,whisker_paths as wp,pale_evidence as evidence


class Unresolved(ValueError):
    pass


def merge(p,r,c,items):
    q=p.copy()
    used=np.zeros(len(p),'f')
    for centre,width,tone,mask in items:
        if (centre.shape!=p.shape or mask.shape!=(len(p),)
             or not np.array_equal(centre[:,0],p[:,0]) or not np.array_equal(width,r) or
             not np.array_equal(tone,c) or not np.all((mask>=0.)&(mask<=1.))
             or not np.isfinite(centre).all()):
            raise ValueError('Changed filament source, roots or gauge')
        chosen=mask>0.
        if ((used[chosen]>0.).any() or not np.array_equal(centre[~chosen],p[~chosen])
                or np.linalg.norm(p-centre,axis=-1).max()>1.05):
            raise ValueError('Incompatible or unregistered filament positions')
        used[chosen]=mask[chosen]
        q[chosen]=centre[chosen]
    return q,used


def recover(trial):
    ref=trial['field']
    guide=trial['groom']
    if digest(CP/ref['file'])!=ref['sha'] or digest(CP/guide['file'])!=guide['sha']:
        raise ValueError('Different guides or response from measured conditions')
    with np.load(CP/guide['file']) as z:
        return z['p'],z['r'],z['c'],np.load(CP/ref['file'])


def confirm(src,folder,view,zone,settings):
    from .optical_series import check
    result=read(folder/'decision.json')
    if not result['accepted'] or result['zone']!=zone or result['source']!=digest(src/'portrait.blend'):
        raise ValueError('Unconfirmed regional response')
    base,observed=None,None
    seeds=set()
    for label in ('screen','verification','large'):
        location=folder/label
        config=read(location/'plan.json')
        control=config['trials']
        series=read(location/'series.json')
        stats=read(folder/(label+'.json'))
        if (not check(location,series) or stats['plan']!=digest(location/'plan.json')
               or result[label]!=digest(folder/(label+'.json')) or not stats['accepted']
               or stats['sha']!=digest(location/'series.json') or config['model']!=result['source']
               or config['seed'] in seeds or config['samples']!=settings[label]['samples']
               or config['seed']!=settings[label]['seed'] or config['zone']!=zone or
               config['style']!={k:settings[k] for k in ('pigment','random')}):
            raise ValueError('Changed evidence for pale whiskers')
        seeds.add(config['seed'])
        if base is None:
            base=control[0]
            observed=series[0]
        elif (control!=[base,result['trial']] or
                 any(series[0][k]!=observed[k] for k in ('position','lens'))):
            raise ValueError('Recheck did not use selected foreground and camera')
        if label=='large' and max(config['resolution'])<4096:
            raise ValueError('Missing 4K whisker validation')
        for item,choice in zip(series,control,strict=True):
            rec=item['geometry']
            if (rec['settings']!=choice['params'] or rec['mask']!=choice['field']['sha']
                   or rec['groom']['sha']!=choice['groom']['sha']):
                raise ValueError('Unverified scattering parameters')
        scores=sh.measure(view,location,settings)
        i=sh.choose(scores)
        if (stats['index']!=i or control[i]!=result['trial'] or
              not sh.better(scores[0],scores[i],settings)):
            raise ValueError('Changed winner in held regions')
    return result['trial']


def research(src,dst,view):
    from .production_batches import on
    decisions={}
    with on('CPU'):
        for zone in ('chin','right','left'):
            lab=dst/zone
            # Establish the response to a physically mixed scattering lobe before solving paths.
            if zone=='chin':
                sh.study(src,lab,view,zone)
            else:
                opt=dict(sh.OPT,trials=[sh.OPT['trials'][i] for i in (0,3)])
                tests=sh.variants(src,lab,view,zone,opt)
                sh.probe(src,lab,view,zone,tests,'screen',opt)
            trial=wp.study(src,lab,view,zone)
            method='paths'
            if not trial['accepted']:
                trial=evidence.study(src,lab,view,zone)
                method='fidelity'
            if trial['accepted']:
                decisions[zone]=method
    return decisions


def approved(src,dst,view,decisions):
    rows=[]
    for zone,method in decisions.items():
        settings={'paths':wp.OPT,'fidelity':evidence.OPT}[method]
        row=confirm(src,dst/zone/method,view,zone,settings)
        if row['params']!=wp.OPT['parameters']:
            raise ValueError('Incompatible pale shaft material')
        rows.append(recover(row))
    return rows


def proposal(parent,folder,cfg,view):
    """Apply a local energy-conserving pale cuticle and diffuse lobe only to empirically supported paths. Freeze the original shaft radii and all root coordinates. Require both native and 4K gains per region."""
    from .facial_fibres import store
    from .beard_cut import persist
    from .whorl_fit import data
    decisions=research(parent,folder,view)
    if not decisions:
        raise Unresolved('No pale shaft region passed the regional and larger-scale measurements')
    base,r,c=data(parent)
    contributions=approved(parent,folder,view,decisions)
    points,w=merge(base,r,c,contributions)
    dest=folder/'pooled'
    motion=np.linalg.norm(points-base,axis=-1)
    record=dict(controls=[1.],moved=int((motion.max(1)>1.e-5).sum()),
                peak_mm=float(motion.max()),assigned=int((w>0).sum()))
    groom=store(dest,0,'beard',points,r,c,base[:,0],record)
    weight=dest/'influence.npy'
    if not weight.exists():
        np.save(weight,w)
    if not np.array_equal(w,np.load(weight)):
        raise ValueError('Different shaft influence')
    field=dict(file=weight.relative_to(CP).as_posix(),sha=digest(weight),active=record['assigned'])
    trial=dict(field=field,groom=groom,params=wp.OPT['parameters'])
    persist(folder,cfg,groom)
    style={k:wp.OPT[k] for k in ('pigment','random')}
    cfg['native']=dict(secondary_fibres=dict(trial=trial,style=style,regions=decisions))
    return dict(edit=cfg['native']['secondary_fibres'],proofs={zone:digest(folder/zone/method/'decision.json')
             for zone,method in decisions.items()},paths=record)


def criterion(parent,folder,before,after):
    from .transport import LUMA
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .root_pigment import global_guard
    view=selected()[0]
    spec=read(folder/'params.json')['native']['secondary_fibres']
    plates=[load_rgb(src/'matched.png')@LUMA for src in (parent,folder)]
    rows={}
    ok=global_guard(before,after)
    for zone in spec['regions']:
        (x,y,u,v),w,h,px=sh.region(view,zone)
        target=view['rgb'][y:v,x:u].astype('f')/255.@LUMA
        pair=[sh.score(target,a[y:v,x:u],w,h,px) for a in plates]
        rows[zone]=dict(measured=pair,passed=sh.better(*pair))
        ok&=rows[zone]['passed']
    return bool(ok),dict(regions=rows,promoted=bool(ok))


def audit(parent,folder):
    from .analyze_photos import selected
    from .whorl_fit import data
    cfg=read(folder/'params.json')['native']['secondary_fibres']
    record=read(folder/'changes.json')['updates']
    methods=cfg['regions']
    if not methods or cfg!=record['edit'] or any(
            digest(folder/k/m/'decision.json')!=record['proofs'][k] for k,m in methods.items()):
        raise ValueError('Invalid selection for secondary shaft reflection')
    base,r,c=data(parent)
    q,w=merge(base,r,c,approved(parent,folder,selected()[0],methods))
    if (not all(np.array_equal(a,b) for a,b in zip((q,r,c,w),recover(cfg['trial']),strict=True))
            or not all(np.array_equal(a,b) for a,b in zip((q,r,c),data(folder),strict=True))):
        raise ValueError('Mismatched physical groom')
    proof=read(folder/'prepared.json')['statistics']
    if (proof['effect']['assigned']!=int((w>0).sum()) or proof['mask']!=cfg['trial']['field']['sha']
            or proof['groom']['sha']!=cfg['trial']['groom']['sha']):
        raise ValueError('Mismatched shader')
    return dict(regions=methods,paths=record['paths'])


def stage():
    from .native_selection import build
    return build('root_pigment','secondary_fibres',219,'sheen',
             'probe_shaft_sheen shaft_sheen pale_fibres pale_evidence whisker_paths root_pigment '
             'sub_labial whorl_fit goatee beard_cut facial_fibres probe_facial_fibres probe_relay '
             'optical_series pigment_delta coverage raster anchor camera',
             ['shaft-sheen','pale-fibres','pale-evidence','whisker-paths','root-pigment',
              'sub-labial','goatee','beard-cut','anchor'],criterion,audit)


def main():
    from .native_pass import perform
    return perform('root_pigment','secondary_fibres','p219_sheen',proposal,criterion,
                   'front face left45 right45 left90 right90 eye',Unresolved)


if __name__=='__main__':
    main()
