"""Protect the visible iris fibres and the pupil while changing real lamp positions and powers."""
from . import iris_flash as m, pupil_registration as pr
from .common import ROOT,OUT,REPORT,CP,digest,read,write
from .journal import signature
import cv2 as cv
import numpy as np

OPT=read(ROOT/'configs/iris-clarity.json')
PAGE=m.PAGE/'clarity'


def admit(base,result):
    return bool(m.accept(result,base['score']) and pr.clear(base['pupil'],result['pupil'])
                and result['ring']>=pr.RULE['detail'])


def samples(exponent=OPT['exponent']):
    from scipy.stats import qmc
    ranges=OPT['bounds']
    rows=qmc.Sobol(len(ranges)+2,seed=OPT['seed'],scramble=True).random_base2(exponent)
    def shape(row):
        d={k:lo+(hi-lo)*t for t,(k,(lo,hi)) in zip(row,ranges.items())}
        key=lambda options,x:options[int(len(options)*row[x])]
        return {key(m.OPT['anchors'],-1):d['anchor'],key(OPT['fills'],-2):d['power'],
                'Dome':d['dome'],'Softbox':d['softbox'],'Kicker':d['rim'],'Bounce':d['bounce'],
                m.UPPER:d['strip'],m.KEY:d['lower'],'Eyelight • 00.001':d['first'],
                'Eyelight • 01.001':d['second']}
    return [shape(x) for x in rows]


def luminance(im):
    return cv.transform(im,np.asarray([[.27,.64,.09]],'f'))


def band(a,b,labels,width):
    if (a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3 or a.shape[:2]!=labels.shape
       or not np.isin(labels,[0,1,2]).all() or np.count_nonzero(labels==2)<128):
        raise ValueError('Unregistered or missing optical surfaces')
    values=[m.detail(luminance(x),labels==1,width) for x in (a,b)]
    if min(values)<=.0001:
        raise ValueError('No usable pigment band')
    return values[1]/values[0]


def evaluate(a,b,parts,labels,source,width):
    return dict(**m.measure(a,b,parts,source,width),pupil=pr.measure(luminance(b),labels),
                   ring=band(a,b,labels,width))


def rigs():
    first=read(m.PAGE/'pilot.json')['measures']
    follow=read(m.PAGE/'forecast.json')
    return {'base':{},**{k:r['receipt']['levels'] for k,r in first.items()},
          **{r['tag']:r['levels'] for r in follow['shortlist']}}


def measures(label,series,stage):
    source=read(m.PAGE/'transport.json')['origin']
    cfg=m.OPT[stage]
    w=cfg['width']
    labels=pr.mask(pr.evidence(),w,cfg['crop'])
    a,masks,info=m.expose('base',{},stage)
    baseline=evaluate(a,a,masks,labels,source,w)
    table={}
    for name,changes in series.items():
        if name=='base':
            continue
        b,areas,note=m.expose(name,changes,stage)
        if any(not np.array_equal(areas[k],v) for k,v in masks.items()):
            raise ValueError('Camera mismatch')
        r=evaluate(a,b,masks,labels,source,w)
        table[name]=row=dict(**r,approved=admit(baseline,r),receipt=note)
        write((ROOT/note['image']).with_name('clarity.json'),dict(source=source,base=baseline,control=info,
               thresholds=[m.OPT['guards'],pr.OPT,pr.RULE['detail']],data=row))
        print(stage,name,'cost/detail/ring/contrast/glint',
           *(round(z,4) for z in (r['score'],r['detail'],r['ring'],r['pupil']['contrast'],r['pupil']['glint'])),
             row['approved'],flush=True)
    doc=dict(measures=table,projector=digest(pr.PAGE/'projection.json'),exposure=cfg,photo=source,
             control=info,baseline=baseline)
    write(PAGE/(label+'-'+stage+'.json'),doc)
    return doc


def forecast():
    """Use independent Cycles light groups for screening. Full renders decide the result."""
    from .eye_meter import readout
    from .eye_source import quality
    cv.setNumThreads(2)
    root,fields,lut,zones,info=m.basis()
    cfg=m.OPT['meter']
    width=cfg['size']
    labels=pr.mask(pr.evidence(),width,cfg['crop'])
    zones.update(pupil=labels==2,ring=labels==1)
    plan=dict(controls=OPT,frame=cfg,workers=[digest(ROOT/'scripts'/(k+'.py')) for k in
         ['iris_flash','eye_source','glare','pupil_registration','eye_meter']],
         exposure=digest(m.PAGE/'transport.json'),mask=digest(pr.PAGE/'projection.json'))
    all_lamps=list(fields)
    def mat(proposals):
        return np.array([[d.get(k,float(k not in m.OPT['panels'])) for k in all_lamps] for d in proposals])
    rng=np.random.default_rng(OPT['seed'])
    entries=[]
    names={}
    count=0
    for name,n in OPT['pixel_sample'].items():
        ix=rng.choice(np.flatnonzero(zones[name]),n,replace=False)
        entries.append(np.stack([z.reshape(-1,3)[ix] for z in fields.values()],axis=2))
        names[name]=slice(count,count+n)
        count+=n
    rays=np.concatenate(entries)
    sample=readout(rays,mat([{}]),lut)[0]
    target=info['origin']
    goals=OPT['calibrated']
    def sparse(levels):
        values=readout(rays,levels,lut)
        region=lambda k: values[:,names[k]]
        iris,pupil,ring=map(region,['iris','pupil','ring'])
        black=(iris<.015).mean(1)
        median,peak=np.quantile(iris,[.5,.9945],axis=1)
        veil=((pupil>pr.OPT['mist'])&(pupil<pr.OPT['glint'])).mean(1)
        white=(iris>.27).mean(1)
        bright=(pupil>=pr.OPT['glint']).mean(1)
        core=np.median(pupil,axis=1)
        contrast=np.median(ring,axis=1)-core
        dark=(ring<pr.OPT['dark']).mean(1)
        skin=abs(region('skin')-sample[None,names['skin']]).mean(1)
        sclera=np.median(region('sclera'),axis=1)
        pos=lambda a:np.maximum(a,0.)
        score=(13*abs(median-target['median'])+1.21*abs(black-target['near_black'])+6.*abs(white-.014)
          +.46*abs(peak-.53)+2.4*skin+1.6*abs(sclera-.185)+18*pos(skin-.040)+8*pos(.044-median)
          +4*pos(.43-peak)+3*pos(peak-.67)+4*pos(black-.159)+23*pos(.016-contrast)
          +5*pos(bright-.071)+2.3*pos(veil-.185)+2.4*dark+.55*veil+10*pos(core-.017))
        return np.column_stack([score,median,peak,black,skin,sclera,veil,core,contrast,bright,dark])
    proposals=samples()
    cutoff=OPT['chunk']
    levels=mat(proposals)
    coarse=np.concatenate([sparse(levels[i:i+cutoff]) for i in range(0,len(proposals),cutoff)])
    if not np.isfinite(coarse).all():
        raise ValueError('Non finite coarse estimate')
    print('Estimated',len(coarse),'power configurations',flush=True)
    groups={}
    for idx in np.argsort(coarse[:,0]):
        pair=tuple(sorted(set(proposals[idx])&set(m.OPT['anchors']+OPT['fills'])))
        if len(pair)!=2:
            raise ValueError('Two independent mounts expected')
        group=groups.setdefault(pair,[])
        if len(group)<OPT['per_pair']:
            group.append(int(idx))
    selected=[i for group in groups.values() for i in group]
    # Fit on a compact window with full pixel density. Both measurements exclude
    # highlights and iris boundaries. One also excludes the ray-traced pupil.
    ys,xs=np.nonzero(zones['iris']|(labels>0))
    crop=(slice(ys.min()-24,ys.max()+25),slice(xs.min()-24,xs.max()+25))
    ring=labels[crop]
    mask=zones['iris'][crop]
    photons=np.stack([v[crop].reshape(-1,3) for v in fields.values()],2)
    def image(weights):
        return readout(photons,weights,lut,True).reshape((len(weights),)+mask.shape+(3,))
    original=image(mat([{}]))[0]
    orig=luminance(original)
    wide=m.detail(orig,mask,width)
    narrow=m.detail(orig,ring==1,width)
    def rank(rgb,skin,sclera):
        result=quality(rgb,mask)
        y=luminance(rgb)
        p=pr.measure(y,ring)
        a=result['eye']
        frame=m.detail(y,mask,width)/wide
        fibres=m.detail(y,ring==1,width)/narrow
        shape=float(result['minor_major'])
        score=(m.appearance(a,target)+.11*abs(shape-.85)+.009*(skin*255.)+1.6*abs(sclera-.185)+
             1.3*max(0.,goals['min_band']-frame)+2.3*max(0.,goals['min_ring_band']-fibres)
             +10.*max(0.,.017-p['contrast'])+2.6*max(0.,p['mist']-goals['avoid_mist'])
             +7*max(0.,p['glint']-.073)+.77*p['dark']+1.06*p['mist']+.52*p['glint']+
             12.*max(0.,.044-a['median'])+15*max(0.,skin-.042)+.6*max(0.,.73-shape))
        safe=(a['peak']>=goals['min_glint_peak'] and a['median']>=goals['min_median']
             and p['glint']<=goals['max_glint_fraction'] and p['contrast']>=goals['min_contrast']
             and shape>=goals['min_shape'] and skin<=goals['max_skin'])
        return dict(predict=float(score),plausible=bool(safe),first=frame,annulus=fibres,
                pupil=p,shape=shape,aperture=a,skin=skin*255.,sclera=sclera)
    estimates=[]
    batch=OPT['dense_batch']
    for offset in range(0,len(selected),batch):
        ids=selected[offset:offset+batch]
        for i,candidate in zip(ids,image(levels[ids]),strict=True):
            result=rank(candidate,*coarse[i,4:6])
            estimates.append(dict(index=i,label='trace_%05d'%i,levels=proposals[i],**result))
    controls=rigs()
    validation={}
    for key,value in controls.items():
        power=mat([value])
        validation[key]=rank(image(power)[0],*sparse(power)[0,4:6])
    final=[]
    for trial in sorted(estimates,key=lambda x:x['predict']):
        idx=trial['index']
        if (not trial['plausible'] or any(np.linalg.norm(levels[idx]-levels[other['index']])<.52
                                           for other in final)):
            continue
        final.append(trial)
        print(trial['label'],list(trial['levels'])[:2],'rank, median, wide, ring, glint, veil',
              *(round(x,4) for x in [trial['predict'],trial['aperture']['median'],trial['first'],trial['annulus'],
                trial['pupil']['glint'],trial['pupil']['mist']]),flush=True)
        if len(final)==OPT['trial']:
            break
    plan.update(space=signature(None,proposals,[]),total=len(proposals),detail=len(estimates),repeat=validation)
    store=root/'clarity'/signature(None,plan,[])[:16]
    store.mkdir(parents=True,exist_ok=True)
    np.save(store/'sparse.npy',coarse)
    write(store/'dense.json',estimates)
    record=dict(**plan,folder=store.relative_to(ROOT),rows=digest(store/'sparse.npy'),
        scores=digest(store/'dense.json'),final=final)
    write(PAGE/'screen.json',record)
    return record


def check():
    cv.setNumThreads(2)
    screen=read(PAGE/'screen.json')
    parent=ROOT/screen['folder']
    if (screen['controls']!=OPT or screen['exposure']!=digest(m.PAGE/'transport.json')
        or screen['mask']!=digest(pr.PAGE/'projection.json') or screen['rows']!=digest(parent/'sparse.npy')
        or screen['scores']!=digest(parent/'dense.json')):
        raise ValueError('Missing meter or modified screen')
    proposals=samples()
    if signature(None,proposals,[])!=screen['space'] or any(q['levels']!=proposals[q['index']] for q in screen['final']):
        raise ValueError('Wrong light parameters')
    series={x['label']:x['levels'] for x in screen['final']}
    if not series:
        raise ValueError('No physical lamps')
    pilot=measures('traced',series,'pilot')['measures']
    def cost(k):
        r=pilot[k]
        p=r['pupil']
        return r['score']+.45*p['mist']+.7*p['glint']+1.3*p['dark']
    keys=sorted([k for k in series if pilot[k]['approved']],key=cost)[:OPT['recheck']]
    held=measures('traced',{k:series[k] for k in keys},'held')['measures']
    winner=m.best(pilot,held)
    write(PAGE/'verdict.json',dict(screen=digest(PAGE/'screen.json'),pilot=digest(PAGE/'traced-pilot.json'),
         held=digest(PAGE/'traced-held.json'),winner=winner,levels=series.get(winner)))
    print('Confirmed',winner,flush=True)
    return winner


if __name__=='__main__':
    if not (PAGE/'screen.json').is_file():
        forecast()
    check()
