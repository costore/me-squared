"""Fit a calibrated root transition under fixed light and lens, with a separate bald control."""
import numpy as np
from .common import ROOT,CP,OUT,REPORT,digest,read,write
from . import follicle_atlas as atlas,lash_surface as s

OPT=read(ROOT/'configs/follicle-finish.json')
PAGE=s.PAGE


def parameters(row):
    if len(row)!=6 or not all(low<=v<=high for v,(low,high) in zip(row,(
            (0.,.9),(0.,36.),(0.,.5),(0.,1.),(.45,1.),(.08,.65)))):
        raise ValueError('Out of range hair or follicle profile')
    return dict(zip(OPT['parameters'],row))


def safe(metrics):
    if not all(np.isfinite(v) and v>=0 for v in metrics.values()):
        raise ValueError('Invalid contact score')
    guard=OPT['limits']
    upper=dict(peak='top',fall='fall',surround='surround',outside='outside')
    gates={k:metrics[name]<=guard[k] for k,name in upper.items()}
    for k in ('root','stalk','end'):
        lo,hi=guard[k]
        gates[k]=lo<=metrics[k]<=hi
    cost=.68*metrics['top']+.14*metrics['fall']+.12*abs(1.-metrics['root'])+.06*metrics['surround']/guard['surround']
    return dict(gates=gates,cost=float(cost),approved=bool(all(gates.values())))


def prepare(label):
    from .runtime import blender
    from . import limbus
    from .journal import signature
    control=read(limbus.PAGE/'proof.json')
    asset=OUT/'options/limbus/digital_human_limbus.blend'
    if not control['approved'] or digest(asset)!=control['sha']:
        raise ValueError('No confirmed macro base')
    installed=read((ROOT/control['model']).with_name('plan.json'))
    root,data=atlas.bake()
    row=OPT['profiles'][label]
    params=parameters(row) if row else None
    dependency=lambda k:digest(ROOT/'scripts'/(k+'.py'))
    setup=dict(worker=dependency('probe_follicle_finish'),rig=dependency('probe_ring_portrait'),
        atlas=data,pose=installed['pose'],source=control['sha'],label=label,params=params,
        gradient=OPT['gradient'],colour=OPT['colour'],darkening=OPT['darkening'])
    folder=root/(label+'-'+signature(None,setup,[])[:12])
    doc=folder/'design.json'
    if not doc.exists():
        write(doc,setup)
    if read(doc)!=setup:
        raise ValueError('Inconsistent material')
    if not (folder/'saved.json').exists():
        blender('Contact setup '+label,'probe_follicle_finish','design',doc,
                file=asset,log=folder/'setup.log')
    saved=read(folder/'saved.json')
    model=folder/'portrait.blend'
    if (digest(model)!=saved['sha'] or digest(doc)!=saved['input'] or saved['count']!=data['n']
            or saved['hidden']!=(label=='bare') or (params is not None)!=saved['coated']):
        raise ValueError('Corrupt contact setup')
    return model,setup,saved


def plate(key,stage):
    from .runtime import blender
    from . import pixel_audit,production_batches
    from .journal import signature
    model,setup,stored=prepare(key)
    plan=dict(model=stored['sha'],sensor=OPT[stage],engine=production_batches.preferred(),
              worker=setup['worker'],border=digest(ROOT/'scripts/probe_iris_flash.py'))
    lab=model.parent/(stage+'-'+signature(None,plan,[])[:10])
    spec=lab/'take.json'
    if not spec.exists():
        write(spec,plan)
    if read(spec)!=plan:
        raise ValueError('Different contact test')
    proof=lab/'receipt.json'
    image=lab/'eye.png'
    if not proof.exists():
        blender('Verify roots '+key+' '+stage,'probe_follicle_finish','shoot',spec,file=model,log=lab/'exposure.log')
    doc=read(proof)
    if (doc['input']!=digest(spec) or doc['image']!=digest(image)
        or doc['spp']!=plan['sensor']['samples'] or doc['seed']!=plan['sensor']['seed']
        or not pixel_audit.file(image)['ok']):
        raise ValueError('Rejected root camera check')
    return dict(model=model.relative_to(ROOT),asset=stored,frame=image.relative_to(ROOT),exposure=doc)


def shots(stage,keys):
    from .production_batches import on
    records={k:plate(k,stage) for k in ['control','bare',*keys]}
    engines={q['exposure']['engine'] for q in records.values()}
    if len(engines)>1:
        with on('CPU'):
            return shots(stage,keys)
    write(PAGE/(stage+'-frames.json'),records)
    return records


def coordinates(xy,index,width,crop):
    scale=width/4096.
    if (xy.ndim!=3 or xy.shape[2]!=2 or index.shape!=(len(xy),) or np.any(index<0.)
            or np.any(index>=xy.shape[1]-2) or not np.isfinite(xy).all()):
        raise ValueError('Wrong lash projection')
    source=[[],[],[]]
    for data,j in zip(xy,index):
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(data,axis=0),axis=1))]
        arc-=np.interp(j,np.arange(len(data)),arc)
        if arc[-1]<21. or np.any(np.diff(arc)<=0.):
            raise ValueError('Degenerate shaft view')
        intervals=[np.arange(-9,16),arc[-1]*np.linspace(.32,.50,9),arc[-1]*np.linspace(.68,.84,9)]
        def evaluate(t):
            start=data[0]+(data[1]-data[0])/float(arc[1]-arc[0])*(-24.)
            return np.stack([np.interp(t,np.r_[arc[0]-24.,arc],np.r_[start[k],data[:,k]])
                         for k in (0,1)],axis=-1)
        for row,t in zip(source,intervals):
            p=evaluate(t)
            direction=evaluate(t+1.25)-evaluate(t-1.25)
            across=direction[:,::-1]*[1.,-1.]/np.linalg.norm(direction,axis=1,keepdims=True)
            samples=p[:,None]+across[:,None]*np.array([-4.,-.68,0.,.68,4.])[None,:,None]
            shift=(round(width*.65)-2662*scale)*.5
            dest=(samples+.5)*scale-.5+[0.,shift]-crop[:2]
            if (not np.isfinite(dest).all() or dest.min()<1. or
                 np.any(dest.max((0,1))>np.subtract(crop[2:],crop[:2])-2.)):
                raise ValueError('Clipped projection')
            row.append(dest)
    return {k:np.array(seq,'f') for k,seq in zip(['root','stalk','end'],source)}


def response(q):
    # Same-pixel difference to the bare eyelid reduces bias due to changing lid brightness.
    center=q[:,:,1:4].max(axis=2)
    flank=.5*(q[:,:,0]+q[:,:,4])
    contrast=np.maximum(0.,center-flank)
    peak=np.maximum(0.,np.diff(center,axis=1)[:,2:18]).max(axis=1)
    return contrast,peak


def stats(base,trial,surround,outside):
    summary=dict(surround=float(surround),outside=float(outside))
    for patch in ['root','stalk','end']:
        ref,h=response(base[patch])
        new,k=response(trial[patch])
        if patch=='root':
            ref,new=ref[:,9:],new[:,9:]
        active=(ref.mean(axis=1)>.65)
        if patch=='root':
            active&=(h>1.25)
        if active.sum()<27 or not np.isfinite([ref,new]).all():
            raise ValueError('Insufficient visible '+patch+' passages '+str(active.sum()))
        summary['n_'+patch]=int(active.sum())
        summary[patch]=float(new[active].mean()/ref[active].mean())
        if patch=='root':
            for name,p in [('top',.8),('fall',.97)]:
                summary[name]=float(np.quantile(k[active],p)/np.quantile(h[active],p))
                summary['before_'+name]=float(np.quantile(h[active],p))
    return summary


def compare(raw,control,trial,config):
    import cv2 as cv
    from .common import CONFIG
    if control.shape!=trial.shape or trial.shape!=raw.shape or trial.ndim!=3:
        raise ValueError('Changed macro image area')
    n=CONFIG['groom']['lash_upper']
    doc=read(PAGE/'atlas.json')
    p=ROOT/doc['geometry']
    if digest(p)!=doc['plan']['contacts']:
        raise ValueError('Changed strand geometry')
    with np.load(p) as z:
        grid=coordinates(z['xy'][:n],z['index'][:n],config['width'],config['crop'])
        root=grid['root'][:,9,2]
        marks=np.ones(control.shape[:2],'u1')
        exits=z['exit_xy'][:n+CONFIG['groom']['lash_lower']]
        width=config['width']
        scale=width/4096.
        for u,v in np.rint((exits+.5)*scale-.5+[0.,.5*(round(.65*width)-2662*scale)]-
                             config['crop'][:2]).astype(int):
            if not 0<=u<marks.shape[1] or not 0<=v<marks.shape[0]:
                raise ValueError('Partial sensor')
            marks[v,u]=0
        if len(root)!=n:
            raise ValueError('Truncated lash set')
    distance=cv.distanceTransform(marks,cv.DIST_L2,5)/scale
    diff=cv.absdiff(control,trial)
    surround=255.*diff[distance<8.].mean()
    outside=255.*diff[distance>73.].mean()
    def readings(frame):
        contrast=cv.cvtColor(raw-frame,cv.COLOR_RGB2GRAY)*255.
        def extract(a):
            coords=a.reshape(a.shape[0],-1,2)
            return cv.remap(contrast,coords,None,cv.INTER_LINEAR).reshape(a.shape[:3])
        return {k:extract(g) for k,g in grid.items()}
    return stats(readings(control),readings(trial),surround,outside)


def round_check(stage,keys):
    import cv2 as cv
    from .iris_flash import rgb16
    cv.setNumThreads(2)
    frames=shots(stage,keys)
    load=lambda name:rgb16(ROOT/frames[name]['frame'])
    base,raw=load('control'),load('bare')
    summary={}
    for k in keys:
        sample=load(k)
        test=compare(raw,base,sample,OPT[stage])
        quality=safe(test)
        record=dict(settings=OPT[stage],metric=test,tests=quality,source=digest(PAGE/(stage+'-frames.json')),
            workers=[digest(__file__),digest(ROOT/'scripts/probe_follicle_finish.py')],treatment=OPT['profiles'][k])
        write((ROOT/frames[k]['frame']).with_name('rating.json'),record)
        print(stage,k,[round(test[z],3) for z in ('top','root','stalk','end','surround','outside')],
              quality['approved'],[key for key,val in quality['gates'].items() if not val],flush=True)
        summary[k]=record
    accepted=sorted([k for k,v in summary.items() if v['tests']['approved']],
           key=lambda key:summary[key]['tests']['cost'])
    report=dict(accepted=accepted,summary=summary,frames=frames)
    write(PAGE/(stage+'.json'),report)
    return report


def study():
    candidates=list(OPT['profiles'])[2:]
    pilot=round_check('pilot',candidates)
    chosen=pilot['accepted'][:OPT['confirm']]
    decision=dict(pilot=digest(PAGE/'pilot.json'),held=None,winner=None)
    if chosen:
        held=round_check('held',chosen)
        for k in ['control','bare',*chosen]:
            if held['frames'][k]['asset']!=pilot['frames'][k]['asset']:
                raise ValueError('Different physiology between exposure pairs')
        def cost(k):
            return sum(w*m['summary'][k]['tests']['cost'] for w,m in zip([.25,.75],[pilot,held]))
        decision.update(held=digest(PAGE/'held.json'),winner=min(held['accepted'],key=cost,default=None))
    write(PAGE/'decision.json',decision)
    print('Root contact decision',decision,flush=True)
    return decision


if __name__=='__main__':
    study()
