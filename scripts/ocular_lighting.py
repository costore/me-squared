"""Recover narrow light sources reflected in a dielectric lens pair.

A spectral fit to real EXR exposures is followed by sparse finite emitters.
The geometry and material are verified independently in the path tracer.
"""
import copy
import numpy as np
from . import specular_fit as sf,wet_reflections as wet
import cv2 as cv
from .feedback import WORK,load_rgb
from .common import CP,ROOT,read,write,digest
from .transport import LUMA

OPT=read(ROOT/'configs/ocular-lighting.json')


def rays(path,w):
    sites=path[:,2:4].astype('i')
    use=w[sites[:,1],sites[:,0]]>.002
    xy=sites[use]
    unique,rows=np.unique(xy,axis=0,return_inverse=True)
    args=path[use]
    return dict(x=unique[:,0],y=unique[:,1],rows=rows.ravel(),xy=xy,p=args[:,4:7].astype('d'),
            d=args[:,7:10].astype('d'),k=args[:,1].astype('i'),which=args[:,0].astype('i'),
            cosine=args[:,-1].astype('d'))


def sparsify(A,target,w,n,tol):
    return wet.pursue(A,target@LUMA,w,n,tol)


def calibrate(A,target,w,limit):
    from scipy.optimize import nnls
    offset=np.sqrt(w)
    matrix=A*offset[:,None]
    penalty=max(1.e-10,np.mean(np.sum(matrix*matrix,axis=0))*.0013)
    matrix=np.vstack([matrix,np.sqrt(penalty)*np.eye(A.shape[1])])
    def solve(y):
        coeff,_=nnls(matrix,np.r_[offset*y,np.zeros(A.shape[1])])
        return np.clip(coeff,0.,limit)
    rgb=np.stack([solve(y) for y in target.T],axis=1)
    return np.maximum(rgb,.27*rgb.max(1,keepdims=True))


def pack(cards,powers):
    result=[]
    for cand,v in zip(cards,powers,strict=True):
        level=float(np.max(v))
        if level>.009:
            result.append(dict(cand,color=np.maximum(v/level,.27).tolist(),radiance=level))
    return result


def pick(scores):
    valid=[k for k,v in enumerate(scores[1:],1) if wet.guarded(scores[0],v)]
    def rank(k):
        e=scores[k]
        return e['held']+.49*e['loss']+2.53*e['light']+.18*e['tint']
    return min(valid,key=rank) if valid else 0


def narrow(view,current,folder,material,opt=OPT):
    """Set angular support from photographed ridges. One source can illuminate both eyes."""
    from scipy.spatial import cKDTree
    from .practicals import to_linear
    settings=dict(wet.OPT,**opt['seeds'])
    regions=wet.masks(view)
    w=(np.amax(regions['broad'],axis=0)*.41+2.8*np.amax(regions['cores'],axis=0))*(~regions['held'])
    px=regions['px']
    frame=view['rgb'].astype('f')/255.
    peak=wet.supported_peak(frame@LUMA,current@LUMA,w,px)
    trace=rays(np.load(folder/'specular.npy'),w)
    x,y=trace['x'],trace['y']
    xy,p,d,k,eye,rows,cos=[trace[m] for m in ('xy','p','d','k','which','rows','cosine')]
    model=read(folder/'bank.json')['camera']
    def physical(image):
        flux=to_linear(image,model['gamma'],model['exposure'])
        return flux[y,x]
    # Sparse reflected colour with a robust dark-signal floor.
    delta=physical(frame)-physical(current)
    pwr=np.maximum(.0,.85*delta+.15*peak[y,x,None]*.38)
    mask=w[y,x]
    basis=[]
    pool=[]
    max_size=.104
    end=p+d*settings['distance']
    tree=cKDTree(end)
    for card in wet.seeds(peak,xy,p,d,k,eye,w,settings):
        if card['interface']==2 and card['size'][1]>max_size:
            continue
        radius=.62*np.hypot(*card['size'])+.058
        ii=np.asarray(tree.query_ball_point(card['location'],radius),dtype='i')
        f=sf.response(p[ii],d[ii],k[ii],cos[ii],card,material['reflection'])
        field=np.bincount(rows[ii],f,minlength=len(x))
        if (field>.00021).sum()>3:
            pool.append(card)
            basis.append(field.astype('f'))
    if not pool:
        raise wet.Unverified('No angular light support')
    A=np.stack(basis,axis=1)
    chosen=sparsify(A,pwr,mask,opt['maximum_emitters'],opt['minimum_improvement'])
    if not chosen:
        raise wet.Unverified('No independent emitter')
    fit=calibrate(A[:,chosen],pwr,mask,opt['limit'])
    return pack([pool[i] for i in chosen],fit),dict(candidates=len(pool),sites=len(x),paths=len(k),
                fit=fit,selected=chosen,projected=np.mean(np.abs(A[:,chosen]@fit-pwr),axis=0))


def compatible(base,current):
    # Curves and temple geometry are allowed to change, the incident ray
    # geometry, reference camera, coating and sources are not.
    if digest(base/'delta.npy')!=digest(current/'delta.npy') or digest(base/'optics.npz')!=digest(current/'optics.npz'):
        return False
    previous,active=(read(p/'params.json') for p in (base,current))
    if any(previous.get(k)!=active.get(k) for k in ['camera','eyes','glasses','light']):
        return False
    def relevant(cfg):
        a=copy.deepcopy(cfg['optical_scene'])
        a['detailed'].pop('tips',None)
        return a
    return relevant(previous)==relevant(active)


def carry(cfg,step):
    if not step['used'].get('panels'):
        raise ValueError('No illuminated surfaces')
    material=step['surface']
    surface=sf.grid(material['reflection'],material['tint'],material['roughness'])
    if surface['roughness']!=step['used']['roughness']:
        raise ValueError('Inconsistent coating')
    cfg['glasses']['reflectance']=surface['reflection']
    optical=cfg['optical_scene']
    optical['reflectance']=surface['reflection']
    optical['detailed']['window']=step['used']
    optical['detailed'].setdefault('optics',{})['coating']=surface
    for name,factor in step['tissue'].items():
        if name not in wet.TISSUES:
            raise ValueError('Unexpected ocular surface')
        optical['color_gain'][name]=(np.asarray(optical['color_gain'][name])*factor).tolist()


def bracket(window,lights,tissue,cfg,trials):
    native=cfg['glasses']['reflectance']
    plans=[None]
    for reflection,spread,amount,sclera,iris in trials:
        panel=copy.deepcopy(window)
        rough=window['roughness']*spread
        surface=sf.grid(reflection,[.8,.89,1.],rough)
        if native!=reflection:
            for card in panel['panels']:
                if card['interface']!=2:
                    card['radiance']*=native/reflection
        if amount>0.:
            panel['panels']+=[dict(c,radiance=min(45.,c['radiance']*amount)) for c in lights]
        panel['roughness']=rough
        scales={}
        for key,value in tissue.items():
            factor,lo=(sclera,.76) if key.startswith('Sclera') else (iris,.79)
            scales[key]=np.clip(np.array(value)*factor,lo,1.08).tolist()
        plans.append(dict(used=panel,surface=surface,tissue=scales))
    return plans


def neutral(panel,floor):
    # Bright apertures in the reference are only weakly coloured. Avoid
    # narrow artificial primaries in the wet eye.
    if not .27<=floor<=1.:
        raise ValueError('Expected a non-negative white fraction')
    result=copy.deepcopy(panel)
    for card in result['panels']:
        card['color']=np.maximum(floor,np.array(card['color'])).tolist()
    return result


def confidence(scores,baseline):
    return any(wet.guarded(scores[baseline],e) for i,e in enumerate(scores) if i!=baseline)


def study(parent,folder,view,opt=OPT):
    cv.setNumThreads(4)
    base=WORK/read(wet.BASE/'source.json')['source']
    witness=wet.BASE
    if not compatible(base,parent) or not (witness/'capture.json').is_file():
        witness=folder/'transfer'
        wet.acquire(parent,view,witness)
        base=parent
    job=read(witness/'bank.json')
    if job['scene']!=digest(base/'portrait.blend') or read(witness/'capture.json')['plan']!=digest(witness/'bank.json'):
        raise ValueError('Changed calibration')
    obs=wet.region(view)
    data=wet.collect(base,witness,job,obs)
    data['target']=data['target'].astype('d')
    baseline=wet.rating(obs['goal'],data['observed'],obs)
    fits=[baseline]
    options=[None]
    for raw,proof in sf.optimize(data,job,obs,wet.OPT,opt['tests'],opt['iterations']):
        power=wet.physical(raw,job['tissue'])
        img=wet.estimate(data,power)
        e=wet.rating(obs['goal'],img,obs)
        fits.append(e)
        options.append(dict(power=power,proof=proof))
        print('Training',proof['glare'],e,flush=True)
    # No change of material is justified by a protected baseline alone.
    chosen=pick(fits)
    if not chosen:
        write(folder/'inversion.json',dict(fits=fits,predictions=options,selected=0))
        raise wet.Unverified('No independently supported light source')
    solution=options[chosen]
    window,tissue=wet.settings(job,solution['power'])
    material=sf.grid(*opt['frame'])
    current=load_rgb(parent/'matched.png',view['rgb'].shape[1::-1])
    current[obs['box']]=wet.estimate(data,solution['power'])
    lights,support=narrow(view,current,witness,material,opt)
    write(folder/'inversion.json',dict(fits=fits,predictions=options,selected=chosen,extra=lights,data=support,
                                      measured_on=base.name,exposure=digest(witness/'capture.json')))
    cfg=read(parent/'params.json')
    steps=bracket(window,lights,tissue,cfg,opt['bracket'])
    for step in steps[1:]:
        step['used']=neutral(step['used'],opt['minimum_white'])
    return dict(steps=steps,scene=digest(parent/'portrait.blend'),wh=view['rgb'].shape[1::-1],
                box=job['box'],settings=opt,inversion=digest(folder/'inversion.json'))


def screen(parent,folder,view,opt=OPT):
    from .runtime import blender
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'test.json'
    if not path.is_file():
        write(path,study(parent,folder,view,opt))
    job=read(path)
    if (job['scene']!=digest(parent/'portrait.blend') or job['settings']!=opt
           or job['inversion']!=digest(folder/'inversion.json')):
        raise ValueError('Stale optical bracket')
    if not (folder/'status.json').exists():
        blender('Confirm coatings','probe_coatings',folder,file=parent/'portrait.blend',log=folder/'probes.log')
    report=read(folder/'status.json')
    if report['plan']!=digest(path) or len(report['images'])!=len(job['steps']):
        raise ValueError('Inconsistent coating measurements')
    scores=[]
    obs=wet.region(view)
    for i,sha in enumerate(report['images']):
        image=folder/('%02d.png'%i)
        if digest(image)!=sha:
            raise ValueError('Altered Cycles response')
        img=load_rgb(image,job['wh'])[obs['box']]
        scores.append(wet.rating(obs['goal'],img,obs))
    best=pick(scores)
    result=dict(scores=scores,best=best,choice=job['steps'][best],conditions=report)
    write(folder/'screen.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Fit angular emitters through the two spectacle interfaces and cornea. Re-render a bracket of low-reflectance coatings, naturally lit iris and sclera, checking withheld reflections and whole-eye colour."""
    outcome=screen(parent,folder,view)
    if not outcome['best'] or not confidence(outcome['scores'],0):
        raise wet.Unverified('No retained improvement on the isolated pair of eyes')
    carry(cfg,outcome['choice'])
    cfg['quality']=OPT['samples']
    return dict(selected=outcome['best'],control=outcome['scores'][0],
           prediction=outcome['scores'][outcome['best']],measured=outcome['conditions'],
           fitted=outcome['choice'],scope='Off-camera emitters belong to the reference rig. Inferred glazing, no measured prescription.')


def criterion(parent,folder,before,after):
    valid,detail=wet.criterion(parent,folder,before,after)
    outcome=read(folder/'screen.json')
    pair=outcome['scores']
    return valid and wet.guarded(pair[0],pair[outcome['best']]),detail


if __name__=='__main__':
    import sys
    from .surface_pass import search
    parent=WORK/read(WORK/'brow_paths.json')['best']
    base=wet.BASE/'source.json'
    missing=(not read(parent/'params.json').get('optical_scene',{}).get('detailed',{}).get('window',{}).get('panels')
            or not base.exists() or read(base).get('skipped',''))
    reason='No local reflection measurements' if missing else ''
    search(sys.modules[__name__],'brow_paths','ocular_lighting','p135_glazing',
           'front bare_front eye bare_eye face left45',reason,errors=(wet.Unverified,))
