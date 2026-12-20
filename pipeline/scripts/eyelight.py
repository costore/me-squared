"""Re-estimate intensity of independently measured eyelights, the ambient return and room peaks."""
import os
import numpy as np
from .common import CP,ROOT,read,digest


def solve(fixed,basis,goal,group,cfg):
    from scipy.optimize import least_squares
    fixed=np.asarray(fixed,dtype='d')
    basis=np.asarray(basis,dtype='d')
    goal=np.asarray(goal,dtype='d')
    group=np.asarray(group)
    prior=np.asarray(cfg['prior'])
    assert basis.shape==(len(fixed),len(prior))
    active=[np.where(group==i)[0] for i in np.unique(group)]
    weight=np.ones(len(fixed))
    for ids in active:
        weight[ids]=np.sqrt(len(fixed)/(len(active)*len(ids)))
    # Square-root radiance stabilizes noise at the dark pupil. Use a robust
    # residual and regional statistics to limit spurious specular spikes.
    root=np.sqrt(.002+np.maximum(goal,.0))
    def summaries(x):
        values=[]
        for ids in active:
            s=x[ids]
            values.extend(np.percentile(s,[15.,48.,82.,96.]))
        return np.array(values)
    terms=summaries(root)
    def residual(params):
        estimate=np.sqrt(.002+np.maximum(fixed+basis@params,0.))
        regularization=(params-prior)*np.asarray(cfg['weight'])
        features=summaries(estimate)-terms
        norm=np.sqrt(len(active)*4)
        pixels=weight*(estimate-root)*10./np.sqrt(len(fixed))
        return np.r_[pixels,features*5.8/norm,regularization*.22]
    result=least_squares(residual,prior,bounds=(cfg['minimum'],cfg['maximum']),max_nfev=cfg['iterations'],
                        loss='soft_l1',f_scale=.013,ftol=1.e-7)
    change=lambda x: float(np.mean(np.sqrt(1.+(residual(x)/.013)**2)-1.))
    return result.x,dict(cost_before=change(prior),cost_after=change(result.x),returns=len(goal),
                nfev=result.nfev,groups=[len(g) for g in active],status=int(result.status))


def transfer(source,folder,view,opt,cfg):
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
    import cv2 as cv
    from .runtime import blender
    from .regions import linear
    from .glints import patches
    path=folder/'response'
    complete=path/'complete.json'
    if not complete.is_file():
        blender('ocular-response','probe_glints',path,file=source/'portrait.blend',log=folder/'probe.log')
    proof=read(complete)
    if proof['parent']!=digest(source/'portrait.blend'):
        raise ValueError('Mismatched optical transfers')
    masks=patches(view)
    tags=np.zeros(view['rgb'].shape[:2],dtype='uint8')
    for j,regions in enumerate(masks.values()):
        for k,item in enumerate(regions.values()):
            tags[item]=j*3+k+1
    rows,cols=np.where(tags>0)
    slices=(slice(max(0,rows.min()-12),rows.max()+13),slice(max(0,cols.min()-12),cols.max()+13))
    tags=tags[slices]
    region=tags>0
    def sample(im,blur):
        return cv.GaussianBlur(im,(0,0),blur)[region]
    def channel(path):
        data=cv.imread(str(path),-1)
        if data is None:
            raise ValueError('Missing optical transfer '+str(path))
        if data.shape[:2]!=view['rgb'].shape[:2]:
            data=cv.resize(data,view['rgb'].shape[1::-1],interpolation=cv.INTER_LINEAR)
        return sample(cv.cvtColor(data[slices],cv.COLOR_BGR2GRAY),1.28)
    fixed=channel(path/'base.exr')
    keys=['room','studio']+['soft%d'%j for j in range(len(opt['illuminants']))]
    basis=np.stack([channel(path/(k+'.exr')) for k in keys],1)
    raw=cv.cvtColor(view['rgb'][slices].astype('f')/255.,cv.COLOR_RGB2GRAY)
    iq=cfg['camera']
    goal=sample(linear(np.maximum(raw,.003)**iq['gamma'])/2.**iq['exposure'],.96)
    gains,record=solve(fixed,basis,goal,tags[region],opt['fit'])
    info={}
    for i in np.unique(tags[region]):
        group=tags[region]==i
        info[str(i)]=dict(observed=goal[group].mean(),base=fixed[group].mean(),
             gains=basis[group].mean(0),corrected=np.mean(fixed[group]+basis[group]@gains))
    return gains,dict(**record,groups_report=info,parameters=keys,exposures=gains)


def proposal(parent,folder,cfg,view):
    """Fit the HDR reflection, smooth hemispherical return and four elliptical eyelights from the measured Cycles transfer matrix."""
    from .feedback import WORK
    opt=read(ROOT/'configs/eyelight.json')
    source=WORK/'p43_incident'
    known=read(source/'params.json')
    gains,data=transfer(source,folder,view,opt,known)
    cfg.update(optical_scene=known['optical_scene'],eyes=known['eyes'],quality=opt['samples'])
    hdri=cfg['optical_scene']['hdri']
    hdri['strength']*=gains[0]
    hdri['return']=gains[1]
    lamps=opt['illuminants']
    for idx,lamp in enumerate(lamps):
        lamp[3]*=gains[idx+2]
    cfg['eyes']['lights']=lamps
    cfg['optical_scene']['elliptic']=True
    return dict(transfer=data,source=source.name,environment=hdri,lamps=lamps)


def criterion(parent,folder,before,after):
    from .room import criterion as scores
    ok,info=scores(parent,folder,before,after)
    old,new=info['errors']
    baseline=read(CP/'feedback/p43_incident/metrics.json')
    data=read(folder/'changes.json')['updates']['transfer']
    report=(before['regions']['eyes'],baseline['regions']['eyes'],after['regions']['eyes'])
    info['color_triplet']=[x['delta_e76'] for x in report]
    improved=info['color_triplet'][-1]<info['color_triplet'][1] and data['cost_after']<=data['cost_before']
    return ok or (improved and new<old+.86 and info['eye_delta_e_change']<.32),info
