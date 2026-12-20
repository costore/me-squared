"""Inverse fit of the lens endpieces under a fixed calibrated camera."""
from .common import ROOT,CP,read,write,digest
import numpy as np

OPT=read(ROOT/'configs/endpiece.json')


def smooth(t):
    x=np.clip(t,0.,1.)
    return x*x*(3.-2.*x)


def recess(center,amount,opt=OPT):
    d=np.diff(center,axis=0)
    lengths=np.linalg.norm(d,axis=1)
    arc=np.r_[0.,np.cumsum(lengths)]
    if min(lengths)<.015 or amount>opt['start_taper_mm']*.4 or not 0<=amount<.64:
        raise ValueError('End cap would double back')
    return (1.-smooth(arc/opt['start_taper_mm']))[:,None]*amount*(d[0]/lengths[0])


def bridge(before,opt=OPT):
    if before.shape!=(40,18,3):
        raise ValueError('Uncalibrated bridge')
    return before+recess(before.mean(1),opt['bridge_mm'],opt)[:,None]


def connected(contacts):
    needed={'Eyewire','Temple','Pin','Pivot sleeve'}
    clear={'Inner bevel','Lens'}
    return bool(set(contacts)==(needed|clear) and all(contacts[k]>0 for k in needed)
                and not any(contacts[k] for k in clear))


def transform(a,side,params,opt=OPT):
    """Re-roll the measured oval guide into a filleted bar and smoothly bend the two arms."""
    p=np.array(params,float)
    bounds=np.array(opt['bounds'])
    if (side not in ('R','L') or p.shape!=(8,) or not np.isfinite(p).all()
          or (p<bounds[:,0]).any() or (p>bounds[:,1]).any()):
        raise ValueError('Unsafe endpiece control')
    power,height,right,left,width,bend,_,_=p
    body=a['Hinge']
    if body.shape!=(20,18,3) or a['Temple'].shape!=(90,14,3) or a['Pin'].shape!=(2,14,3):
        raise ValueError('Missing input guides')
    # Extract each frame of the original parallel-transported sweep by
    # Fourier projection. Both handedness and the optical tilt are retained.
    c=body.mean(1)
    z=body-c[:,None]
    theta=np.arange(18)*np.pi/9.
    u=np.sum(np.cos(theta)[None,:,None]*z,axis=1)/9.
    v=np.sum(np.sin(theta)[None,:,None]*z,axis=1)/9.
    if not np.allclose(np.linalg.norm(u,axis=-1),1.34,atol=.05):
        raise ValueError('Inconsistent metal gauge')
    u*=1.+height/1.34
    n=opt['segments']
    theta=np.arange(n)*(2*np.pi/n)
    # A radial parameterization avoids the singular derivative of
    # sign(cos(t)) |cos(t)|^(2/p) at the top, front, bottom and back.
    arc=np.stack([np.cos(theta),np.sin(theta)])
    arc/=np.sum(abs(arc)**power,axis=0)**(1./power)
    radial=arc[0][None,:,None]*u[:,None]+arc[1][None,:,None]*v[:,None]
    axis=1. if side=='R' else -1.
    shift=np.array([axis*width*opt['inset_mm'][side],right if side=='R' else left,0.])
    lens=np.cumsum(np.r_[0.,np.linalg.norm(np.diff(c,axis=0),axis=1)])
    # At the rim retain most of the measured contact surface. Move
    # the terminal, its pivot and the front of the temple as one part.
    path=c+smooth(lens/lens[-1])[:,None]*shift
    path[:,1]+=shift[1]*.87*(1.-smooth(lens/lens[-1]))
    path+=recess(c,opt['socket_adjust_mm'][side],opt)
    tangent=path[-1]-path[-2]
    tangent=tangent/np.linalg.norm(tangent)
    end=path[-1].copy()
    fillet=opt['round_mm']
    path[-1]-=tangent*fillet
    elbow=np.arange(1,5)*np.pi/8.
    tail=path[[-1]]+fillet*np.sin(elbow)[:,None]*tangent
    cap=radial[[-1]]*(1.-fillet/1.36*(1.-np.cos(elbow))[:,None,None])
    result=np.concatenate([path[:,None]+radial,tail[:,None]+cap],axis=0)
    arm=a['Temple'].copy()
    span=np.arange(len(arm))
    near=(1.-smooth(span/25.))[:,None,None]
    mid=(smooth(span/24.)*(1.-smooth((span-34.)/35.)))[:,None,None]
    arm+=near*shift+mid*bend*np.array(opt['bend_mm'][side])
    if (np.linalg.norm(arm[0].mean(0)-end)>.03 or
         np.linalg.norm(a['Pin'].mean((0,1))-c[-3])>.09):
        raise ValueError('Disconnected inherited optical components')
    pin=a['Pin'].copy()+shift
    # Finish the pin nearly flush with both sides of its barrel.
    pin+=(pin-pin.mean((0,1)))*np.array([0.,(height-.047)/1.43,0.])
    return dict(Hinge=result,Temple=arm,Pin=pin)


def partition(width,opt=OPT):
    held=(np.arange(width)-opt['reserve_start'])%opt['reserve_period']<opt['reserve_width']
    return ~held,held


def profile(target,seen,cy,cx,sign,opt=OPT):
    """RGB, vertical slope, and highlights are compared in disjoint profile strips."""
    a,b=[np.asarray(i,float) for i in (target,seen)]
    if (a.ndim!=3 or a.shape[-1]!=3 or a.shape!=b.shape or min(a.shape[:2])<32
          or not all(np.isfinite(v).all() for v in (a,b)) or sign not in (-1,1)):
        raise ValueError('Invalid border exposure')
    row,col=np.indices(a.shape[:2])
    t=(col-cx)*sign
    y=row-cy
    # Emphasize the visible metal, keep the surrounding arm, ear and
    # background as a weaker guard. No horizontal filter may cross a split.
    extent=smooth((t+7.)/9.)*(1.-smooth((t-49.)/7.))
    face=extent*(1.-smooth((abs(y)-8.)/6.))
    guard=extent*(1.-smooth((abs(y)-21.)/8.))
    weight=.035+.78*face+.185*guard
    luma=np.array([.2126,.7152,.0722])
    ref=a@luma
    exp=b@luma
    diff=a-b
    high=lambda v:np.maximum(0.,v-.49)
    delta=np.abs(high(ref)-high(exp))
    edge=np.abs(np.gradient(ref-exp,axis=0))
    rms=np.sqrt(np.mean(diff*diff,2))
    rgb=np.abs(diff).mean(2)
    def area(mask):
        def take(v):
            return float(np.average(v[:,mask],weights=weight[:,mask]))
        items=dict(rgb=take(rgb),slope=take(edge),glint=take(delta),rms=take(rms))
        items['cost']=.57*items['rgb']+.22*items['slope']+.11*items['glint']+.1*items['rms']
        return items
    fit,held=partition(a.shape[1],opt)
    return dict(fit=area(fit),held=area(held),all=area(fit|held))


def avg(values,group):
    if len(values)!=2:
        raise ValueError('Both endpieces required')
    return sum(s[group]['cost'] for s in values)/2.


def choose(rows):
    """Fit with both sides weighted equally, before opening the reserved strips."""
    return min(range(len(rows)),key=lambda i:avg(rows[i],'fit'))


def pass_pair(before,after,opt=OPT):
    return bool(avg(after,'fit')<avg(before,'fit')*(1.-opt['min_fit_gain'])
          and avg(after,'held')<avg(before,'held')*(1.-opt['min_hold_gain'])
          and all(new['all']['cost']<old['all']['cost']*(1.-opt['min_side_gain'])
                  and new['held']['cost']<old['held']['cost']
                  for old,new in zip(before,after,strict=True)))

class NotApplicable(ValueError):
    pass


def design(opt=OPT):
    from scipy.stats import qmc
    bounds=np.array(opt['bounds'])
    low,high=bounds.T
    sobol=qmc.Sobol(len(low),scramble=True,seed=opt['point_grid'])
    sample=sobol.random_base2(opt['design_power'])
    return [dict(params=row) for row in [[],*opt['pilot'],*np.round(low+sample*(high-low),5).tolist()]]


def refine(cases,measurements,opt=OPT):
    """One non-adaptive batch near a kernel ridge predictor of the *fit* cost."""
    from scipy.stats import qmc
    from scipy.spatial.distance import cdist
    lo,hi=np.array(opt['bounds']).T
    train=(np.array([r['params'] for r in cases[1:]])-lo)/(hi-lo)
    y=np.array([avg(m,'fit') for m in measurements[1:]])
    best=train[y.argmin()]
    grid=qmc.Sobol(train.shape[1],scramble=True,seed=opt['point_grid']+1).random_base2(opt['refine_power'])
    bank=np.vstack((grid,np.clip(best+.65*(grid-.5),0.,1.)))
    kern=lambda a,b:np.exp(-.63*cdist(a,b,'sqeuclidean'))
    weights=np.linalg.solve(kern(train,train)+.027*np.eye(len(y)),y-y.mean())
    pred=kern(bank,train)@weights
    distance=cdist(bank,train).min(1)
    items=[cases[0]]
    for i in np.argsort(pred,kind='stable'):
        if distance[i]<.283:
            continue
        items.append(dict(params=(lo+bank[i]*(hi-lo)).round(5).tolist()))
        distance=np.minimum(distance,np.linalg.norm(bank-bank[i],axis=1))
        if len(items)>opt['budget']:
            break
    return items


def readouts(view,path,opt=OPT):
    from .feedback import load_rgb
    shape=view['rgb'].shape
    target=view['rgb'].astype('d')/255.
    frame=load_rgb(path,shape[1::-1])
    rows=[]
    for x,y,u,v,cy,cx,sign in opt['rectangles']:
        a=target[y:v,x:u]
        b=frame[y:v,x:u]
        if b.mean()<.067 or b.max()<.34:
            raise ValueError('Incomplete source region')
        rows.append(profile(a,b,cy-y,cx-x,sign,opt))
    x,y,u,v=opt['bridge_rect']
    return dict(profiles=rows,bridge=float(np.abs(target[y:v,x:u]-frame[y:v,x:u]).mean()))


def expose(src,lab,view,label,cases,run=True,opt=OPT):
    from .runtime import blender
    from .production_batches import on
    from .optical_series import check
    from .pigment_delta import resized
    edge,samples,seed=opt['batches'][label]
    original=list(view['rgb'].shape[1::-1])
    size=[round(edge*v/max(original)) for v in original]
    if view['row']['sha256']!=opt['source'] or original!=[1280,1707]:
        raise NotApplicable('No calibration for these endpieces')
    folder=lab/label
    photo=src/'portrait.blend'
    spec=dict(model=digest(photo),original=original,resolution=size,samples=samples,seed=seed,
              trials=cases,box=resized(opt['exposure_rect'],original,size),calibration=opt,
              worker=digest(ROOT/'scripts/probe_endpiece.py'))
    doc=folder/'plan.json'
    if run and not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Different projection or optical specimens')
    if run and not (folder/'series.json').exists():
        with on('CPU'):
            blender('Measured hardware '+label,'probe_endpiece','study',folder,
                    file=photo,log=folder/'cycles.log')
    rows=read(folder/'series.json')
    if not check(folder,rows):
        raise ValueError('Cannot compare differing rendering backends')
    values=[]
    for i,(trial,row) in enumerate(zip(cases,rows,strict=True)):
        geometry=row['geometry']
        if (geometry['settings']!=trial['params'] or row['view']!='Camera • reference'
              or any(row[k]!=rows[0][k] for k in ['box','gamma','exposure'])
              or row['box']!=spec['box'] or row['device']!='CPU'):
            raise ValueError('Different optical scene')
        if bool(trial['params'])!=(set(geometry['states'])=={'R','L'}):
            raise ValueError('Unverified controls')
        for side in geometry['states'].values():
            bar=side['bridge']
            if (not connected(side['contacts']) or not side['terminal_fixed']
                  or not bar['Eyewire'] or bar['Lens'] or bar['Inner bevel']
                  or side['peak_temple_mm']>2.09):
                raise ValueError('Failed to verify welded connection')
        values.append(readouts(view,folder/f'{i:03d}.png',opt))
    return values,rows

def test_frames(pair,opt=OPT):
    return bool(len(pair)==2 and pass_pair(pair[0]['profiles'],pair[1]['profiles'],opt) and
                pair[1]['bridge']<pair[0]['bridge']+opt['max_bridge_growth'])


def mount_valid(report):
    surfaces=report['surfaces']
    return len(surfaces)==23 and all(not item['crossings'] and item['min_gap_mm']>0.
              and not item['negative_samples'] for item in surfaces.values())


def study(src,lab,view,run=True,opt=OPT):
    first=design(opt)
    screen,original=expose(src,lab,view,'screen',first,run,opt)
    second=refine(first,[m['profiles'] for m in screen],opt)
    refit,adjusted=expose(src,lab,view,'refit',second,run,opt)
    groups=screen+refit[1:]
    i=choose([m['profiles'] for m in groups])
    if not i:
        raise NotApplicable('The original rounded stock was preferred')
    pick=(first+second[1:])[i]
    best=(original+adjusted[1:])[i]['geometry']
    pairs={'training':[screen[0],groups[i]]}
    if adjusted[0]['geometry']!=original[0]['geometry']:
        raise ValueError('Changed reference for the second batch')
    jobs=['screen','refit']
    for k in ['proof','print']:
        shots,data=expose(src,lab,view,k,[first[0],pick],run,opt)
        if data[1]['geometry']!=best or data[0]['geometry']!=original[0]['geometry']:
            raise ValueError('Endpiece geometry changed between study exposures')
        pairs[k]=shots
        jobs.append(k)
    decision=dict(source=digest(src/'portrait.blend'),control=pick,index=i,
             options=len(groups),pairs=pairs,geometry=best,qualified=all(test_frames(m,opt) for m in pairs.values()),
             series={k:digest(lab/k/'series.json') for k in jobs},screen=screen,refit=refit)
    doc=lab/'decision.json'
    if run and not doc.exists():
        write(doc,decision)
    if read(doc)!=decision:
        raise ValueError('Recalibration produced a different selection')
    return decision

def accepted(pair,proof,mount,stats,mae,old_loss,new_loss):
    """Apply the existing optical-protection thresholds and check the full frame."""
    gate=read(ROOT/'configs/wire-finish.json')['final']
    colour=np.asarray(stats['delta_e'])
    errors=np.asarray(mae)
    return bool(proof and mount and test_frames(pair)
          and stats['dino'][1]<=stats['dino'][0]*gate['dino']
          and stats['aligned'][1]>=stats['aligned'][0]-gate['identity']
          and errors.shape==colour.shape==(2,3)
          and np.all(errors[1]<=errors[0]*gate['mae'])
          and np.all(colour[1]<=colour[0]*gate['delta'])
          and new_loss<=old_loss*gate['loss'])


def update(doc):
    info=read(doc)
    return dict(edit=dict(decision=digest(doc),control=info['control']),
          qualified=info['qualified'],index=info['index'],options=info['options'],
          method='Inferred bevel and finish. Seat the two endpieces and bridge outside the lenses. '
                 'Reported clearances apply to this reconstructed model only.')


def proposal(parent,folder,cfg,view):
    """Fit the extruded endpieces, lacquer and temple transition. Check the true displaced head, lens clearance, attachment and held strips. Re-render a native and a 4096-pixel pair before checking the full portrait."""
    lab=folder/'bench'
    doc=lab/'decision.json'
    study(parent,lab,view,run=not doc.exists())
    patch=update(doc)
    cfg['native']=dict(endpiece=patch['edit'])
    return patch


def mechanical(folder):
    root=folder/'hardware'
    progress=root/'distances.json'
    if not progress.exists() or any('min_gap_mm' not in item for item in read(progress)['surfaces'].values()):
        from .postauricular import validate_assembly
        from .production_batches import on
        with on('CPU'):
            validate_assembly(folder,root)
    report=read(root/'distances.json')
    calib=read(root/'check.json')
    faces=read(root/'bvh.json')
    if (calib['scene']!=digest(folder/'portrait.blend')
            or calib['surface']!=digest(CP/calib['bake_dir']/'portrait_sculpt.npy')
            or calib['code']!=digest(ROOT/'scripts/probe_mount.py')
            or faces['inputs']!=digest(root/'check.json') or report['inputs']!=faces['inputs']
            or faces['mesh']!=digest(root/'evaluated.npz') or report['mesh']!=faces['mesh']
            or set(faces['surfaces'])!=set(report['surfaces'])):
        raise ValueError('Different head or optical surfaces')
    if any(not all(row[k]==report['surfaces'][part][k] for k in row)
           for part,row in faces['surfaces'].items()):
        raise ValueError('Inconsistent mounted optical inspection')
    return mount_valid(report),digest(root/'distances.json')


def criterion(parent,folder,before,after):
    import json
    from .analyze_photos import selected
    from .common import _plain
    from .complexion import consistency
    view=selected()[0]
    calibrated=read(folder/'bench/decision.json')
    pair=[readouts(view,p/'matched.png') for p in (parent,folder)]
    regions=['glasses','eyes','head']
    mae=[[d['regions'][k]['mae_rgb'] for k in regions] for d in (before,after)]
    stats=consistency(parent,folder,before,after,regions)
    seated,frame=mechanical(folder)
    ok=accepted(pair,calibrated['qualified'],seated,stats,mae,before['loss'],after['loss'])
    values=dict(pair=pair,qualified=calibrated['qualified'],seated=seated,assembly=frame,
                local=test_frames(pair),mae=mae,**stats)
    return ok,json.loads(json.dumps(values,default=_plain))


def audit(parent,folder):
    from .analyze_photos import selected
    lab=folder/'bench'
    info=study(parent,lab,selected()[0],run=False)
    changes=update(lab/'decision.json')
    if (read(folder/'prepared.json')['statistics']!=info['geometry']
          or read(folder/'changes.json')['updates']!=changes or
          read(folder/'params.json')['native']['endpiece']!=changes['edit']):
        raise ValueError('Inconsistent registered hardware')
    files=read(folder/'post/scores.json')['runs']
    if any(files[area.name]['image_sha256']!=digest(area/'matched.png') for area in (parent,folder)):
        raise ValueError('Photometric measurement no longer covers these portraits')
    for p in ['delta.npy','bindings.npz','optics.npz','albedo.png','pores.png','roughness.png',
              'subsurface.png','specular.png','illumination_mask.png']:
        if digest(folder/p)!=digest(parent/p):
            raise ValueError('Unexpected change to '+p)
    assembly=folder/'hardware'
    if not all((assembly/k).is_file() for k in ('check.json','bvh.json','distances.json','evaluated.npz')):
        raise ValueError('No assembly validation')
    if any('min_gap_mm' not in item for item in read(assembly/'distances.json')['surfaces'].values()):
        raise ValueError('Incomplete assembly measurements')
    return dict(alternative=info['index'],count=info['options'],qualified=info['qualified'])


def stage():
    from .native_selection import build
    return build('canthal_transfer','endpiece',235,'stock',
        'optical_series postauricular probe_mount mount assembly appearance_metrics complexion '
        'pigment_delta wire_finish anchor surface_contact ear_hook',
        ['endpiece','wire-finish','mount','anchor'],criterion,audit)


def main():
    from .native_pass import perform
    return perform('canthal_transfer','endpiece','p235_stock',proposal,criterion,
                   'front face left45 right45 left90 right90 eye',NotApplicable)


if __name__=='__main__':
    main()
