"""Estimate profile-specific pigment transfer from the Cycles response at three depths."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import lateral_skin as skin

WORK=CP/'feedback'
OPT={**skin.OPT,**read(ROOT/'configs/skin-gradient.json')}


def estimate(series,amplitudes,opt=OPT):
    scales=np.asarray(amplitudes,dtype='d')
    if scales.shape!=(len(series),) or len(series)<4 or scales[0]!=0. or scales[1:].min()<=0.:
        raise ValueError('Expected controlled skin exposures')
    base=np.asarray(series[0]['raw']['anchor'])
    energy=np.array([r['raw']['energy'] for r in series])
    if energy.shape!=(len(series),3,4) or not np.isfinite(energy).all() or np.min(base)<.00001:
        raise ValueError('Invalid skin response')
    # An independent random phase has vanishing expected cross-term, so
    # observed variances add approximately. Estimate each component robustly.
    observed=np.square(energy/base)
    power=np.median((observed[1:]-observed[0])/scales[1:,None,None]**2,axis=0)
    response=np.maximum(opt['floor'],power)
    w=np.asarray(opt['weights'])
    a=np.sum(w*response**2,axis=1)
    b=np.sum(w*response*(opt['aim']**2-observed[0]),axis=1)
    amount=np.clip(b/a,opt['low']**2,opt['max']**2)
    gain=np.sqrt(amount)
    return dict(gain=gain,power=power,start=np.sqrt(observed[0]),
            predicted=np.sqrt(observed[0]+amount[:,None]*response))


def envelope(points,weight,values,opt=OPT):
    from scipy.interpolate import PchipInterpolator
    if len(values)!=2 or {r['sign'] for r in values}!={1,-1}:
        raise ValueError('Two independent shoulder fits required')
    effect=np.zeros_like(weight)
    for fit in values:
        use=points[:,0]*fit['sign']>0
        z=points[use,2]
        centres=opt['centres']
        ramp=PchipInterpolator([centres[0]-8.,*centres,centres[2]+8.],
                      np.pad(fit['gain'],(1,1),mode='edge'))
        effect[use]=ramp(np.clip(z,centres[0]-8.,centres[2]+8.))
    return weight*np.clip(effect,0.,opt['max'])


def pilot(src,lab,view,opt=OPT):
    """Read only the two training exposures. Confirmation seeds and angles are held out."""
    if read(WORK/'lateral_skin.json')['best']!=src.name:
        raise skin.Weak('A previous texture treatment was accepted')
    from .optical_series import check
    from .common import TEX
    mats=skin.materials(src)
    shader=digest(src/'portrait.blend')
    args=dict(geom=digest(src/'delta.npy'),maps={k:digest(p) for k,p in mats.items()},
        observation=digest(TEX/'observation.png'),version=src.name,settings=skin.OPT)
    roots=sorted((WORK/'rejected/p205_cheek').glob('*/spectrum/'+src.name),reverse=True)
    for data in [*roots,lab/'calibration']:
        file=data/'field.json'
        if data==lab/'calibration':
            for p in skin.controls(src,data,view):
                skin.inspect(data,p)
        if not file.is_file() or read(file)['input']!=args or read(file)['sha']!=digest(data/'field.npz'):
            continue
        fit=[]
        for camera in skin.OPT['probe']['cameras']:
            folder=data/'profile'/camera
            if (folder/'cpu/bands.json').is_file():
                folder=folder/'cpu'
            doc=folder/'bands.json'
            if not doc.exists():
                break
            measurements=read(doc)
            plan=read(folder/'plan.json')
            if (measurements['input']!=digest(folder/'series.json') or plan['model']!=shader or
                       plan['trials']!=measurements['settings'] or plan['sha']!=read(file)['sha']
                       or not check(folder,read(folder/'series.json'))):
                break
            controls=np.array([t['setting'] for t in measurements['settings']])
            effective=np.sqrt(np.square(controls)@opt['scale_mix'])
            record=estimate(measurements['measures'],effective,opt)
            fit.append(dict(record,source=digest(doc),sign=-1 if camera.startswith('right') else 1,
                        camera=camera,settings=controls,exposures=measurements['measures']))
        if len(fit)==2:
            return fit,data
    raise skin.Weak('Material calibration unavailable')


def adapt(src,lab,view,opt=OPT):
    from .build_data import maps_for_surface
    from .generate_textures import png
    import cv2 as cv
    file=lab/'field.json'
    dest=lab/'field.npz'
    sig=dict(source=src.name,render=digest(src/'portrait.blend'),settings=opt)
    if file.is_file():
        return skin.checked(read(file),dest,sig)
    lab.mkdir(exist_ok=True,parents=True)
    fit,where=pilot(src,lab,view,opt)
    data=read(where/'field.json')
    print('Lateral estimated ratios',[np.round(r['gain'],4) for r in fit],flush=True)
    cv.setNumThreads(5)
    pos,valid,*_=maps_for_surface(src)
    with np.load(where/'field.npz') as z:
        fields=dict(z)
    ids=fields['index']
    if not valid.ravel()[ids].all():
        raise ValueError('Lateral treatment crosses an atlas boundary')
    positions=pos.reshape(-1,3)[ids]
    del pos
    # Gently mix the spatial response with the best previous amplitude
    # at the back edge, where the hair masks give a noisier signal.
    local=envelope(positions,fields['w'],fit,opt)
    mix=opt['shoulder_mix']*np.clip((65.-positions[:,2])/31.,0.,1.)
    fields['w']=local*(1.-mix)+.69*fields['w']*mix
    support=envelope(fields['p'],fields['coverage'],fit,opt)
    mix=opt['shoulder_mix']*np.clip((65.-fields['p'][:,2])/31.,0.,1.)
    fields['coverage']=support*(1.-mix)+.69*fields['coverage']*mix
    if not np.isfinite(fields['w']).all():
        raise ValueError('Nonfinite skin gradient')
    tmp=dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**fields)
    tmp.replace(dest)
    mask=np.zeros_like(valid,dtype='f')
    mask.ravel()[ids]=fields['w']
    png(lab/'inferred.png',mask,16)
    write(file,dict(input=sig,source=data,estimated=fit,sha=digest(dest),name=dest.relative_to(CP).as_posix(),
             active=len(ids),centre_area=float(fields['w'].sum()),mask=digest(lab/'inferred.png')))
    return read(file)


def prepare(src,lab,view,opt=OPT):
    import cv2 as cv
    from .pigment_delta import export
    from .palpebral import map_data
    cv.setNumThreads(4)
    doc=adapt(src,lab,view,opt)
    index=lab/'trials.json'
    sig=dict(field=digest(lab/'field.json'),gains=opt['gains'])
    if index.is_file():
        if read(index)['input']!=sig:
            raise ValueError('Lateral compensation changed')
        return read(index)
    with np.load(CP/doc['name']) as active:
        ids,w,d=active['index'],active['w'],active['delta']
    trials=[dict(folder=(src if not j else lab/f'gain{j}').relative_to(CP).as_posix(),
                  setting=g,channels={},index=j) for j,g in enumerate(opt['gains'])]
    for k,file in skin.materials(src).items():
        old=map_data(file)
        for trial in trials[1:]:
            destination=CP/trial['folder']
            meta=destination/(k+'.json')
            if meta.is_file():
                proof=read(meta)
                if proof['source']!=digest(file) or proof['sha']!=digest(destination/(k+'.png')):
                    raise ValueError('Unregistered lateral skin trial')
            else:
                new=skin.amend(old,k,ids,w,d,trial['setting'],opt)
                proof=export(file.parent,destination,k,new)
                del new
            trial['channels'][k]=proof
        print('Lateral field',k,flush=True)
    write(index,dict(input=sig,trials=trials))
    return read(index)


def controls(src,lab,view,opt=OPT):
    data=prepare(src,lab,view,opt)
    spec=opt['probe']
    return [skin.expose(src,lab,lab/'profile'/name,name,spec,data['trials']) for name in spec['cameras']]


def study(src,lab,view,opt=OPT):
    paths=controls(src,lab,view,opt)
    rows=[skin.inspect(lab,p,opt) for p in paths]
    mode=skin.choose(rows,opt)
    print('Selected spatial attenuation',mode,flush=True)
    result=dict(field=digest(lab/'field.json'),trials=digest(lab/'trials.json'),
           initial=rows,selected=mode,passed=False,checks=[])
    if mode:
        checks=skin.verify(src,lab,mode,opt['confirm'],opt)
        result.update(checks=checks,passed=all(p['passed'] for p in checks))
    write(lab/'review.json',result)
    return read(lab/'review.json')


def proposal(parent,folder,cfg,view):
    """Calibrate lateral material variation independently at the temple, outer cheek and front transition. Check both camera sides at larger resolution with distinct samples before changing any supported texture."""
    from .pigment_delta import adopt
    import shutil
    src=WORK/read(WORK/'temple_light.json')['best']
    lab=folder/'spectrum'/src.name
    if src.name!=parent.name and any(digest(src/k)!=digest(parent/k) for k in ('albedo.png','delta.npy')):
        raise skin.Weak('No matching lateral calibration')
    result=study(src,lab,view)
    if not skin.validate_outcome(result,OPT):
        raise skin.Weak('No spatial field passed four held-out side and three-quarter checks')
    trial=read(lab/'trials.json')['trials'][result['selected']]
    files=skin.materials(parent)
    checks=read(lab/'field.json')
    for k,path in files.items():
        if digest(path)!=checks['source']['input']['maps'][k]:
            raise ValueError('Prior edit changed the material response')
        dst=folder/(k+'.png')
        if not dst.exists() or digest(dst)!=digest(path):
            shutil.copyfile(path,dst)
    proof={k:adopt(folder,parent,k,trial) for k in files}
    cfg['material']['epidermis'].update(map=(folder/'film.png').relative_to(CP).as_posix(),sha=proof['film']['sha'])
    cfg['native']=dict(surface_response=dict(channels=proof,choice=trial['index']))
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(channels=proof,selected=trial['index'],gains=trial['setting'],source=src.name,
        evidence=digest(lab/'review.json'),inferred=digest(lab/'inferred.png'),
        limitation='Random phase relief statistics were taken from the same side of the fitted face. No ear or profile was observed separately.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    log=read(folder/'changes.json')['updates']
    lab=folder/'spectrum'/log['source']
    data=read(lab/'review.json')
    if (digest(lab/'review.json')!=log['evidence'] or not skin.validate_outcome(data,OPT) or
            log['selected']!=data['selected'] or data['field']!=digest(lab/'field.json') or
            data['trials']!=digest(lab/'trials.json') or log['inferred']!=digest(lab/'inferred.png')):
        raise ValueError('Unverified gradient exposure')
    for k,p in skin.materials(folder).items():
        if log['channels'][k]['sha']!=digest(p):
            raise ValueError('Selective material changed')
    regions=['skin','cheek_left','cheek_right','head']
    stats=consistency(parent,folder,before,after,regions)
    g=OPT['gate']
    mae=np.array([[t['regions'][k]['mae_rgb'] for k in regions[:3]] for t in (before,after)])
    ok=(np.all(mae[1]<=mae[0]*g['photo']) and stats['dino'][1]<=stats['dino'][0]*g['dino']
        and np.all(stats['delta_e'][1,:3]<stats['delta_e'][0,:3]+g['skin'])
        and stats['aligned'][1]>=stats['aligned'][0]-g['identity'])
    return bool(ok),dict(photo_mae=mae,profiles=data['checks'],**stats)


def main():
    from .revision import search
    return search('hair_axes','skin_gradient','p207_gradient',proposal,criterion,
                 'front face right45 left45 right90 left90 skin bare_face',errors=(skin.Weak,))


if __name__=='__main__':
    main()
