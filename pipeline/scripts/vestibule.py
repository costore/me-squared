"""Audit both nasal openings in the original camera and under the independent studio rig."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import nose_tissue as n

OPT=read(ROOT/'configs/vestibule.json')
TISSUE=dict(n.OPT,**read(ROOT/'configs/inner-rim.json'))


class Unresolved(ValueError):
    pass


def confirm_capture(plans):
    if (len(plans)!=4 or len(set(p['seed'] for p in plans))!=4
           or len(set(p['model'] for p in plans))!=1
           or any(q['resolution']!=plans[0]['resolution'] for q in plans[1:3])
           or max(plans[3]['resolution'])<4096):
        raise ValueError('Mixed sources or wrong exposure sequence')


def stable(a,b,opt=OPT):
    import cv2 as cv
    if (not np.isfinite(a).all() or not np.isfinite(b).all() or a.ndim!=3
            or a.shape!=b.shape or a.shape[2]!=3 or min(a.shape[:2])<108):
        raise ValueError('Invalid nasal rig sample')
    m=opt['proof']
    lab=lambda t:cv.cvtColor(np.clip(t,0.,1.).astype('f'),cv.COLOR_RGB2LAB)
    distance=np.linalg.norm(lab(a)-lab(b),axis=-1)
    y,x=np.indices(a.shape[:2])
    edge=(abs(x/a.shape[1]-.5)>.43)|(abs(y/a.shape[0]-.5)>.45)
    hot=lambda v:(v[:,:,0]>.84)&(v[:,:,0]-v[:,:,1]>.5)
    values=dict(mean=float(distance.mean()),rim=float(distance[edge].mean()),
             p99=float(np.percentile(distance,99)),saturation=float((hot(b)&~hot(a)).mean()),
             response=float((distance>1.25).mean()))
    ok=all(values[k]<m[k] for k in ('mean','rim','p99','saturation')) and values['response']>m['response']
    return dict(values,passed=ok)


def protect(a,b,opt=OPT):
    gate=opt['delivery']
    return bool(b['identity_cosine'] is not None and b['identity_cosine']>=a['identity_cosine']-gate['identity']
        and b['render_landmarks']['mean_px']<=a['render_landmarks']['mean_px']+gate['landmarks']
        and b['regions']['nose']['delta_e76']<=a['regions']['nose']['delta_e76']-gate['nose']
        and all(b['regions'][k]['delta_e76']<=a['regions'][k]['delta_e76']+gate[k] for k in ['skin','lips']))


def lighting(src,lab,choice,run=False,opt=OPT):
    from .runtime import blender
    from .production_batches import on
    from .feedback import load_rgb
    job=lab/'low_angles'
    model=src/'portrait.blend'
    spec=dict(source=digest(model),parent=src.name,trial=choice,optics=opt['optics'],
              method=digest(ROOT/'scripts/probe_vestibule.py'),style=digest(ROOT/'configs/studio.json'))
    doc=job/'plan.json'
    if run and not doc.exists():
        write(doc,spec)
    if read(doc)!=spec:
        raise ValueError('Changed camera or material since the studio test')
    series=job/'series.json'
    if run and not series.exists():
        with on('CPU'):
            blender('Lower-angle tissue study','probe_vestibule','rig',job,file=model,log=job/'cycles.log')
    rows=read(series)
    optics=opt['optics']
    angles=optics['azimuth']
    if len(angles)<3 or min(angles)>=0. or max(angles)<=0. or len(rows)!=2*len(angles):
        raise ValueError('Missing nasal exposures')
    proof=[]
    for i,angle in enumerate(angles):
        states=[]
        pair=(rows[i],rows[len(angles)+i])
        for j,item in enumerate(pair):
            image=job/f'{i:02d}_{j}.png'
            if (read(image.with_suffix('.json'))!=item or item['version']!=j or item['plan']!=digest(doc) or
                 item['image']!=digest(image) or item['seed']!=optics['seed']+i or item['angle']!=angle or
                 any(item[k]!=pair[0][k] for k in ('camera','lens','focus','aperture','world','device'))):
                raise ValueError('Altered paired studio exposure')
            frame=load_rgb(image)
            if list(frame.shape[1::-1])!=optics['size']:
                raise ValueError('Wrong camera proof resolution')
            states.append(frame)
        proof.append(dict(stable(*states,opt),angle=angle))
    summary=dict(source=digest(series),pairs=proof,passed=all(v['passed'] for v in proof))
    print('Nasal studio',summary,flush=True)
    final=lab/'studio.json'
    if run and not final.exists():
        write(final,summary)
    if summary!=read(final):
        raise ValueError('Invalid low-angle review')
    return summary


def evidence(parent,lab,view,opt=TISSUE):
    from .feedback import load_rgb
    from .optical_series import check
    decision=read(lab/'decision.json')
    source=digest(parent/'portrait.blend')
    if not decision['qualified'] or decision['source']!=source or decision['estimate']!=digest(lab/'inversion.json'):
        raise ValueError('Nasal response not verified on this portrait')
    (a,b,c,d),masks,h,px=n.footprint(view)
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    plans=[]
    origin=None
    expected=None
    improvements={}
    for stage in ('calibration','screen','verification','large'):
        name='inversion' if stage=='calibration' else stage
        record=lab/(name+'.json')
        report=read(record)
        folder=lab/report['location']
        spec=read(folder/'plan.json')
        series=read(folder/'series.json')
        if (spec['model']!=source or report['sha']!=digest(folder/'series.json')
               or not check(folder,series) or spec['seed']!=opt[stage]['seed']
               or spec['samples']!=opt[stage]['samples']):
            raise ValueError('Different nasal calibration settings')
        plans.append(spec)
        if origin is None:
            origin=series[0]
        if any(origin[key]!=series[0][key] for key in ['position','lens']):
            raise ValueError('Changed camera in the tissue series')
        for item,entry in zip(spec['trials'],series,strict=True):
            ref=item['channels']
            if (entry['geometry']['channels']!=ref or entry['geometry']['bare']
                    or entry['geometry']['hide_brows']):
                raise ValueError('Different material or visibility in nasal exposure')
            for key,hashes in ref.items():
                if (digest(CP/item['folder']/(key+'.png'))!=hashes['sha']
                       or digest(parent/(key+'.png'))!=hashes['source']):
                    raise ValueError('Different material on disk')
        seq=np.stack([load_rgb(folder/f'{i:03d}.png',spec.get('native',spec['resolution']))[b:d,a:c]
                    for i in range(len(series))])
        if name=='inversion':
            if len(seq)!=6 or report['parameters']!=opt or report['source']!=source:
                raise ValueError('Incomplete response calibration')
            estimates=[n.estimate(goal,seq[0],seq[1:]-seq[0],(~h)*(
                    f['delta']+f['rim']*.48+f['wide']*.105),opt)[0] for f in masks]
            if not np.allclose(estimates,report['controls'],rtol=1.e-5,atol=1.e-6):
                raise ValueError('Tissue fit no longer reproducible')
            grid=n.recipes(np.array(report['controls']),opt)
            continue
        scores=[n.score(goal,x,masks,h,px) for x in seq]
        i=n.choose(scores)
        controls=grid if stage=='screen' else grid[[0,decision['choice']]]
        winner=spec['trials'][i]
        if (digest(record)!=decision[stage] or not report['accepted'] or report['index']!=i or not i
            or not n.better(scores[0],scores[i],opt) or not np.array_equal(report['controls'],controls)
            or winner['channels']!=decision['treatment']['channels']
            or any(abs(t[k]-u[k])>1.e-6 for x,y in zip(scores,report['scores'],strict=True)
                   for side in ('fit','held') for t,u in zip(x[side],y[side],strict=True) for k in t)):
            raise ValueError('Different held-light decision')
        if stage=='screen' and (decision['choice']!=i or decision['treatment']['folder']!=winner['folder']):
            raise ValueError('Different branch of the nasal experiment')
        improvements[stage]=[[p['delta'] for p in scores[j]['held']] for j in (0,i)]
    confirm_capture(plans)
    return improvements


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    view=selected()[0]
    (a,b,c,d),m,h,px=n.footprint(view)
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    rows=[n.score(goal,load_rgb(path/'matched.png')[b:d,a:c],m,h,px) for path in (parent,folder)]
    passed=protect(before,after) and n.better(*rows,TISSUE)
    return passed,dict(camera_local=rows,promoted=passed)


def proposal(parent,folder,cfg,view):
    """Separate the optically shaded part of the nasal vestibule from the exposed alar rim. Fit a bounded bilateral colour and scattering response with no changes to the silhouette or aperture geometry."""
    from .pigment_delta import adopt
    from .production_batches import on
    lab=folder/'bench'
    if not (lab/'decision.json').exists():
        with on('CPU'):
            n.study(parent,lab,view,TISSUE)
    result=read(lab/'decision.json')
    if not result['qualified']:
        raise Unresolved('No improvement in both nostrils at both resolutions')
    proof=evidence(parent,lab,view)
    winner=result['treatment']
    studio=lighting(parent,lab,winner,True)
    if not studio['passed']:
        raise Unresolved('Low-angle relighting did not confirm the tissue response')
    changes={k:adopt(folder,parent,k,winner) for k in winner['channels']}
    choice=dict(channels=winner['channels'],decision=digest(lab/'decision.json'),
                lighting=digest(lab/'studio.json'),index=result['choice'])
    cfg['native']=dict(vestibule=choice)
    return dict(edit=choice,maps=changes,observations=proof,studio=studio)


def audit(parent,folder):
    from .analyze_photos import selected
    lab=folder/'bench'
    spec=read(folder/'params.json')['native']['vestibule']
    updates=read(folder/'changes.json')['updates']
    decision=read(lab/'decision.json')
    if (digest(parent/'delta.npy')!=digest(folder/'delta.npy')
            or read(folder/'prepared.json')['statistics']!=spec or spec!=updates['edit']
            or digest(lab/'studio.json')!=spec['lighting'] or digest(lab/'decision.json')!=spec['decision']
            or spec['channels']!=decision['treatment']['channels'] or spec['index']!=decision['choice']):
        raise ValueError('Changed calibrated surface or appearance')
    for key,doc in spec['channels'].items():
        if digest(folder/(key+'.png'))!=doc['sha'] or digest(parent/(key+'.png'))!=doc['source']:
            raise ValueError('Unexpected material for the vestibule')
    check=evidence(parent,lab,selected()[0])
    relit=lighting(parent,lab,decision['treatment'])
    if check!=updates['observations'] or relit!=updates['studio'] or not relit['passed']:
        raise ValueError('Mismatched visual confirmation')
    return dict(pigmentation=check,angles=[v['angle'] for v in relit['pairs']])


def stage():
    from .native_selection import build
    return build('secondary_fibres','vestibule',220,'vestibule',
            'nose_tissue probe_pigment_delta pigment_delta palpebral surface_atlas labial_light '
            'probe_relay optical_series studio build_skin_material mesh_audit raster exposure_cache',
            ['vestibule','nose-tissue','inner-rim','studio'],criterion,audit)


def main():
    from .native_pass import perform
    return perform('secondary_fibres','vestibule','p220_vestibule',proposal,criterion,
                   'front left45 right45 left90 right90 face eye',Unresolved)


if __name__=='__main__':
    main()
