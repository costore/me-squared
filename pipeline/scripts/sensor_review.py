"""Promote a calibrated camera after matched 3D samples outperform the standard aperture."""
from .macro_tilt import OPT,proof,validate
from .common import read,write,digest


def pick(aperture,choice,opt=OPT):
    if not choice['approved']:
        return aperture
    if not 0.<choice['ratio']<opt['test_gain']:
        raise ValueError('Unsupported focus improvement')
    camera=choice['candidate']
    validate(camera,camera['lens'])
    return dict(accepted=True,fit=camera,measured_ratio=choice['ratio'],
                option='surface_orientation',aperture=aperture,orientation=choice)


def evaluate(folder,source,aperture,render=False,opt=OPT):
    from .runtime import blender
    from .production_batches import on
    folder.mkdir(exist_ok=True,parents=True)
    if render:
        # Each pair is compared across orientations on one backend, including the reference exposures.
        with on('CPU'):
            for batch in ['preview',*[str(k) for k in range(len(opt['regions']))]]:
                if not (folder/batch/'complete.json').exists():
                    blender('Registered macro '+batch,'probe_macro_tilt',folder,batch,
                            file=source,log=folder/(batch+'.log'))
                if not read(folder/'mapped.json')['result']['qualified']:
                    break
    result=proof(folder,source,opt)
    if render:
        write(folder/'assessment.json',result)
    else:
        old=read(folder/'assessment.json')
        if (old['model']!=digest(source) or old['approved']!=result['approved'] or
               old.get('candidate')!=result.get('candidate') or
               abs(old.get('ratio',0.)-result.get('ratio',0.))>1.e-7):
            raise ValueError('Unverified macro sensor choice')
    return pick(aperture,result,opt)
