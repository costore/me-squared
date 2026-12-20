"""Keep the accepted Cycles camera response on the two-scene published asset."""
import math
from .common import ROOT,read,write,digest

PAIRED=('gamma','exposure')


def declare(fit,camera,stored):
    if (any(k not in v or not math.isfinite(v[k]) for v in (fit,camera,stored) for k in PAIRED)
            or camera.get('transform')!='Standard' or camera.get('look')!='None'
            or any(abs(fit[k]-camera[k])>2.e-6 for k in PAIRED) or camera['gamma']<=0.):
        raise ValueError('Live reference camera disagrees with the fitted response')
    return dict(stored=dict(stored),effective=dict(camera),
                changed=any(abs(camera[k]-stored[k])>2.e-6 for k in PAIRED))


def aligned(report,fit,frame):
    try:
        response=report['effective']
        audit=declare(fit,response,report['stored'])
        return (audit['changed']==report['changed'] and response['transform']==frame['transform']
              and response['look']==frame.get('look','None') and
              all(abs(frame[k]-response[k])<2.e-6 for k in PAIRED))
    except (TypeError,KeyError,ValueError):
        return False


def protocol():
    return {item:digest(ROOT/item) for item in ('scripts/response_sync.py',
        'scripts/probe_response_sync.py','tests/blender_response.py')}


def verified(meta,fit):
    response=meta.get('camera_response',{})
    return (response.get('source')==meta.get('origin',{}).get('parent')
            and response.get('scripts')==protocol() and response.get('version')==meta.get('version')
            and aligned(response,fit,response.get('effective'))
            and any(line.startswith('RESPONSE_OK') for line in meta.get('verified',[])))


def make(folder,to,keys=('edit','sculpt'),choice=None,maps=None):
    """Install fitted display values in memory before the existing publication and its asset tests."""
    from .assembly import headless,SCENES,resume_scene
    to.mkdir(parents=True,exist_ok=True)
    source=folder/'portrait.blend'
    fit=read(folder/'params.json')['camera']
    stamp=dict(parent=digest(source),studio=digest(choice) if choice else None,
               publisher=digest(ROOT/'scripts/publish.py'),material=digest(maps) if maps else None)
    missing=[key for key in keys if not (resume_scene(to,key,stamp)
             and verified(read(to/(key+'.json')),fit))]
    if not missing:
        return
    mode='both' if len(missing)>1 else missing[0]
    args=[to,mode]+([choice] if choice else [])
    headless('publish-'+mode,source,['scripts/probe_response_sync.py','scripts/publish.py'],
             to/'assembly.log',args)
    for key in missing:
        path=to/SCENES[key]
        log=to/(key+'.check.log')
        checks=['tests/blender_asset.py','tests/blender_response.py']
        if maps:
            checks.append('tests/blender_publication_maps.py')
        headless('check-'+key,path,checks,log,[maps] if maps else [])
        text=log.read_text()
        record=to/(key+'.json')
        info=read(record)
        if (info['version']!=folder.name or 'ASSET_OK' not in text or
                (maps and 'MATERIAL_OK' not in text)):
            raise ValueError('Unverified Blender publication '+key)
        info.update(sha=digest(path),origin=stamp,camera_response=read(to/(key+'.response.json')),
              verified=[v for v in text.splitlines() if v.startswith(('ASSET_OK','MATERIAL_OK','RESPONSE_OK'))])
        if not verified(info,fit):
            raise ValueError('The reopened Blender camera does not match the measured portrait')
        write(record,info)
