"""Keep the fitted emitter and its measurements tied to both packed documents."""
from .common import ROOT,read,write,digest
from .assembly import SCENES,EDIT,headless
from .response_sync import make,verified
from . import eye_source


def bind(work,key):
    base=work/'original'
    source=read(base/(key+'.json'))
    path=work/'emitter/decision.json'
    result=read(path)
    choice=result['chosen']
    if (result['source']!=digest(base/EDIT) or source['file']!=SCENES[key]
        or source['sha']!=digest(base/SCENES[key]) or source['version']!=result['version']
        or source['origin']['studio']!=result['choice']):
        raise ValueError('The lower light was tested with a different portrait or studio')
    if choice is not None:
        old=result['basis']
        if (not old or result['reason']!='confirmed' or not result.get('retest',{}).get('passed')
            or choice==old or any(choice[k]!=old[k] for k in ('power','color','location'))):
            raise ValueError('A changed lamp must retain position, colour and power and pass all controls')
    elif result['reason']=='confirmed':
        raise ValueError('No lamp recorded after confirmation')
    return dict(parent=source['sha'],decision=digest(path),lamp=choice,
                installer=digest(ROOT/'scripts/probe_softbox_release.py'))


def install(work,key,maps,render=False):
    from .neutral_publish import copy_checked
    decision=work/'emitter/decision.json'
    original=work/'original'
    dest=work/'primary'
    raw=original/SCENES[key]
    out=dest/SCENES[key]
    source=read(original/(key+'.json'))
    proof=bind(work,key)
    log=dest/(key+'.check.log')
    receipt=dest/(key+'.json')
    if source['origin']['material']!=digest(maps):
        raise ValueError('Different skin maps')
    new=render and not receipt.exists()
    if new:
        dest.mkdir(exist_ok=True,parents=True)
        if proof['lamp'] is None:
            copy_checked(raw,out,proof['parent'])
        else:
            headless('install emitter '+key,raw,['scripts/probe_softbox_release.py'],dest/(key+'.build.log'),
                     [decision,out,proof['parent']])
        headless('verify emitter '+key,out,['tests/blender_asset.py','tests/blender_publication_maps.py',
                 'tests/blender_emitter.py'],log,[maps,decision])
    sha=digest(out)
    checks=[s for s in log.read_text().splitlines()
               if s.startswith(('ASSET_OK ','MATERIAL_OK ','EMITTER_OK '))]
    asset_checks=[v for v in source['verified'] if v.startswith(('ASSET_OK ','MATERIAL_OK '))]
    if (checks[:2]!=asset_checks or len(checks)!=3 or
        checks[-1]!=f"EMITTER_OK {proof['decision']} {source['objects']} {sha}" or
        (proof['lamp'] is None)!=(sha==proof['parent'])):
        raise ValueError('Softbox or registered portrait failed a Blender round trip')
    info=dict(source,sha=sha,verified=checks,emitter=proof)
    if new:
        write(receipt,info)
    if read(receipt)!=info:
        raise ValueError('Unconfirmed light applied to '+key)
    return info


def prepare(folder,choice,maps,work):
    make(folder,work/'original',choice=choice,maps=maps)
    eye_source.study(work/'original'/EDIT,folder,choice,work/'emitter',True)
    for key in SCENES:
        install(work,key,maps,True)


def verify(folder,choice,maps,work,output):
    check=eye_source.study(work/'original'/EDIT,folder,choice,work/'emitter')
    for key in SCENES:
        saved=read(work/'original'/(key+'.json'))
        if not verified(saved,read(folder/'params.json')['camera']):
            raise ValueError('Mismatched camera in the studio edition')
        approved=install(work,key,maps)
        final=read(output/(key+'.json'))
        if final['emitter']!=approved['emitter'] or final['rear']['parent']!=approved['sha']:
            raise ValueError('Unregistered light in assembled portrait')
    return dict(reason=check['reason'],choice=check['chosen'],record=digest(work/'emitter/decision.json'))
